"""Check that every drone of a multi-drone race flies exactly its single-drone run.

    python -m mujoco_sim.multi_validate --configs configs/multi_race.yaml configs/multi_race_free.yaml \
        --latency off mcu --seed 0 --out results/multi_validation_<date>

For each multi config and latency setting: one multi-drone race (no viewer), then
each drone alone as a normal single run (DroneEnv + run_episode) with the same
config, shared wind and seed, one after the other in the same process. Compared
per drone: termination, finish time, energy, gates, and the full state trajectory
(position, velocity, attitude, body rates at every control step), plus the
benchmark metrics. Also reports the wall-clock time of the race against the sum
of the single runs.

Writes validation.csv (one row per drone and setting) and validation.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

COMPARE = ("termination", "time_s", "energy_j", "gates_passed", "gates_missed_first_pass", "path_length_m",
           "min_clearance_obstacle_m", "min_clearance_gate_m", "thrust_sat_frac", "plan_dev_mean_m",
           "mcu_ms_pess_mean")


def single_run(d, seed):
    from . import DroneEnv
    from .controllers import CONTROLLERS, make_controller
    from .logger import EpisodeLogger
    from .mcu import LatencyModel
    from .metrics import MetricsRecorder
    from .run import run_episode
    cfg = d["cfg"]
    env = DroneEnv(cfg)
    params = dict(cfg.controller.params)
    if "seed" in getattr(CONTROLLERS[cfg.controller.name], "defaults", {}):
        params["seed"] = int(seed)
    c = make_controller(cfg.controller.name, env.P, cfg.world, params, env)
    if d["latency"]:
        c.latency_model = LatencyModel(d["latency"])
    lg, m = EpisodeLogger(), MetricsRecorder(env, c)
    tic = time.perf_counter()
    run_episode(env, c, lg, metrics=m, verbose=False)
    wall = time.perf_counter() - tic
    return m.summary(lg.summary(env)), lg.arrays(), wall


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or a == b


def validate(multi_cfg, latency, seed, mflops=None):
    from .logger import EpisodeLogger
    from .metrics import MetricsRecorder
    from .multi_env import MultiDroneEnv
    from .multi_run import load_multi, make_controllers, run_race

    base, drones, meta = load_multi(multi_cfg, seed, latency, mflops)
    env = MultiDroneEnv(base, [d["cfg"] for d in drones], [d["label"] for d in drones], [d["color"] for d in drones])
    ctrls = make_controllers(env, drones, meta["seed"])
    metrics = [MetricsRecorder(s, c) for s, c in zip(env.drones, ctrls)]
    loggers = [EpisodeLogger() for _ in drones]
    tic = time.perf_counter()
    run_race(env, ctrls, metrics, loggers)
    multi_wall = time.perf_counter() - tic
    rows, single_wall = [], 0.0
    for slot, d, m, lg in zip(env.drones, drones, metrics, loggers):
        mm = m.summary(lg.summary(slot))
        sm, sa, w = single_run(d, meta["seed"])
        single_wall += w
        ma = lg.arrays()
        n = min(len(ma["t"]), len(sa["t"]))
        dx = np.abs(ma["state"][:n] - sa["state"][:n])
        row = {"multi_config": Path(multi_cfg).stem, "latency": latency, "seed": meta["seed"], "drone": d["label"],
               "variant": d["config"], "steps_multi": len(ma["t"]), "steps_single": len(sa["t"]),
               "max_abs_state_diff": float(dx.max()) if n else float("nan"),
               "first_diff_t": float(ma["t"][np.argmax(dx.max(axis=1) > 0)]) if n and dx.max() > 0 else "",
               "max_abs_energy_diff": float(abs(mm["energy_j"] - sm["energy_j"])),
               "termination_multi": mm["termination"], "termination_single": sm["termination"],
               "time_multi": mm["time_s"], "time_single": sm["time_s"]}
        diff = [k for k in COMPARE if not _same(mm[k], sm[k])]
        row["identical"] = (row["steps_multi"] == row["steps_single"] and row["max_abs_state_diff"] == 0.0
                            and not diff)
        row["differing_metrics"] = " ".join(diff)
        rows.append(row)
        print(f"  {Path(multi_cfg).stem:<16s} lat={latency:<4s} {d['label']:<10s} "
              f"{mm['termination']:<26s} t={mm['time_s']:6.2f}/{sm['time_s']:6.2f}  "
              f"max|dstate|={row['max_abs_state_diff']:.3g}  {'IDENTICAL' if row['identical'] else 'DIFF ' + ' '.join(diff)}",
              flush=True)
    return rows, {"multi_config": str(multi_cfg), "latency": latency, "seed": meta["seed"], "drones": len(drones),
                  "multi_wall_s": multi_wall, "single_wall_sum_s": single_wall,
                  "ratio_multi_over_singles": multi_wall / single_wall}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["configs/multi_race.yaml", "configs/multi_race_free.yaml"])
    ap.add_argument("--latency", nargs="+", choices=["off", "mcu"], default=["off", "mcu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, walls = [], []
    for c in args.configs:
        for lat in args.latency:
            r, w = validate(c, lat, args.seed)
            rows += r
            walls.append(w)
            print(f"  wall: race {w['multi_wall_s']:.1f} s vs {w['drones']} single runs {w['single_wall_sum_s']:.1f} s "
                  f"(x{w['ratio_multi_over_singles']:.2f})", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "validation.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)
    with open(out / "validation.json", "w") as fh:
        json.dump({"all_identical": all(r["identical"] for r in rows), "wall": walls}, fh, indent=2)
    print(f"\n{sum(r['identical'] for r in rows)}/{len(rows)} drones identical to their single runs; saved to {out}/")


if __name__ == "__main__":
    main()
