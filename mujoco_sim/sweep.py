"""Parameter sweep: run every (value, seed) pair headless and plot time vs energy.

    python -m mujoco_sim.sweep --config configs/power_sweep.yaml
    python -m mujoco_sim.sweep --config configs/power_sweep.yaml --values 0 100 1000 --seeds 0 1 2
    python -m mujoco_sim.sweep --param v_max --values 2 3 4 4.8

The parameter, values and seeds default to the `sweep:` section of the config.
A plain name is a controller param; a dotted path sets any config field
(e.g. wind.sigma, battery.capacity_mah). Each seed sets both the wind
(sim.seed) and the controller's rollout noise (controller param seed, if any).

Writes runs/<timestamp>_sweep_<param>/ with:
  results.csv   one row per run
  summary.csv   per value: success rate, mean/std of time and energy
  pareto.png    energy vs time (runs + per-value means, Pareto front), and
                time / energy / power against the swept value
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import load_config


def _set(cfg, param: str, value):
    if "." not in param:
        cfg.controller.params = {**cfg.controller.params, param: value}
        return
    obj, *path, last = param.split(".")
    target = getattr(cfg, obj)
    for key in path:
        target = getattr(target, key)
    if dataclasses.is_dataclass(target) and not hasattr(target, last):
        raise ValueError(f"unknown config field {param}")
    setattr(target, last, value)


def run_one(config_path: str, param: str, value, seed: int) -> dict:
    from . import DroneEnv
    from .controllers import make_controller
    from .logger import EpisodeLogger
    from .run import run_episode

    cfg = load_config(config_path)
    cfg.sim.viewer, cfg.sim.realtime, cfg.sim.seed = False, False, int(seed)
    _set(cfg, param, value)
    env = DroneEnv(cfg)
    params = dict(cfg.controller.params)
    from .controllers import CONTROLLERS
    if "seed" in getattr(CONTROLLERS[cfg.controller.name], "defaults", {}):
        params["seed"] = int(seed)
    ctrl = make_controller(cfg.controller.name, env.P, cfg.world, params, env)
    logger = EpisodeLogger()
    tic = time.perf_counter()
    run_episode(env, ctrl, logger)
    s = logger.summary(env)
    return {"value": value, "seed": seed, "success": s["success"], "termination": s["termination"],
            "time_s": s["time_s"], "energy_j": s["energy_j"], "mean_power_w": s["mean_power_w"],
            "max_speed_mps": s["max_speed_mps"], "path_length_m": s["path_length_m"],
            "gates_passed": s["gates_passed"], "num_gates": s["num_gates"],
            "gate_misses": sum(1 for e in s["events"] if e["event"].endswith("_missed")),
            "wall_s": time.perf_counter() - tic}


def pareto_mask(x, y):
    """True for points not dominated (lower x and lower y are better)."""
    x, y = np.asarray(x), np.asarray(y)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        keep[i] = not np.any((x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i])))
    return keep


def summarize(rows, values):
    out = []
    for v in values:
        rs = [r for r in rows if r["value"] == v]
        ok = [r for r in rs if r["success"]]
        f = lambda k, fn: float(fn([r[k] for r in ok])) if ok else float("nan")  # noqa: E731
        out.append({"value": v, "runs": len(rs), "success_rate": len(ok) / max(len(rs), 1),
                    "time_mean": f("time_s", np.mean), "time_std": f("time_s", np.std),
                    "energy_mean": f("energy_j", np.mean), "energy_std": f("energy_j", np.std),
                    "power_mean": f("mean_power_w", np.mean), "max_speed_mean": f("max_speed_mps", np.mean),
                    "gate_misses": sum(r["gate_misses"] for r in rs)})
    return out


def plot(rows, summary, param, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, SymLogNorm

    vals = np.array([s["value"] for s in summary], float)
    pos = vals[vals > 0]
    norm = (SymLogNorm(linthresh=pos.min(), vmin=vals.min(), vmax=vals.max()) if len(pos) and vals.min() >= 0
            and vals.max() / max(pos.min(), 1e-12) > 20 else Normalize(vals.min(), vals.max()))
    cmap = plt.get_cmap("plasma")
    log_x = isinstance(norm, SymLogNorm)

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axs[0]
    for r in rows:
        c = cmap(norm(r["value"]))
        if r["success"]:
            ax.scatter(r["time_s"], r["energy_j"], color=c, s=22, alpha=0.45, lw=0)
        else:
            ax.scatter(r["time_s"], r["energy_j"], color=c, s=40, marker="x", alpha=0.8)
    good = [s for s in summary if s["success_rate"] > 0]
    tm = np.array([s["time_mean"] for s in good]); em = np.array([s["energy_mean"] for s in good])
    ax.plot(tm, em, color="0.4", lw=1, zorder=2)
    front = pareto_mask(tm, em)
    for s, f in zip(good, front):
        ax.errorbar(s["time_mean"], s["energy_mean"], xerr=s["time_std"], yerr=s["energy_std"],
                    fmt="o", ms=9 if f else 7, color=cmap(norm(s["value"])), mec="k" if f else "none",
                    mew=1.6, capsize=3, zorder=4)
        ax.annotate(f"{s['value']:g}" + ("" if s["success_rate"] == 1 else f" ({100 * s['success_rate']:.0f}%)"),
                    (s["time_mean"], s["energy_mean"]), textcoords="offset points", xytext=(7, 5), fontsize=8.5)
    ax.set_xlabel("race time (s)"); ax.set_ylabel("energy used (J)")
    ax.set_title(f"Time vs energy, by {param}\n(dots = runs, x = failed, circles = mean ± std, "
                 f"black edge = Pareto front)", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label=param)

    ax = axs[1]
    ax.errorbar(vals, [s["time_mean"] for s in summary], yerr=[s["time_std"] for s in summary],
                fmt="o-", color="#3182ce", capsize=3, label="time")
    ax.set_ylabel("race time (s)", color="#3182ce"); ax.set_xlabel(param)
    ax2 = ax.twinx()
    ax2.errorbar(vals, [s["energy_mean"] for s in summary], yerr=[s["energy_std"] for s in summary],
                 fmt="s--", color="#c53030", capsize=3, label="energy")
    ax2.set_ylabel("energy (J)", color="#c53030")
    for s in summary:
        ax.annotate(f"{100 * s['success_rate']:.0f}%", (s["value"], s["time_mean"]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7.5, color="0.35")
    ax.set_title("Time and energy (successful runs; % = success rate)", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)

    ax = axs[2]
    ax.plot(vals, [s["power_mean"] for s in summary], "o-", color="#c53030", label="mean power (W)")
    ax.set_ylabel("mean power (W)", color="#c53030"); ax.set_xlabel(param)
    ax3 = ax.twinx()
    ax3.plot(vals, [s["max_speed_mean"] for s in summary], "s--", color="#2f855a", label="max speed")
    ax3.set_ylabel("max speed (m/s)", color="#2f855a")
    ax.set_title("Mean power and top speed", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
    if log_x:
        for a in (axs[1], axs[2]):
            a.set_xscale("symlog", linthresh=pos.min())

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/power_sweep.yaml")
    ap.add_argument("--param")
    ap.add_argument("--values", nargs="+", type=float)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    sw = cfg.sweep
    param = args.param or sw.param
    values = [float(v) for v in (args.values or sw.values)]
    seeds = [int(s) for s in (args.seeds or sw.seeds)]
    jobs = args.jobs if args.jobs is not None else sw.jobs
    jobs = jobs or os.cpu_count() or 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or Path(cfg.sim.output_dir) / f"{stamp}_sweep_{param}")
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(v, s) for v in values for s in seeds]
    print(f"sweep {param} over {values} x seeds {seeds}: {len(tasks)} runs on {jobs} processes")

    rows, tic = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(run_one, args.config, param, v, s): (v, s) for v, s in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            print(f"  [{i:3d}/{len(tasks)}] {param}={r['value']:<8g} seed={r['seed']:<3d} "
                  f"{r['termination']:<24s} t={r['time_s']:6.2f}s  E={r['energy_j']:6.1f}J")
    rows.sort(key=lambda r: (r["value"], r["seed"]))

    with open(out / "results.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    summary = summarize(rows, values)
    with open(out / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader(); wr.writerows(summary)
    plot(rows, summary, param, out / "pareto.png")

    print(f"\n{param:>10s}  success   time (s)        energy (J)      power (W)  misses")
    for s in summary:
        print(f"{s['value']:>10g}  {100 * s['success_rate']:5.0f}%   {s['time_mean']:5.2f} ± {s['time_std']:4.2f}   "
              f"{s['energy_mean']:6.1f} ± {s['energy_std']:4.1f}   {s['power_mean']:5.2f}     {s['gate_misses']}")
    print(f"\ndone in {time.perf_counter() - tic:.0f} s, saved to {out}/")


if __name__ == "__main__":
    main()
