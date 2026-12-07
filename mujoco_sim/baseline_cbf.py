"""Geometric + CBF baseline: can the shared CBF safety filter alone get through the course?

Sweeps (saved with --save-traj, see meta.json in each):
  geometric_cbf_strong                configs/geometric_cbf.yaml, strong wind, 20 seeds, --duration 40
  geometric_cbf_nowind                configs/geometric_cbf.yaml, no wind, seed 0, --duration 40
  control_geometric_20hz_nocbf_strong configs/geometric.yaml with --set outer_dt=0.05 (CBF off, same
                                      20 Hz held position loop): separates the filter from the rate

    python -m mujoco_sim.baseline_cbf --dir results/baseline_cbf_<date>

Writes to --dir: summary.csv (table), stuck.csv (every stall), runs.csv (per run: outcome, gates,
where it ended, nearest obstacle), trajectories.png (top-down, a few runs).
Stuck = speed below --stuck-speed (default 0.1 m/s) for more than --stuck-time (2 s).
Hovering = staying within --hover-radius (0.5 m, horizontal) of one point for more than
--hover-time (5 s) without passing a gate: stuck in practice, though slowly drifting.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

SETS = [("geometric_cbf_strong", "geometric + CBF, strong wind"),
        ("geometric_cbf_nowind", "geometric + CBF, no wind"),
        ("control_geometric_20hz_nocbf_strong", "control: geometric, 20 Hz loop, no CBF, strong wind")]


def _read(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def _write(p, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def course():
    """Env (for gates and bounds) and obstacle SDFs (the CBF's own shapes) of the course."""
    from . import DroneEnv
    from .config import load_config
    from .controllers.mppi import MPPIController
    cfg = load_config("configs/geometric_cbf.yaml")
    cfg.sim.viewer = False
    env = DroneEnv(cfg)
    obs = env.reset()
    m = MPPIController(env.P, cfg.world, {"drone_radius": 0.18}, env)
    m.reset(obs)
    return cfg, env, m


def nearest(m, p):
    """Nearest obstacle or arena wall to point p, and the surface distance (m)."""
    best = [(float(s.sdf(p[None])[0]), s.name) for s in m.obstacles]
    for ax, nm in enumerate("xyz"):
        best.append((float(p[ax] - m.bounds_lo[ax]), f"wall_{nm}_lo"))
        best.append((float(m.bounds_hi[ax] - p[ax]), f"wall_{nm}_hi"))
    d, name = min(best)
    return name, d


def stalls(tr, speed_max, t_min):
    t, v = tr["t"], np.linalg.norm(tr["vel"], axis=1)
    slow = v < speed_max
    out, i = [], 0
    while i < len(t):
        if not slow[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and slow[j + 1]:
            j += 1
        if t[j] - t[i] > t_min:
            out.append((i, j))
        i = j + 1
    return out


def hovers(tr, radius, t_min):
    """Longest stretches spent within `radius` (xy) of their first point, with no gate passed."""
    t, p, g = tr["t"], tr["pos"][:, :2], tr["gate_index"]
    out, i, n = [], 0, len(t)
    while i < n:
        j = i
        while j + 1 < n and np.linalg.norm(p[j + 1] - p[i]) < radius and g[j + 1] == g[i]:
            j += 1
        if t[j] - t[i] > t_min:
            out.append((i, j))
            i = j + 1
        else:
            i += max(1, int(0.25 / max(t[1] - t[0], 1e-3)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--stuck-speed", type=float, default=0.1)
    ap.add_argument("--stuck-time", type=float, default=2.0)
    ap.add_argument("--hover-radius", type=float, default=0.5)
    ap.add_argument("--hover-time", type=float, default=5.0)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    cfg, env, m = course()

    summary, stuck_rows, run_rows, trajs = [], [], [], {}
    for name, label in SETS:
        rows = _read(d / name / "results.csv")
        n_stuck_runs = n_hover_runs = 0
        for r in rows:
            tr = dict(np.load(d / name / "traj" / f"{r['variant']}_{r['wind']}_{r['seed']}.npz"))
            trajs[(name, r["seed"])] = (tr, r)
            st = stalls(tr, a.stuck_speed, a.stuck_time)
            n_stuck_runs += bool(st)
            hv = hovers(tr, a.hover_radius, a.hover_time)
            n_hover_runs += bool(hv)
            for kind, (i, j) in [("stuck", x) for x in st] + [("hover", x) for x in hv]:
                p = tr["pos"][i:j + 1].mean(axis=0)
                obj, dist = nearest(m, p)
                stuck_rows.append({"set": name, "seed": r["seed"], "kind": kind,
                                   "mean_speed": float(np.linalg.norm(tr["vel"][i:j + 1], axis=1).mean()),
                                   "t_start": tr["t"][i], "t_end": tr["t"][j],
                                   "duration_s": tr["t"][j] - tr["t"][i], "x": p[0], "y": p[1], "z": p[2],
                                   "next_gate": int(tr["gate_index"][i]), "nearest": obj, "distance_m": dist})
            pe = tr["pos"][-1]
            obj, dist = nearest(m, pe)
            last5 = tr["t"] >= tr["t"][-1] - 5.0
            run_rows.append({"set": name, "seed": r["seed"], "termination": r["termination"],
                             "outcome": r["outcome"], "time_s": _f(r["time_s"]), "gates_passed": int(r["gates_passed"]),
                             "end_x": pe[0], "end_y": pe[1], "end_z": pe[2], "end_nearest": obj,
                             "end_distance_m": dist,
                             "mean_speed_last5s": float(np.linalg.norm(tr["vel"][last5], axis=1).mean()),
                             "stalls": len(st), "hovers": len(hv), "cbf_intervention_frac": _f(r.get("cbf_intervention_frac")),
                             "cbf_top_barrier": r.get("cbf_top_barrier", "")})
        ok = [r for r in rows if r["success"] == "True"]
        oc = Counter(r["outcome"] for r in rows)
        coll = Counter(r["collision_object"] for r in rows if r["collision_object"])
        bars = Counter()
        for r in rows:
            for kv in filter(None, (r.get("cbf_barriers") or "").split(";")):
                k, n = kv.rsplit(":", 1)
                bars[k] += int(n)
        g = np.array([int(r["gates_passed"]) for r in rows])
        fails = [r for r in rows if r["success"] != "True"]
        fr = np.array([_f(r.get("cbf_intervention_frac")) for r in rows])
        summary.append({
            "set": name, "label": label, "runs": len(rows), "success": len(ok),
            "collisions": oc["collision"], "timeouts": oc["timeout"], "out_of_bounds": oc["out_of_bounds"],
            "collision_objects": ";".join(f"{k}:{v}" for k, v in coll.most_common()),
            "time_s_mean": float(np.mean([_f(r["time_s"]) for r in ok])) if ok else float("nan"),
            "energy_j_mean": float(np.mean([_f(r["energy_j"]) for r in ok])) if ok else float("nan"),
            "gates_passed_mean": float(g.mean()),
            "gates_passed_before_failure_mean": float(np.mean([int(r["gates_passed"]) for r in fails]))
            if fails else float("nan"),
            "gates_passed_hist": ";".join(f"{k}:{int((g == k).sum())}" for k in range(5)),
            "fail_time_s_mean": float(np.mean([_f(r["time_s"]) for r in fails])) if fails else float("nan"),
            "runs_stuck": n_stuck_runs, "runs_hovering": n_hover_runs,
            "cbf_intervention_frac_mean": float(np.nanmean(fr)) if np.any(np.isfinite(fr)) else float("nan"),
            "cbf_episodes_mean": float(np.mean([_f(r.get("cbf_episodes")) for r in rows])),
            "cbf_du_mean": float(np.nanmean([_f(r.get("cbf_du_mean")) for r in rows])),
            "cbf_du_max": float(np.nanmax([_f(r.get("cbf_du_max")) for r in rows]))
            if any(np.isfinite(_f(r.get("cbf_du_max"))) for r in rows) else float("nan"),
            "cbf_top_barriers": ";".join(f"{k}:{v}" for k, v in bars.most_common(4))})
    _write(d / "summary.csv", summary)
    _write(d / "stuck.csv", stuck_rows or [{"set": "", "seed": "", "note": "no stall found"}])
    _write(d / "runs.csv", run_rows)
    plot(cfg, env, trajs, d / "trajectories.png")

    for s in summary:
        print(s)
    print("\nstalls:")
    for s in stuck_rows:
        print(f"  {s['set']:<36s} seed {s['seed']:>2s} {s['kind']} v {s['mean_speed']:.2f} {s['t_start']:6.2f}-{s['t_end']:6.2f}s at "
              f"({s['x']:.2f}, {s['y']:.2f}, {s['z']:.2f}) next gate {s['next_gate']}, "
              f"{s['nearest']} {s['distance_m']:.2f} m")
    print("\nruns:")
    for r in run_rows:
        print(f"  {r['set']:<36s} seed {r['seed']:>2s} {r['termination']:<34s} t {r['time_s']:6.2f} gates "
              f"{r['gates_passed']} end ({r['end_x']:.2f},{r['end_y']:.2f},{r['end_z']:.2f}) near "
              f"{r['end_nearest']} {r['end_distance_m']:.2f} m  v5 {r['mean_speed_last5s']:.2f}  "
              f"cbf {r['cbf_intervention_frac']:.2f} {r['cbf_top_barrier']}")


def plot(cfg, env, trajs, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from .multi_run import draw_course
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.2))
    panels = [("geometric + CBF, strong wind (seeds 0, 1, 4, 13, 17) and no wind (seed 0)",
               [("geometric_cbf_strong", str(s)) for s in (0, 1, 4, 13, 17)] + [("geometric_cbf_nowind", "0")]),
              ("control: same 20 Hz loop, CBF off, strong wind (seeds 0-5)",
               [("control_geometric_20hz_nocbf_strong", str(s)) for s in range(6)])]
    pal = plt.get_cmap("tab10").colors
    for ax, (title, keys) in zip(axes, panels):
        draw_course(ax, cfg, env)
        for k, key in enumerate(keys):
            if key not in trajs:
                continue
            tr, r = trajs[key]
            x = tr["pos"]
            nowind = key[0].endswith("nowind")
            c = "k" if nowind else pal[k % 10]
            end = {"timeout": "timeout", "out_of_bounds": "out of bounds"}.get(
                r["outcome"], r["termination"].replace("collision:", "hit ").replace("obstacle:", ""))
            lab = f"{'no wind' if nowind else 'seed ' + r['seed']}: {end} ({float(r['time_s']):.1f} s, " \
                  f"{r['gates_passed']} gates)"
            ax.plot(x[:, 0], x[:, 1], color=c, lw=1.4, alpha=0.85, ls="--" if nowind else "-", label=lab, zorder=4)
            ax.plot(x[-1, 0], x[-1, 1], "x" if r["outcome"] == "collision" else "o", color=c, ms=11, mew=2.5,
                    zorder=5)
        lo, hi = cfg.world.bounds_min, cfg.world.bounds_max
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.grid(True, ls="--", alpha=0.3)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Geometric controller with the shared CBF filter: x = collision, o = end of run (timeout at 40 s)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
