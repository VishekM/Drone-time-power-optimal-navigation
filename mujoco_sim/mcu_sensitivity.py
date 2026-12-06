"""MCU throughput sensitivity: tables and plot from a sweep run at several --mcu-mflops.

    python -m mujoco_sim.sweep --configs <6 originals> <4 _mcu> --wind strong --latency mcu \
        --mcu-mflops 100 200 300 --num-seeds 20 --out results/benchmark_mcu_sensitivity_<date>
    python -m mujoco_sim.mcu_sensitivity --results results/benchmark_mcu_sensitivity_<date> \
        --reference results/benchmark_mcu_20261206

Writes to --results:
  sensitivity_summary.csv  per variant and throughput: success, time, energy, first-pass
                           gate misses, min clearance (mean, std), achieved replan rate,
                           p99 solve time at that throughput, budget, fits
  reproduction_100.csv     the 100 MFLOPS runs vs the reference benchmark, run by run
  ranking.csv              the deployable line-up ranked at each throughput
  max_samples.csv          largest sample / arc count whose p99 replan fits the budget at
                           each throughput, from the compute model (reference compute_budget.csv)
  time_vs_throughput.png   race time vs throughput, originals solid, _mcu dashed
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

DEPLOYABLE = ["tube_mppi_mcu", "cem_mcu", "icem", "mppi_mcu", "minsnap", "dwa_mcu"]


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def base_variant(v):
    return v.split("+")[0]


def summarize(rows):
    out = []
    keys = list(dict.fromkeys((base_variant(r["variant"]), _f(r["latency_mflops"])) for r in rows))
    for v, mf in keys:
        rs = [r for r in rows if base_variant(r["variant"]) == v and _f(r["latency_mflops"]) == mf]
        ok = [r for r in rs if r["success"] == "True"]
        st = lambda k, src: (np.mean([_f(r[k]) for r in src]) if src else float("nan"),   # noqa: E731
                             np.std([_f(r[k]) for r in src]) if src else float("nan"))
        t, e = st("time_s", ok), st("energy_j", ok)
        g, c = st("gates_missed_first_pass", rs), st("min_clearance_obstacle_m", rs)
        cg = st("min_clearance_gate_m", rs)
        hz = st("replan_hz", rs)
        p99_100 = np.mean([_f(r["mcu_ms_pess_p99"]) for r in rs])          # ms at 100 MFLOPS
        budget = _f(rs[0]["replan_budget_ms"])
        p99 = p99_100 * 100.0 / mf
        out.append({"variant": v, "controller": rs[0]["controller"], "mflops": mf, "runs": len(rs),
                    "success_rate": len(ok) / len(rs),
                    "time_s_mean": t[0], "time_s_std": t[1], "energy_j_mean": e[0], "energy_j_std": e[1],
                    "first_pass_misses_mean": g[0], "first_pass_misses_std": g[1],
                    "min_clearance_obstacle_m_mean": c[0], "min_clearance_obstacle_m_std": c[1],
                    "min_clearance_gate_m_mean": cg[0], "min_clearance_gate_m_std": cg[1],
                    "replan_hz_achieved": hz[0], "replan_hz_nominal": 1e3 / budget,
                    "solve_ms_p99_at_mflops": p99, "budget_ms": budget, "fits_budget_p99": p99 <= budget,
                    "terminations": ";".join(sorted({r["termination"] for r in rs if r["success"] != "True"}))})
    return out


def reproduction(rows, ref_dir):
    ref = {(r["variant"], r["seed"]): r for r in _read(Path(ref_dir) / "results.csv")}
    out = []
    for r in rows:
        if _f(r["latency_mflops"]) != 100.0:
            continue
        q = ref.get((r["variant"], r["seed"]))
        if q is None:
            continue
        same = all(r[k] == q[k] for k in ("termination", "time_s", "energy_j", "gates_passed", "min_clearance_obstacle_m"))
        out.append({"variant": r["variant"], "seed": r["seed"], "identical": same,
                    "time_s": r["time_s"], "time_s_ref": q["time_s"], "energy_j": r["energy_j"],
                    "energy_j_ref": q["energy_j"], "termination": r["termination"],
                    "termination_ref": q["termination"]})
    return out


def ranking(summary):
    out = []
    for mf in sorted({s["mflops"] for s in summary}):
        grp = [s for s in summary if s["variant"] in DEPLOYABLE and s["mflops"] == mf]
        grp.sort(key=lambda s: s["time_s_mean"])         # successful runs; success rate shown alongside
        for k, s in enumerate(grp, 1):
            out.append({"mflops": mf, "rank": k, "variant": s["variant"], "success_rate": s["success_rate"],
                        "time_s_mean": s["time_s_mean"], "time_s_std": s["time_s_std"],
                        "energy_j_mean": s["energy_j_mean"]})
    return out


def max_samples(ref_dir, throughputs):
    """p99 FLOPs per replan is linear in the rollout count N (fixed part + N x per-rollout part:
    the formula in mujoco_sim/mcu.py with per-rollout counter rates). Fit through the original and
    the _mcu configuration of each controller (both measured in the reference compute_budget.csv);
    iCEM has one configuration, so the fixed part is taken as 0 (slightly optimistic)."""
    b = {r["variant"]: r for r in _read(Path(ref_dir) / "compute_budget.csv")}
    out = []
    specs = {  # name: (orig variant, mcu variant, rollouts of each, unit, how to read N)
        "mppi": ("mppi", "mppi_mcu", 650, 128, "num_samples (horizon 28)"),
        "tube_mppi": ("tube_mppi", "tube_mppi_mcu", 650, 128, "num_samples (horizon 28)"),
        "cem": ("cem", "cem_mcu", 880, 132, "rollouts per replan = num_samples x num_iterations"),
        "dwa": ("dwa", "dwa_mcu", 876, 84, "arcs = (angles x magnitudes + 4) x 3 z modes"),
        "icem": ("icem", None, 216, None, "rollouts per replan = num_samples x 3 iterations"),
    }
    for name, (vo, vm, no, nm, unit) in specs.items():
        fo = _f(b[vo]["flops_per_replan_p99"])
        if vm:
            fm = _f(b[vm]["flops_per_replan_p99"])
            slope = (fo - fm) / (no - nm)
            fixed = fm - slope * nm
        else:
            slope, fixed = fo / no, 0.0
        budget = _f(b[vo]["budget_ms"])
        for mf in throughputs:
            cap = budget * 1e-3 * mf * 1e6
            n = int(math.floor((cap - fixed) / slope))
            row = {"controller": name, "mflops": mf, "budget_ms": budget, "unit": unit,
                   "fixed_flops": fixed, "flops_per_rollout_p99": slope, "max_rollouts": n,
                   "original_rollouts": no, "original_fits": no <= n}
            if name in ("mppi", "tube_mppi"):
                row["max_num_samples"] = n
            elif name == "cem":
                row["max_num_samples_at_4_iter"] = n // 4
                row["max_num_samples_at_3_iter"] = n // 3
                row["max_num_samples_at_2_iter"] = n // 2
            elif name == "icem":
                row["max_num_samples_at_3_iter"] = n // 3
                cap50 = 50e-3 * mf * 1e6        # if iCEM replanned at 20 Hz instead of 5 Hz
                row["max_num_samples_at_3_iter_20hz"] = int((cap50 - fixed) / slope) // 3
            elif name == "dwa":
                row["max_arcs"] = n
                row["max_angles_x_magnitudes"] = n // 3 - 4
            out.append(row)
    return out


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    ctrls = ["tube_mppi", "cem", "icem", "mppi", "minsnap", "dwa"]
    colors = dict(zip(ctrls, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(10, 6.6))
    top = max(s["time_s_mean"] for s in summary if s["success_rate"] > 0) * 1.06
    for v in dict.fromkeys(s["variant"] for s in summary):
        ss = sorted([s for s in summary if s["variant"] == v], key=lambda s: s["mflops"])
        c = colors[ss[0]["controller"]]
        ls = "--" if v.endswith("_mcu") else "-"
        xs = [s["mflops"] for s in ss]
        ys = [s["time_s_mean"] if s["success_rate"] > 0 else top for s in ss]
        ax.plot(xs, ys, ls=ls, color=c, lw=1.8, marker="o" if ls == "-" else "s", ms=6,
                label=v + (" (_mcu)" if ls == "--" else ""), alpha=0.9)
        for s, y in zip(ss, ys):
            if s["success_rate"] < 1:
                ax.scatter(s["mflops"], y, marker="x", s=90, color=c, zorder=5, lw=2.2)
                ax.annotate(f"{100 * s['success_rate']:.0f}%", (s["mflops"], y), textcoords="offset points",
                            xytext=(6, 4 if ls == "-" else -12), fontsize=8, color=c)
    ax.axhline(top, color="0.8", lw=0.8)
    ax.text(305, top, "no run reached the goal", va="center", fontsize=8, color="0.4")
    ax.set_xticks([100, 200, 300])
    ax.set_xlim(90, 340)
    ax.set_xlabel("assumed sustained MCU throughput (MFLOPS)")
    ax.set_ylabel("race time (s), successful runs, mean")
    ax.set_title("Race time vs MCU throughput, strong wind, 20 seeds, compute latency on\n"
                 "solid: original configs, dashed: _mcu configs; x = some runs failed (% = success rate)",
                 fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8, ncol=2, loc="upper right", bbox_to_anchor=(0.98, 0.93))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--reference", default="results/benchmark_mcu_20261206")
    args = ap.parse_args(argv)
    res = Path(args.results)
    rows = _read(res / "results.csv")
    summary = summarize(rows)
    _write(res / "sensitivity_summary.csv", summary)
    rep = reproduction(rows, args.reference)
    _write(res / "reproduction_100.csv", rep)
    rk = ranking(summary)
    _write(res / "ranking.csv", rk)
    ms = max_samples(args.reference, sorted({s["mflops"] for s in summary}))
    _write(res / "max_samples.csv", ms)
    plot(summary, res / "time_vs_throughput.png")
    print(f"reproduction at 100 MFLOPS: {sum(r['identical'] for r in rep)}/{len(rep)} runs identical to {args.reference}")
    for s in summary:
        print(f"{s['variant']:<15s} {s['mflops']:4.0f}  succ {s['success_rate']:.2f}  t {s['time_s_mean']:6.2f}±{s['time_s_std']:.2f}"
              f"  E {s['energy_j_mean']:6.1f}±{s['energy_j_std']:.1f}  miss {s['first_pass_misses_mean']:.2f}"
              f"  clr {s['min_clearance_obstacle_m_mean']:.3f}  hz {s['replan_hz_achieved']:5.2f}/{s['replan_hz_nominal']:.0f}"
              f"  p99 {s['solve_ms_p99_at_mflops']:6.1f}/{s['budget_ms']:.0f}ms fits {s['fits_budget_p99']}")
    for r in rk:
        print(f"  {r['mflops']:4.0f} #{r['rank']} {r['variant']:<14s} {r['success_rate']:.2f} {r['time_s_mean']:6.2f}")
    for r in ms:
        print({k: (round(v) if isinstance(v, float) and k.endswith("flops") else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
