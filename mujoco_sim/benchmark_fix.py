"""Common time limit + CBF instrumentation: tables from the benchmark_fix sweeps.

Expects these sweep outputs under --dir (strong wind, 20 seeds; see meta.json in each):
  verify_logging              6 originals, free compute, config time limits (CBF logging on)
  free_cbf_on_40              6 originals, free compute, --duration 40
  latency_orig_40             6 originals, --latency mcu (100 MFLOPS), --duration 40
  mcu_lineup_lat_40           tube_mppi_mcu cem_mcu icem mppi_mcu minsnap dwa_mcu, --latency mcu, --duration 40
  free_cbf_off_40             as free_cbf_on_40 with --set cbf=false
  mcu_lineup_lat_cbf_off_40   as mcu_lineup_lat_40 with --set cbf=false

    python -m mujoco_sim.benchmark_fix --dir results/benchmark_fix_<date>

Writes to --dir:
  logging_check.csv        verify_logging vs results/benchmark_20261206 (strong), run by run
  latency_40_vs_25.csv     original configs + latency: success / crashes / timeouts / time, 40 s vs 25-40 s
  latency_changed_runs.csv runs whose outcome or time changed with the 40 s limit
  mcu_lineup_check.csv     _mcu line-up + latency at 40 s vs results/benchmark_mcu_20261206, run by run
  cbf_interventions.csv    CBF intervention statistics per controller (free compute; _mcu + latency)
  cbf_on_vs_off.csv        CBF on vs off per controller (free compute; _mcu + latency)
  verdicts.txt             one line per controller, and the flags
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

TIMING = {"wall_s", "solve_ms_mean", "solve_ms_p99", "setup_ms"}     # wall-clock, machine-dependent
CTRL_ORDER = ["mppi", "cem", "tube_mppi", "icem", "minsnap", "dwa"]
FLAG_FRAC = 0.10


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


def outcome(term):
    if term == "goal":
        return "finished"
    if term.startswith("collision:"):
        return "collision"
    return term


def compare(new, ref, key=("variant", "seed")):
    """Run-by-run comparison on every column both files have, except wall-clock timing."""
    idx = {tuple(r[k] for k in key): r for r in ref}
    out = []
    for r in new:
        q = idx.get(tuple(r[k] for k in key))
        if q is None:
            continue
        cols = [k for k in r if k in q and k not in TIMING]
        diff = [k for k in cols if r[k] != q[k]]
        out.append({"variant": r["variant"], "seed": r["seed"], "identical": not diff,
                    "columns_compared": len(cols), "differing": " ".join(diff),
                    "termination": r["termination"], "termination_ref": q["termination"],
                    "time_s": r["time_s"], "time_s_ref": q["time_s"],
                    "energy_j": r["energy_j"], "energy_j_ref": q["energy_j"]})
    return out


def group_stats(rows):
    ok = [r for r in rows if r["success"] == "True"]
    oc = Counter(outcome(r["termination"]) for r in rows)
    st = lambda k, src: (float(np.mean([_f(r[k]) for r in src])) if src else float("nan"),   # noqa: E731
                         float(np.std([_f(r[k]) for r in src])) if src else float("nan"))
    t, e = st("time_s", ok), st("energy_j", ok)
    g, c = st("gates_missed_first_pass", rows), st("min_clearance_obstacle_m", rows)
    coll = Counter(r["termination"].split(":", 1)[1] for r in rows if r["termination"].startswith("collision:"))
    return {"runs": len(rows), "success": len(ok), "collisions": oc["collision"], "timeouts": oc["timeout"],
            "out_of_bounds": oc["out_of_bounds"],
            "other_failures": len(rows) - len(ok) - oc["collision"] - oc["timeout"] - oc["out_of_bounds"],
            "collision_objects": ";".join(f"{k}:{v}" for k, v in coll.most_common()),
            "time_s_mean": t[0], "time_s_std": t[1], "energy_j_mean": e[0], "energy_j_std": e[1],
            "first_pass_misses_mean": g[0], "first_pass_misses_std": g[1],
            "min_clearance_m_mean": c[0], "min_clearance_m_std": c[1],
            "min_clearance_m_min": float(np.min([_f(r["min_clearance_obstacle_m"]) for r in rows]))}


def by_variant(rows):
    out = {}
    for r in rows:
        out.setdefault(r["variant"], []).append(r)
    return out


def ctrl_key(rows):
    return CTRL_ORDER.index(rows[0]["controller"]) if rows[0]["controller"] in CTRL_ORDER else 99


def latency_table(new, old):
    out, changed = [], []
    oldv = by_variant([r for r in old if r["variant"].endswith("+lat")])
    for v, rs in sorted(by_variant(new).items(), key=lambda kv: ctrl_key(kv[1])):
        o = oldv.get(v, [])
        a, b = group_stats(rs), group_stats(o)
        lim_old = sorted({_f(r["time_s"]) for r in o if r["termination"] == "timeout"})
        out.append({"variant": v, "limit_old_s": _old_limit(rs[0]["controller"]),
                    **{f"{k}_old": b[k] for k in ("success", "collisions", "timeouts", "out_of_bounds",
                                                    "time_s_mean", "time_s_std")},
                    "limit_new_s": 40.0,
                    **{f"{k}_new": a[k] for k in ("success", "collisions", "timeouts", "out_of_bounds",
                                                    "time_s_mean", "time_s_std", "energy_j_mean",
                                                    "collision_objects")},
                    "old_timeout_times": " ".join(f"{x:g}" for x in lim_old)})
        oi = {r["seed"]: r for r in o}
        for r in rs:
            q = oi.get(r["seed"])
            if q and (q["termination"] != r["termination"] or q["time_s"] != r["time_s"]
                      or q["energy_j"] != r["energy_j"]):
                changed.append({"variant": v, "seed": r["seed"], "old": q["termination"],
                                "old_time_s": _f(q["time_s"]), "new": r["termination"],
                                "new_time_s": _f(r["time_s"]), "new_energy_j": _f(r["energy_j"])})
    return out, changed


def _old_limit(ctrl):
    return {"minsnap": 35.0, "dwa": 40.0}.get(ctrl, 25.0)


def cbf_table(rows, setting):
    out = []
    for v, rs in sorted(by_variant(rows).items(), key=lambda kv: ctrl_key(kv[1])):
        fr = np.array([_f(r["cbf_intervention_frac"]) for r in rs])
        ep = np.array([_f(r["cbf_episodes"]) for r in rs])
        dm = np.array([_f(r["cbf_du_mean"]) for r in rs])
        dx = np.array([_f(r["cbf_du_max"]) for r in rs])
        bars = Counter()
        for r in rs:
            for kv in filter(None, r["cbf_barriers"].split(";")):
                k, n = kv.rsplit(":", 1)
                bars[k] += int(n)
        tot = sum(bars.values())
        w = np.array([_f(r["cbf_intervention_frac"]) * _f(r["cbf_calls"]) for r in rs])
        out.append({"setting": setting, "variant": v, "controller": rs[0]["controller"], "runs": len(rs),
                    "intervention_frac_mean": float(fr.mean()), "intervention_frac_max": float(fr.max()),
                    "runs_over_10pct": int((fr > FLAG_FRAC).sum()),
                    "episodes_mean": float(ep.mean()), "episodes_max": int(ep.max()),
                    "du_mean": float(np.sum(dm * w) / w.sum()) if w.sum() else 0.0,
                    "du_max": float(dx.max()),
                    "top_barrier": bars.most_common(1)[0][0] if bars else "",
                    "top_barrier_share": bars.most_common(1)[0][1] / tot if tot else float("nan"),
                    "barriers": ";".join(f"{k}:{n}" for k, n in bars.most_common())})
    return out


def on_off_table(on, off, setting):
    out = []
    offv = by_variant(off)
    for v, rs in sorted(by_variant(on).items(), key=lambda kv: ctrl_key(kv[1])):
        a, b = group_stats(rs), group_stats(offv[v])
        row = {"setting": setting, "variant": v, "controller": rs[0]["controller"]}
        for k in ("success", "collisions", "timeouts", "out_of_bounds", "collision_objects", "time_s_mean",
                  "energy_j_mean", "first_pass_misses_mean", "min_clearance_m_mean", "min_clearance_m_min"):
            row[f"{k}_on"], row[f"{k}_off"] = a[k], b[k]
        on_s = {r["seed"]: r for r in rs}
        row["seeds_identical_on_off"] = sum(on_s[r["seed"]]["time_s"] == r["time_s"]
                                            and on_s[r["seed"]]["energy_j"] == r["energy_j"]
                                            for r in offv[v])
        out.append(row)
    return out


def verdicts(onoff, cbf):
    lines, flags = [], []
    fr = {(c["setting"], c["variant"]): c for c in cbf}
    for r in onoff:
        c = fr.get((r["setting"], r["variant"]))
        lost = r["success_on"] - r["success_off"]
        crashes = r["collisions_off"] + r["out_of_bounds_off"]
        crashes_on = r["collisions_on"] + r["out_of_bounds_on"]
        frac = f"CBF changes {100 * c['intervention_frac_mean']:.1f}% of commands" if c else ""
        if crashes <= crashes_on:
            why = "planner: as many or fewer crashes without the CBF"
        elif crashes - crashes_on <= 1:
            why = "mostly planner: one extra crash without the CBF"
        else:
            why = "depends on the CBF"
        lines.append(f"[{r['setting']}] {r['variant']}: {why} (success {r['success_on']}/20 -> "
                     f"{r['success_off']}/20 with cbf off, crashes {crashes_on} -> {crashes}"
                     f"{' (' + r['collision_objects_off'] + ')' if r['collision_objects_off'] else ''}; "
                     f"{frac}, top barrier {c['top_barrier'] if c else '-'}).")
        if crashes > crashes_on or lost > 0:
            flags.append(f"[{r['setting']}] {r['variant']}: cbf off -> {crashes} crash(es) vs {crashes_on} "
                         f"with it ({r['collision_objects_off'] or 'out of bounds'})")
    for c in cbf:
        if c["intervention_frac_mean"] > FLAG_FRAC or c["runs_over_10pct"]:
            flags.append(f"[{c['setting']}] {c['variant']}: CBF changes {100 * c['intervention_frac_mean']:.1f}% "
                         f"of commands on average ({c['runs_over_10pct']}/20 runs over 10%, max "
                         f"{100 * c['intervention_frac_max']:.1f}%)")
    return lines, flags


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref-free", default="results/benchmark_20261206")
    ap.add_argument("--ref-mcu", default="results/benchmark_mcu_20261206")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    R = lambda name: _read(d / name / "results.csv")   # noqa: E731

    ref_free = [r for r in _read(Path(a.ref_free) / "results.csv") if r["wind"] == "strong"]
    ref_mcu = _read(Path(a.ref_mcu) / "results.csv")
    chk = compare(R("verify_logging"), ref_free, key=("controller", "seed"))
    _write(d / "logging_check.csv", chk)
    print(f"logging check: {sum(c['identical'] for c in chk)}/{len(chk)} runs identical to {a.ref_free} "
          f"(all columns but wall-clock timing)")

    free40 = R("free_cbf_on_40")
    c40 = compare(free40, ref_free, key=("controller", "seed"))
    print(f"free compute at 40 s vs config limits: {sum(c['identical'] for c in c40)}/{len(c40)} identical")

    lat, changed = latency_table(R("latency_orig_40"), ref_mcu)
    _write(d / "latency_40_vs_25.csv", lat)
    _write(d / "latency_changed_runs.csv", changed)

    mcu40 = R("mcu_lineup_lat_40")
    mchk = compare(mcu40, ref_mcu)
    _write(d / "mcu_lineup_check.csv", mchk)
    print(f"_mcu line-up + latency at 40 s: {sum(c['identical'] for c in mchk)}/{len(mchk)} runs identical "
          f"to {a.ref_mcu}")

    cbf = cbf_table(free40, "free") + cbf_table(mcu40, "mcu+lat")
    _write(d / "cbf_interventions.csv", cbf)
    onoff = on_off_table(free40, R("free_cbf_off_40"), "free") + \
        on_off_table(mcu40, R("mcu_lineup_lat_cbf_off_40"), "mcu+lat")
    _write(d / "cbf_on_vs_off.csv", onoff)
    lines, flags = verdicts(onoff, cbf)
    with open(d / "verdicts.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n\nFlags:\n" + "\n".join(flags or ["none"]) + "\n")

    print("\nLatency column (original configs + MCU latency 100 MFLOPS)")
    for r in lat:
        print(f"  {r['variant']:<14s} old ({r['limit_old_s']:.0f}s) {r['success_old']:2d} ok {r['collisions_old']:2d} coll "
              f"{r['timeouts_old']:2d} to {r['out_of_bounds_old']} oob t {r['time_s_mean_old']:6.2f}   "
              f"new (40s) {r['success_new']:2d} ok {r['collisions_new']:2d} coll {r['timeouts_new']:2d} to "
              f"{r['out_of_bounds_new']} oob t {r['time_s_mean_new']:6.2f}±{r['time_s_std_new']:.2f} "
              f"E {r['energy_j_mean_new']:6.1f}  {r['collision_objects_new']}")
    print("  changed runs:")
    for c in changed:
        print(f"    {c['variant']:<14s} seed {c['seed']:>2s}: {c['old']} {c['old_time_s']:.2f}s -> "
              f"{c['new']} {c['new_time_s']:.2f}s")
    print("\nCBF interventions")
    for c in cbf:
        print(f"  {c['setting']:<8s} {c['variant']:<18s} frac {100 * c['intervention_frac_mean']:5.2f}% "
              f"(max {100 * c['intervention_frac_max']:5.2f}%, >10%: {c['runs_over_10pct']:2d}) "
              f"episodes {c['episodes_mean']:5.2f} (max {c['episodes_max']}) |du| mean {c['du_mean']:.2f} "
              f"max {c['du_max']:.2f}  top {c['top_barrier']} ({100 * c['top_barrier_share']:.0f}%)")
    print("\nCBF on vs off")
    for r in onoff:
        print(f"  {r['setting']:<8s} {r['variant']:<18s} succ {r['success_on']:2d}/{r['success_off']:2d} "
              f"coll {r['collisions_on']}/{r['collisions_off']} oob {r['out_of_bounds_on']}/{r['out_of_bounds_off']} "
              f"to {r['timeouts_on']}/{r['timeouts_off']} t {r['time_s_mean_on']:6.2f}/{r['time_s_mean_off']:6.2f} "
              f"E {r['energy_j_mean_on']:6.1f}/{r['energy_j_mean_off']:6.1f} "
              f"miss {r['first_pass_misses_mean_on']:.2f}/{r['first_pass_misses_mean_off']:.2f} "
              f"clr {r['min_clearance_m_mean_on']:.3f}/{r['min_clearance_m_mean_off']:.3f} "
              f"(min {r['min_clearance_m_min_on']:.3f}/{r['min_clearance_m_min_off']:.3f}) "
              f"same {r['seeds_identical_on_off']}  off: {r['collision_objects_off']}")
    print("\n" + "\n".join(lines) + "\n\nFlags:\n" + "\n".join(flags or ["none"]))


if __name__ == "__main__":
    main()
