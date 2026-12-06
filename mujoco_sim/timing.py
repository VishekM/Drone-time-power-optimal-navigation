"""Clean solve-time measurement and MCU compute / memory estimate, one controller at a time.

    python -m mujoco_sim.timing --configs configs/default.yaml configs/cem.yaml ... \
        --seeds 0 1 2 --wind strong --out results/benchmark_mcu_<date>

Single process, one thread: OMP / MKL / OpenBLAS / numexpr threads are set to 1
(the script re-executes itself with them set), the process is pinned to one
core (--cpu), and the CPU governor is set to "performance" if the user may do
that (otherwise the governor in use is recorded). Configs and seeds run one
after the other, never in parallel.

Per controller it records:
  planner     wall time of each replan (mean, p50, p99, max), the replan
              interval (its time budget) and whether p99 fits inside it.
              mppi / cem / dwa / tube_mppi: plan() every 0.05 s; icem: the iCEM
              optimisation every replan_interval ticks; minsnap: no online
              replanning (the spline is solved once at reset, "setup").
  low level   per 20 Hz tick, everything else in that tick: wind observer, CBF
              filter, and the LQR tracking step (icem: between replans; minsnap:
              its whole controller), per 500 Hz step: attitude loop + observer sums.
  MCU         FLOPs and memory per replan from mujoco_sim/mcu.py, evaluated on the
              same replans, and the estimated STM32H743 time at 100 / 300 MFLOPS.

Writes timing.csv, compute_budget.csv, compute_terms.csv, compute_formulas.txt and
timing_env.json to --out.
"""

from __future__ import annotations

import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")

if __name__ == "__main__" and any(os.environ.get(v) != "1" for v in _THREAD_VARS):
    env = {**os.environ, **{v: "1" for v in _THREAD_VARS}}
    os.execvpe(sys.executable, [sys.executable, "-m", "mujoco_sim.timing", *sys.argv[1:]], env)

import argparse        # noqa: E402
import csv             # noqa: E402
import json            # noqa: E402
import platform        # noqa: E402
import subprocess      # noqa: E402
import time            # noqa: E402
from datetime import datetime   # noqa: E402
from pathlib import Path        # noqa: E402

import numpy as np     # noqa: E402

from . import mcu      # noqa: E402
from .config import load_config   # noqa: E402


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as e:
        return f"unreadable ({e.__class__.__name__})"


def _try_governor(cpu: int) -> dict:
    """Try to set the governor to performance; record what happened and what is in use."""
    f = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
    before = _read(f)
    attempt = "already performance"
    if before != "performance":
        try:
            f.write_text("performance")
            attempt = "set via sysfs"
        except OSError as e:
            attempt = f"sysfs write failed: {e.__class__.__name__}"
            try:
                r = subprocess.run(["cpupower", "-c", str(cpu), "frequency-set", "-g", "performance"],
                                   capture_output=True, text=True, timeout=10)
                attempt += f"; cpupower exit {r.returncode}: {(r.stderr or r.stdout).strip()[:120]}"
            except (OSError, subprocess.SubprocessError) as e2:
                attempt += f"; cpupower failed: {e2.__class__.__name__}"
    return {"governor_before": before, "governor_attempt": attempt, "governor_in_use": _read(f),
            "energy_performance_preference": _read(f.parent / "energy_performance_preference"),
            "scaling_driver": _read(f.parent / "scaling_driver"),
            "max_freq_khz": _read(f.parent / "cpuinfo_max_freq")}


def _git(args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def _env_info(cpu: int) -> dict:
    import mujoco
    model = ""
    for line in _read("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    blas = ""
    try:
        from threadpoolctl import threadpool_info
        blas = [{k: d.get(k) for k in ("internal_api", "num_threads", "version")} for d in threadpool_info()]
    except ImportError:
        try:
            cfg = np.show_config(mode="dicts")
            blas = cfg.get("Build Dependencies", {}).get("blas", {})
        except TypeError:
            blas = "unknown"
    return {"cpu_model": model, "pinned_cpu": cpu, "logical_cpus": os.cpu_count(),
            **_try_governor(cpu),
            "python": platform.python_version(), "numpy": np.__version__, "mujoco": mujoco.__version__,
            "platform": platform.platform(), "blas": blas,
            "thread_env": {v: os.environ.get(v) for v in _THREAD_VARS},
            "git_commit": _git(["rev-parse", "--short", "HEAD"]),
            "git_dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"])),
            "date": datetime.now().isoformat(timespec="seconds")}


def _stats(x, scale=1.0):
    x = np.asarray(x, float) * scale
    if not len(x):
        return {"mean": float("nan"), "p50": float("nan"), "p99": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max()), "n": int(len(x))}


def time_one(config_path: str, seed: int, wind: str | None):
    """One episode with per-call timers. Returns raw lists and the controller."""
    from . import DroneEnv
    from .controllers import CONTROLLERS, make_controller
    from .logger import EpisodeLogger
    from .run import run_episode, set_wind

    cfg = load_config(config_path)
    cfg.sim.viewer, cfg.sim.realtime, cfg.sim.seed = False, False, int(seed)
    if wind:
        set_wind(cfg, wind)
    env = DroneEnv(cfg)
    params = dict(cfg.controller.params)
    if "seed" in CONTROLLERS[cfg.controller.name].defaults:
        params["seed"] = int(seed)
    ctrl = make_controller(cfg.controller.name, env.P, cfg.world, params, env)
    kind = mcu.kind(ctrl)

    rec = {"planner_s": [], "planner_flops": [], "terms": [], "tick_s": [], "step_s": [], "setup_s": 0.0}
    cur = {"planner": 0.0}
    planner_name = {"icem": "_plan_icem", "minsnap": None}.get(kind, "plan")

    if planner_name:
        inner = getattr(ctrl, planner_name)

        def timed_planner(*a, **kw):
            c0 = mcu.snapshot(ctrl)
            tic = time.perf_counter()
            out = inner(*a, **kw)
            dt = time.perf_counter() - tic
            f = mcu.flops(ctrl, mcu.delta(c0, mcu.snapshot(ctrl)))
            rec["planner_s"].append(dt)
            rec["planner_flops"].append(f["total"])
            rec["terms"].append(f)
            cur["planner"] += dt
            return out
        setattr(ctrl, planner_name, timed_planner)
    elif kind == "minsnap":                 # FLOPs of the 20 Hz LQR step (its only online work)
        inner_lqr = ctrl.plan

        def counted_lqr(*a, **kw):
            c0 = mcu.snapshot(ctrl)
            out = inner_lqr(*a, **kw)
            f = mcu.flops(ctrl, mcu.delta(c0, mcu.snapshot(ctrl)))
            rec["planner_flops"].append(f["total"])
            rec["terms"].append(f)
            return out
        ctrl.plan = counted_lqr

    inner_compute = ctrl.compute

    def timed_compute(obs):
        cur["planner"] = 0.0
        n0 = len(getattr(ctrl, "plan_times", []))
        tic = time.perf_counter()
        out = inner_compute(obs)
        dt = time.perf_counter() - tic
        if len(getattr(ctrl, "plan_times", [])) > n0:          # a 20 Hz tick
            rec["tick_s"].append(dt - cur["planner"])
        else:
            rec["step_s"].append(dt)
        return out
    ctrl.compute = timed_compute

    inner_reset = ctrl.reset

    def timed_reset(obs):
        tic = time.perf_counter()
        inner_reset(obs)
        rec["setup_s"] = time.perf_counter() - tic
    ctrl.reset = timed_reset

    logger = EpisodeLogger()
    run_episode(env, ctrl, logger, verbose=False)
    s = logger.summary(env)
    # The attitude step is inside every tick too: report the tick net of one step.
    step_mean = float(np.mean(rec["step_s"])) if rec["step_s"] else 0.0
    rec["tick_s"] = [max(t - step_mean, 0.0) for t in rec["tick_s"]]
    rec["summary"] = {k: s[k] for k in ("termination", "time_s", "energy_j")}
    return rec, ctrl, cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--wind", default="strong")
    ap.add_argument("--cpu", type=int, default=3, help="core to pin the process to")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.sched_setaffinity(0, {args.cpu})
    except (AttributeError, OSError) as e:
        print(f"could not pin to cpu {args.cpu}: {e}")
    info = _env_info(args.cpu)
    info["mcu"] = mcu.MCU
    info["op_weights"] = {"div": mcu.W_DIV, "sqrt": mcu.W_SQRT, "exp": mcu.W_EXP, "randn": mcu.W_RANDN}
    info["command"] = "python -m mujoco_sim.timing " + " ".join(sys.argv[1:] if argv is None else argv)
    print(json.dumps({k: info[k] for k in ("cpu_model", "pinned_cpu", "governor_in_use", "governor_attempt",
                                           "energy_performance_preference", "python", "numpy", "thread_env")},
                     indent=1))

    timing_rows, budget_rows, term_rows, formula_lines = [], [], [], []
    for cfg_path in args.configs:
        recs, ctrl, cfg = [], None, None
        for seed in args.seeds:
            tic = time.perf_counter()
            rec, ctrl, cfg = time_one(cfg_path, seed, args.wind)
            recs.append(rec)
            print(f"  {cfg_path:<28s} seed {seed}: {rec['summary']['termination']:<24s} "
                  f"t={rec['summary']['time_s']:6.2f}s  replans={len(rec['planner_s'])}  "
                  f"plan mean {1e3 * np.mean(rec['planner_s'] or [np.nan]):7.2f} ms  ({time.perf_counter() - tic:.0f} s)",
                  flush=True)
        name = Path(cfg_path).stem
        name = cfg.controller.name if name in ("default",) else name
        kind = mcu.kind(ctrl)
        budget_s = mcu.planner_interval(ctrl)
        pl = _stats(sum((r["planner_s"] for r in recs), []), 1e3)
        tk = _stats(sum((r["tick_s"] for r in recs), []), 1e3)
        st = _stats(sum((r["step_s"] for r in recs), []), 1e6)
        setup = _stats([r["setup_s"] for r in recs], 1e3)
        replan = "spline once at reset; LQR every 0.05 s" if kind == "minsnap" else f"{1 / budget_s:g} Hz"
        timing_rows.append({
            "variant": name, "controller": cfg.controller.name, "replan": replan,
            "budget_ms": 1e3 * budget_s, "replans": pl["n"],
            "plan_ms_mean": pl["mean"], "plan_ms_p50": pl["p50"], "plan_ms_p99": pl["p99"], "plan_ms_max": pl["max"],
            "p99_fits_budget": (pl["p99"] <= 1e3 * budget_s) if pl["n"] else "",
            "tick_ms_mean": tk["mean"], "tick_ms_p99": tk["p99"], "tick_ms_max": tk["max"],
            "attitude_step_us_mean": st["mean"], "attitude_step_us_p99": st["p99"],
            "setup_ms_mean": setup["mean"],
            "race_times_s": " ".join(f"{r['summary']['time_s']:.2f}" for r in recs),
            "terminations": " ".join(r["summary"]["termination"] for r in recs)})

        fl = np.array(sum((r["planner_flops"] for r in recs), []), float)
        mem = mcu.memory(ctrl)
        sz = mcu.sizes(ctrl)
        pess, opt = mcu.MCU["mflops_pess"] * 1e6, mcu.MCU["mflops_opt"] * 1e6
        f_mean, f_p99, f_max = float(fl.mean()), float(np.percentile(fl, 99)), float(fl.max())
        low = mcu.lowlevel_flops_per_s(ctrl)
        budget_rows.append({
            "variant": name, "controller": cfg.controller.name, **sz,
            "flops_per_replan_mean": f_mean, "flops_per_replan_p99": f_p99, "flops_per_replan_max": f_max,
            "working_kb": mem["working_kb"], "as_implemented_kb": mem["implemented_kb"],
            "static_table_kb": mem["static_kb"],
            "mcu_ms_pess_mean": 1e3 * f_mean / pess, "mcu_ms_pess_p99": 1e3 * f_p99 / pess,
            "mcu_ms_pess_max": 1e3 * f_max / pess,
            "mcu_ms_opt_mean": 1e3 * f_mean / opt, "mcu_ms_opt_p99": 1e3 * f_p99 / opt,
            "budget_ms": 1e3 * budget_s,
            "fits_time_pess_p99": 1e3 * f_p99 / pess <= 1e3 * budget_s,
            "fits_time_opt_p99": 1e3 * f_p99 / opt <= 1e3 * budget_s,
            "fits_sram": mem["working_kb"] <= mcu.MCU["sram_usable_kb"],
            "static_fits_flash": mem["static_kb"] <= mcu.MCU["flash_kb"],
            "lowlevel_mflops": low / 1e6,
            "replan_share_of_100mflops": (f_mean / budget_s) / pess})
        terms = {}
        for r in recs:
            for t in r["terms"]:
                for k2, v in t.items():
                    terms.setdefault(k2, []).append(v)
        term_rows.append({"variant": name, **{k2: float(np.mean(v)) for k2, v in terms.items()},
                          **{f"working:{k2}": v for k2, v in mem["working_terms"].items()},
                          **{f"static:{k2}": v for k2, v in mem["static_terms"].items()}})
        shapes = getattr(ctrl, "shapes", [])
        formula_lines += [f"[{name}]  {mcu.formulas(ctrl)}",
                          f"    sizes: {sz}",
                          "    exact SDF cost per point: " + ", ".join(
                              f"{s.name}={mcu.sdf_cost(s):g}" for s in shapes),
                          f"    FLOPs/replan mean {f_mean:,.0f}  p99 {f_p99:,.0f}  max {f_max:,.0f}",
                          "    mean terms: " + ", ".join(f"{k2}={float(np.mean(v)):,.0f}" for k2, v in terms.items()
                                                       if k2 != "total"),
                          f"    working memory (float32 words): {mem['working_terms']}",
                          f"    static tables (float32 words): {mem['static_terms']}", ""]

    with open(out / "timing_env.json", "w") as fh:
        json.dump(info, fh, indent=2)
    for fname, rows in (("timing.csv", timing_rows), ("compute_budget.csv", budget_rows),
                        ("compute_terms.csv", term_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
    ops = "\n".join(f"  {k:<24s} {v:g}" for k, v in mcu.OPS.items())
    (out / "compute_formulas.txt").write_text(
        "FLOP-equivalents per replan (mujoco_sim/mcu.py). Weights: divide = sqrt = 4, exp = 10, "
        "Gaussian sample = 10, everything else 1.\nMCU: " + json.dumps(mcu.MCU) + "\n\nBuilding blocks "
        "(per sample and step unless noted):\n" + ops + "\n\n" + "\n".join(formula_lines))

    print(f"\n{'variant':<14s} {'budget':>7s} {'mean':>8s} {'p50':>8s} {'p99':>8s} {'max':>8s} fits  "
          f"{'tick':>7s} {'att us':>7s}")
    for r in timing_rows:
        print(f"{r['variant']:<14s} {r['budget_ms']:6.0f}ms {r['plan_ms_mean']:8.2f} {r['plan_ms_p50']:8.2f} "
              f"{r['plan_ms_p99']:8.2f} {r['plan_ms_max']:8.2f} {str(r['p99_fits_budget']):5s} "
              f"{r['tick_ms_mean']:7.3f} {r['attitude_step_us_mean']:7.1f}")
    print(f"\n{'variant':<14s} {'MFLOP/replan':>12s} {'p99':>8s} {'work KB':>8s} {'static KB':>9s} "
          f"{'MCU ms pess/opt (p99)':>22s} {'budget':>7s} fits")
    for r in budget_rows:
        print(f"{r['variant']:<14s} {r['flops_per_replan_mean'] / 1e6:12.3f} {r['flops_per_replan_p99'] / 1e6:8.3f} "
              f"{r['working_kb']:8.1f} {r['static_table_kb']:9.1f} "
              f"{r['mcu_ms_pess_p99']:10.2f} / {r['mcu_ms_opt_p99']:8.2f} {r['budget_ms']:6.0f}ms "
              f"{r['fits_time_pess_p99'] and r['fits_sram']}")
    print(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()
