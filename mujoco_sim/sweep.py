"""Parallel runner: every (config, wind, value, seed) combination, headless.

Parameter sweep (one config, one param):
    python -m mujoco_sim.sweep --config configs/power_sweep.yaml
    python -m mujoco_sim.sweep --config configs/power_sweep.yaml --values 0 100 1000 --seeds 0 1 2
    python -m mujoco_sim.sweep --param v_max --values 2 3 4 4.8 --wind nominal

Benchmark (several controllers x wind presets, no param):
    python -m mujoco_sim.sweep --configs configs/cem.yaml configs/dwa.yaml \
        --wind none nominal strong --num-seeds 20 --out results/benchmark_<date>

Real-time compute (simulated MCU solve time, see mujoco_sim/mcu.py):
    python -m mujoco_sim.sweep --configs configs/cem.yaml configs/cem_mcu.yaml \
        --wind strong --latency off mcu --num-seeds 20 --out results/benchmark_mcu_<date>
  --latency mcu: each replan becomes available only after its estimated
  STM32H743 solve time at --mcu-mflops (default 100, pessimistic; several values
  run each, e.g. --mcu-mflops 100 200 300); a planner that cannot keep up falls
  behind. off: the sim waits for the planner (free compute).

With --config only, the parameter, values and seeds default to the config's
sweep: section. With --configs, there is no parameter unless --param is given.
A plain param name is a controller param; a dotted path sets any config field
(e.g. wind.sigma, battery.capacity_mah). --wind takes wind presets (none |
nominal | strong) or model names; without it each config's own wind is used.
Each seed sets both the wind (sim.seed) and the controller's sampling noise
(controller param seed, if the controller has one).

Writes <out>/ with:
  results.csv       one row per run: metrics (mujoco_sim/metrics.py) + the
                    resolved wind params actually used
  summary.csv       per (controller, wind[, value]): run count, success rate,
                    mean and std of every metric. time / energy / power / path
                    length average successful runs only; everything else all runs
  extra_vs_none.csv per controller and wind: extra time and energy vs wind "none"
                    (when "none" is one of the winds)
  wind_params.json  the resolved wind for each wind label
  meta.json         command, git commit, seeds, date
  pareto.png        (param sweeps) energy vs time by value, and time / energy /
                    power against the value
  energy_vs_time.png (several controllers or winds) energy vs time, coloured by
                    variant, marker by wind
  time_vs_compute.csv, time_vs_mcu_compute.png (with --latency): race time per
                    controller with free compute, with real-time latency, and
                    for its _mcu variant; race time vs estimated MCU time per replan

Rows and summaries are labelled by variant: the controller name (or the config
name, e.g. cem_mcu, when it differs), with "+lat" when latency was simulated.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import subprocess
import sys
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


METRIC_SUCCESS_ONLY = ("time_s", "energy_j", "mean_power_w", "path_length_m")


def variant_name(config_path: str, controller: str, latency) -> str:
    stem = Path(config_path).stem
    base = controller if stem in ("default", "power_sweep", controller) else stem
    if not latency:
        return base
    return base + ("+lat" if float(latency) == 100.0 else f"+lat{float(latency):g}")


def run_one(config_path: str, param, value, seed: int, wind=None, latency=None, duration=None,
            overrides=(), traj_dir=None) -> dict:
    """latency: None (free compute) or sustained MFLOPS of the simulated MCU.
    duration: episode time limit (s) replacing the config's sim.duration.
    overrides: (dotted name, value) pairs applied to the config, as --set."""
    from . import DroneEnv
    from .controllers import CONTROLLERS, make_controller
    from .logger import EpisodeLogger
    from .metrics import MetricsRecorder
    from .run import run_episode, set_wind
    from .wind import resolve_wind

    cfg = load_config(config_path)
    cfg.sim.viewer, cfg.sim.realtime, cfg.sim.seed = False, False, int(seed)
    if wind is not None:
        set_wind(cfg, wind)
    if param:
        _set(cfg, param, value)
    if duration is not None:
        cfg.sim.duration = float(duration)
    for k, v in overrides:
        _set(cfg, k, v)
    env = DroneEnv(cfg)
    params = dict(cfg.controller.params)
    if "seed" in getattr(CONTROLLERS[cfg.controller.name], "defaults", {}):
        params["seed"] = int(seed)
    ctrl = make_controller(cfg.controller.name, env.P, cfg.world, params, env)
    if latency:
        from .mcu import LatencyModel
        if not hasattr(ctrl, "_compute_latency"):
            raise ValueError(f"{cfg.controller.name}: no compute-latency support")
        ctrl.latency_model = LatencyModel(float(latency))
    logger, rec = EpisodeLogger(), MetricsRecorder(env, ctrl)
    tic = time.perf_counter()
    run_episode(env, ctrl, logger, metrics=rec, verbose=False)
    m = rec.summary(logger.summary(env))
    vname = variant_name(config_path, cfg.controller.name, latency)
    if traj_dir is not None:          # position, velocity, gate index at every control step
        a = logger.arrays()
        np.savez_compressed(Path(traj_dir) / f"{vname}_{wind}_{seed}.npz", t=a["t"],
                            pos=a["state"][:, 0:3], vel=a["state"][:, 3:6], gate_index=a["gate_index"])
    w = resolve_wind(cfg.wind)
    label = wind if wind is not None else (w["preset"] or w["model"])
    wp = w["params"]
    return {"variant": vname,
            "controller": cfg.controller.name, "config": config_path, "wind": label,
            "latency_mflops": float(latency) if latency else 0.0,
            "value": value, "seed": seed, **m,
            "wind_model": w["model"], "wind_sigma": w["sigma"], "wind_theta": w["theta"],
            "wind_base_shear_strength": wp.get("base_shear_strength", float("nan")),
            "wind_turbulence_sigma": wp.get("turbulence_sigma", float("nan")),
            "wind_shear_width": wp.get("shear_width", float("nan")),
            "wind_json": json.dumps(w, sort_keys=True),
            "wall_s": time.perf_counter() - tic}


def pareto_mask(x, y):
    """True for points not dominated (lower x and lower y are better)."""
    x, y = np.asarray(x), np.asarray(y)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        keep[i] = not np.any((x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i])))
    return keep


def _numeric(rows):
    keys = []
    for r in rows:
        for k, v in r.items():
            if k not in keys and k not in ("value", "seed", "wall_s", "latency_mflops") \
                    and isinstance(v, (int, float, bool)) and not k.startswith("wind_"):
                keys.append(k)
    return keys


def summarize(rows, groups):
    """groups: list of (variant, wind, value). Mean / std of each metric per group."""
    keys = _numeric(rows)
    out = []
    for c, w, v in groups:
        rs = [r for r in rows if r["variant"] == c and r["wind"] == w and r["value"] == v]
        ok = [r for r in rs if r["success"]]
        d = {"variant": c, "controller": rs[0]["controller"], "config": rs[0]["config"],
             "latency_mflops": rs[0]["latency_mflops"], "wind": w, "value": v, "runs": len(rs),
             "success_rate": len(ok) / max(len(rs), 1)}
        oc = [r.get("outcome", "") for r in rs]
        for o in ("finished", "collision", "timeout", "out_of_bounds"):
            d[f"n_{o}"] = oc.count(o)
        d["n_other"] = len(oc) - sum(d[f"n_{o}"] for o in ("finished", "collision", "timeout", "out_of_bounds"))
        d["collision_objects"] = ";".join(sorted({r["collision_object"] for r in rs if r.get("collision_object")}))
        for k in keys:
            if k == "success":
                continue
            src = ok if k in METRIC_SUCCESS_ONLY else rs
            x = np.array([float(r[k]) for r in src if k in r], float)
            x = x[np.isfinite(x)]
            d[f"{k}_mean"] = float(np.mean(x)) if len(x) else float("nan")
            d[f"{k}_std"] = float(np.std(x)) if len(x) else float("nan")
        out.append(d)
    return out


def extra_vs_none(summary):
    """Per controller and wind: extra time and energy vs the "none" wind (same value)."""
    out = []
    for s in summary:
        if s["wind"] == "none":
            continue
        base = [b for b in summary if b["variant"] == s["variant"] and b["value"] == s["value"]
                and b["wind"] == "none"]
        if not base:
            continue
        b = base[0]
        dt, de = s["time_s_mean"] - b["time_s_mean"], s["energy_j_mean"] - b["energy_j_mean"]
        out.append({"variant": s["variant"], "wind": s["wind"], "value": s["value"],
                    "time_none_s": b["time_s_mean"], "time_s": s["time_s_mean"],
                    "extra_time_s": dt, "extra_time_pct": 100 * dt / b["time_s_mean"],
                    "energy_none_j": b["energy_j_mean"], "energy_j": s["energy_j_mean"],
                    "extra_energy_j": de, "extra_energy_pct": 100 * de / b["energy_j_mean"],
                    "success_rate_none": b["success_rate"], "success_rate": s["success_rate"]})
    return out


def plot_benchmark(rows, summary, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ctrls = list(dict.fromkeys(s["variant"] for s in summary))
    winds = list(dict.fromkeys(s["wind"] for s in summary))
    pal = plt.get_cmap("tab10" if len(ctrls) <= 10 else "tab20").colors
    colors = {c: pal[i % len(pal)] for i, c in enumerate(ctrls)}
    marks = dict(zip(winds, ["o", "s", "^", "D", "v", "P"]))
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    for r in rows:
        if r["success"]:
            ax.scatter(r["time_s"], r["energy_j"], color=colors[r["variant"]], marker=marks[r["wind"]],
                       s=14, alpha=0.25, lw=0)
    for s in summary:
        if s["success_rate"] == 0:
            continue
        ax.errorbar(s["time_s_mean"], s["energy_j_mean"], xerr=s["time_s_std"], yerr=s["energy_j_std"],
                    color=colors[s["variant"]], marker=marks[s["wind"]], ms=9, mec="k", mew=0.8,
                    capsize=2.5, lw=1, zorder=4)
    for c in ctrls:                                   # connect a controller's winds
        pts = [(s["time_s_mean"], s["energy_j_mean"]) for w in winds for s in summary
               if s["variant"] == c and s["wind"] == w and s["success_rate"] > 0]
        if len(pts) > 1:
            ax.plot(*zip(*pts), color=colors[c], lw=0.8, alpha=0.6, zorder=3)
    failed = [s for s in summary if s["success_rate"] < 1]
    handles = [Line2D([], [], color=colors[c], marker="o", ls="", ms=8, label=c) for c in ctrls]
    handles += [Line2D([], [], color="0.3", marker=marks[w], ls="", ms=8, mfc="none", label=f"wind: {w}")
                for w in winds]
    ax.legend(handles=handles, fontsize=8.5, loc="upper left", ncol=2)
    note = "dots = runs, big markers = mean ± std (successful runs only)"
    if failed:
        note += "\nnot reaching the goal: " + ", ".join(
            f"{s['variant']}/{s['wind']} {100 * (1 - s['success_rate']):.0f}%" for s in failed)
    ax.set_title("Energy vs race time, all variants and winds\n" + note, fontsize=9.5)
    ax.set_xlabel("race time (s)"); ax.set_ylabel("energy used (J)")
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _kind(s):
    if Path(s["config"]).stem.endswith("_mcu"):
        return "mcu"
    return "lat" if s["latency_mflops"] else "free"


def time_vs_compute(summary):
    """Per controller (and wind): free compute -> real-time latency -> _mcu variant (with latency;
    and without, if it was run, which separates the cost of the cut from the cost of the latency)."""
    out = []
    keys = list(dict.fromkeys((s["controller"], s["wind"], s["value"]) for s in summary))
    for c, w, v in keys:
        grp = {}
        for s in summary:
            if s["controller"] == c and s["wind"] == w and s["value"] == v:
                k = _kind(s) + ("" if _kind(s) != "mcu" or s["latency_mflops"] else "_free")
                grp.setdefault(k, s)
        if "free" not in grp:
            continue
        d = {"controller": c, "wind": w, "value": v,
             "budget_ms": grp["free"].get("replan_budget_ms_mean", float("nan")),
             "mcu_ms_orig": grp["free"].get("mcu_ms_pess_mean_mean", float("nan"))}
        for k, label in (("free", "free"), ("lat", "lat"), ("mcu_free", "mcu_free"), ("mcu", "mcu_lat")):
            g = grp.get(k)
            d[f"success_{label}"] = g["success_rate"] if g else float("nan")
            d[f"time_{label}_s"] = g["time_s_mean"] if g else float("nan")
            d[f"time_{label}_std"] = g["time_s_std"] if g else float("nan")
            d[f"energy_{label}_j"] = g["energy_j_mean"] if g else float("nan")
        g = grp.get("mcu")
        d["variant_mcu"] = g["variant"] if g else ""
        d["mcu_ms_mcu"] = g.get("mcu_ms_pess_mean_mean", float("nan")) if g else float("nan")
        d["dtime_lat_vs_free_s"] = d["time_lat_s"] - d["time_free_s"]
        d["dtime_mcu_vs_free_s"] = d["time_mcu_lat_s"] - d["time_free_s"]
        out.append(d)
    return out


def plot_mcu(summary, path):
    """Race time vs estimated MCU time per replan, one point per variant (log x)."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ctrls = list(dict.fromkeys(s["controller"] for s in summary))
    colors = dict(zip(ctrls, plt.get_cmap("tab10").colors))
    marks = {"free": ("o", "original, free compute"), "lat": ("s", "original, MCU latency"),
             "mcu": ("^", "_mcu variant, MCU latency"), "mcu_free": ("v", "_mcu variant, free compute")}
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ok_t = [s["time_s_mean"] for s in summary if s["success_rate"] > 0]
    y_fail = (max(ok_t) if ok_t else 30.0) * 1.08
    for c in ctrls:
        pts = {}
        for s in summary:
            if s["controller"] != c:
                continue
            k = _kind(s) if (_kind(s) != "mcu" or s["latency_mflops"]) else "mcu_free"
            x = s.get("mcu_ms_pess_mean_mean", float("nan"))
            if not np.isfinite(x):
                continue
            m = marks[k][0]
            if s["success_rate"] > 0:
                y = s["time_s_mean"]
                ax.errorbar(x, y, yerr=s["time_s_std"], color=colors[c], marker=m, ms=9, mec="k", mew=0.8,
                            capsize=3, ls="", zorder=4)
                if s["success_rate"] < 1:
                    ax.annotate(f"{100 * s['success_rate']:.0f}%", (x, y), textcoords="offset points",
                                xytext=(7, -12), fontsize=8, color=colors[c])
            else:
                y = y_fail
                ax.scatter(x, y, color=colors[c], marker="x", s=80, zorder=4)
                ax.annotate("0%", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=colors[c])
            pts[k] = (x, y)
        for a, b in (("free", "lat"), ("lat", "mcu")):
            if a in pts and b in pts:
                ax.annotate("", pts[b], pts[a], arrowprops=dict(arrowstyle="->", color=colors[c], lw=1.0,
                                                              alpha=0.7))
    budgets = sorted({s.get("replan_budget_ms_mean") for s in summary
                      if np.isfinite(s.get("replan_budget_ms_mean", float("nan")))})
    for b in budgets:
        ax.axvline(b, color="0.35", ls="--", lw=0.9)
        ax.text(b, ax.get_ylim()[0], f" {b:g} ms budget", rotation=90, va="bottom", ha="right", fontsize=8,
                color="0.3")
    ax.axhline(y_fail, color="0.8", lw=0.8)
    ax.text(ax.get_xlim()[0], y_fail, " no run reached the goal", va="bottom", fontsize=8, color="0.4")
    ax.set_xscale("log")
    ax.set_xlabel("estimated STM32H743 time per replan (ms, 100 MFLOPS, log scale)")
    ax.set_ylabel("race time (s), successful runs, mean ± std")
    handles = [Line2D([], [], color=colors[c], marker="o", ls="", ms=8, label=c) for c in ctrls]
    handles += [Line2D([], [], color="0.3", marker=m, ls="", ms=8, mfc="none", label=l) for m, l in marks.values()]
    ax.legend(handles=handles, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("Race time vs compute per replan (arrows: free compute -> MCU latency -> _mcu variant)",
                 fontsize=10)
    ax.grid(True, which="both", ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot(rows, summary, param, path):
    """Param sweep figure (one controller, one wind)."""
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
    tm = np.array([s["time_s_mean"] for s in good]); em = np.array([s["energy_j_mean"] for s in good])
    ax.plot(tm, em, color="0.4", lw=1, zorder=2)
    front = pareto_mask(tm, em)
    for s, f in zip(good, front):
        ax.errorbar(s["time_s_mean"], s["energy_j_mean"], xerr=s["time_s_std"], yerr=s["energy_j_std"],
                    fmt="o", ms=9 if f else 7, color=cmap(norm(s["value"])), mec="k" if f else "none",
                    mew=1.6, capsize=3, zorder=4)
        ax.annotate(f"{s['value']:g}" + ("" if s["success_rate"] == 1 else f" ({100 * s['success_rate']:.0f}%)"),
                    (s["time_s_mean"], s["energy_j_mean"]), textcoords="offset points", xytext=(7, 5), fontsize=8.5)
    ax.set_xlabel("race time (s)"); ax.set_ylabel("energy used (J)")
    ax.set_title(f"Time vs energy, by {param}\n(dots = runs, x = failed, circles = mean ± std, "
                 f"black edge = Pareto front)", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label=param)

    ax = axs[1]
    ax.errorbar(vals, [s["time_s_mean"] for s in summary], yerr=[s["time_s_std"] for s in summary],
                fmt="o-", color="#3182ce", capsize=3, label="time")
    ax.set_ylabel("race time (s)", color="#3182ce"); ax.set_xlabel(param)
    ax2 = ax.twinx()
    ax2.errorbar(vals, [s["energy_j_mean"] for s in summary], yerr=[s["energy_j_std"] for s in summary],
                 fmt="s--", color="#c53030", capsize=3, label="energy")
    ax2.set_ylabel("energy (J)", color="#c53030")
    for s in summary:
        ax.annotate(f"{100 * s['success_rate']:.0f}%", (s["value"], s["time_s_mean"]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7.5, color="0.35")
    ax.set_title("Time and energy (successful runs; % = success rate)", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)

    ax = axs[2]
    ax.plot(vals, [s["mean_power_w_mean"] for s in summary], "o-", color="#c53030", label="mean power (W)")
    ax.set_ylabel("mean power (W)", color="#c53030"); ax.set_xlabel(param)
    ax3 = ax.twinx()
    ax3.plot(vals, [s["max_speed_mps_mean"] for s in summary], "s--", color="#2f855a", label="max speed")
    ax3.set_ylabel("max speed (m/s)", color="#2f855a")
    ax.set_title("Mean power and top speed", fontsize=10)
    ax.grid(True, ls="--", alpha=0.4)
    if log_x:
        for a in (axs[1], axs[2]):
            a.set_xscale("symlog", linthresh=pos.min())

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _git_commit():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
        return rev, dirty
    except OSError:
        return "", None


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/power_sweep.yaml", help="single config (param sweep)")
    ap.add_argument("--configs", nargs="+", help="several configs (benchmark); no param unless --param")
    ap.add_argument("--param")
    ap.add_argument("--values", nargs="+", type=float)
    ap.add_argument("--wind", nargs="+", help="wind presets (none nominal strong) or model names")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--num-seeds", type=int, help="seeds 0 .. N-1 (instead of --seeds)")
    ap.add_argument("--latency", nargs="+", choices=["off", "mcu"], default=["off"],
                    help="off: free compute; mcu: simulated MCU solve time per replan (both: run each)")
    ap.add_argument("--mcu-mflops", "--mflops", dest="mflops", nargs="+", type=float, default=[100.0],
                    help="sustained MCU MFLOPS for --latency mcu (default 100); several values run each")
    ap.add_argument("--duration", type=float,
                    help="episode time limit (s) for every run, replacing each config's sim.duration")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                    help="config overrides for every run, e.g. cbf=false (controller param) or "
                         "sim.terminate_on_collision=false; values are parsed as YAML")
    ap.add_argument("--save-traj", action="store_true",
                    help="save each run's trajectory (t, pos, vel, gate index) to <out>/traj/*.npz")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    import yaml
    overrides = []
    for kv in args.set:
        k, sep, v = kv.partition("=")
        if not sep:
            ap.error(f"--set expects NAME=VALUE, got {kv!r}")
        overrides.append((k.strip(), yaml.safe_load(v)))
    overrides = tuple(overrides)
    configs = args.configs or [args.config]
    cfg = load_config(configs[0])
    sw = cfg.sweep
    if args.configs:
        param = args.param
        values = [float(v) for v in args.values] if (param and args.values) else ([float(v) for v in sw.values]
                                                                               if param else [None])
    else:
        param = args.param or sw.param
        values = [float(v) for v in (args.values or sw.values)]
    if args.num_seeds:
        seeds = list(range(args.num_seeds))
    else:
        seeds = [int(x) for x in (args.seeds or sw.seeds)]
    winds = args.wind or [None]
    jobs = args.jobs if args.jobs is not None else sw.jobs
    jobs = jobs or os.cpu_count() or 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or Path(cfg.sim.output_dir) / f"{stamp}_sweep_{param or 'benchmark'}")
    out.mkdir(parents=True, exist_ok=True)
    lats = ([None] if "off" in args.latency else []) + \
        ([float(m) for m in dict.fromkeys(args.mflops)] if "mcu" in args.latency else [])
    traj_dir = None
    if args.save_traj:
        traj_dir = out / "traj"
        traj_dir.mkdir(exist_ok=True)
    tasks = [(c, w, v, s, la) for c in configs for la in lats for w in winds for v in values for s in seeds]
    print(f"{len(configs)} config(s) x latency {args.latency} x winds {winds} x "
          f"{param or 'no param'}{'=' + str(values) if param else ''} x {len(seeds)} seeds: "
          f"{len(tasks)} runs on {jobs} processes")
    from .run import set_wind
    from .wind import format_wind, resolve_wind
    for w in winds:                              # sanity check: the wind each label resolves to
        c = load_config(configs[0])
        if w is not None:
            set_wind(c, w)
        print(f"  [{w or 'config'}] {format_wind(resolve_wind(c.wind))}")

    rows, tic = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(run_one, c, param, v, s, w, la, args.duration, overrides, traj_dir): (c, w, v, s, la) for c, w, v, s, la in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            pv = f" {param}={r['value']:g}" if param else ""
            print(f"  [{i:3d}/{len(tasks)}] {r['variant']:<16s} wind={r['wind']:<8s}{pv} seed={r['seed']:<3d} "
                  f"{r['termination']:<26s} t={r['time_s']:6.2f}s  E={r['energy_j']:6.1f}J", flush=True)
    order = {c: i for i, c in enumerate(configs)}
    lorder = {la: i for i, la in enumerate(lats)}
    worder = {w: i for i, w in enumerate(winds)}
    key_w = lambda r: worder.get(r["wind"], worder.get(None, 0))   # noqa: E731
    rows.sort(key=lambda r: (order[r["config"]], lorder[r["latency_mflops"] or None], key_w(r),
                             r["value"] if r["value"] is not None else 0, r["seed"]))

    # Resolved wind per label (and check every run with that label used the same wind).
    wind_params, consistent = {}, True
    for r in rows:
        w = json.loads(r["wind_json"])
        if r["wind"] in wind_params and wind_params[r["wind"]] != w:
            consistent = False
        wind_params.setdefault(r["wind"], w)
    with open(out / "wind_params.json", "w") as fh:
        json.dump(wind_params, fh, indent=2)

    groups = list(dict.fromkeys((r["variant"], r["wind"], r["value"]) for r in rows))
    summary = summarize(rows, groups)
    _write_csv(out / "results.csv", [{k: v for k, v in r.items() if k != "wind_json"} for r in rows])
    _write_csv(out / "summary.csv", summary)
    extra = extra_vs_none(summary)
    if extra:
        _write_csv(out / "extra_vs_none.csv", extra)
    lat_values = {r["latency_mflops"] for r in rows if r["latency_mflops"]}
    tvc = time_vs_compute(summary) if len(lat_values) == 1 else []   # one throughput only
    if tvc:
        _write_csv(out / "time_vs_compute.csv", tvc)
    rev, dirty = _git_commit()
    with open(out / "meta.json", "w") as fh:
        json.dump({"command": "python -m mujoco_sim.sweep " + " ".join(sys.argv[1:] if argv is None else argv),
                   "date": datetime.now().isoformat(timespec="seconds"), "git_commit": rev,
                   "git_dirty": dirty, "configs": configs, "winds": winds, "param": param,
                   "values": values, "seeds": seeds, "jobs": jobs,
                   "latency": args.latency, "latency_mflops": [la for la in lats if la],
                   "duration_override_s": args.duration, "overrides": [list(o) for o in overrides],
                   "wind_consistent_per_label": consistent,
                   "notes": "summary.csv: time_s, energy_j, mean_power_w, path_length_m average successful "
                            "runs only; all other metrics average all runs. solve_ms is wall time with "
                            f"{jobs} runs in parallel on this machine: compare controllers within this run only."},
                  fh, indent=2)

    if param and len(configs) == 1 and len(winds) == 1:
        plot(rows, summary, param, out / "pareto.png")
    if len(configs) > 1 or len(winds) > 1:
        plot_benchmark(rows, summary, out / "energy_vs_time.png")
    if tvc:
        plot_mcu(summary, out / "time_vs_mcu_compute.png")

    print(f"\n{'variant':<16s} {'wind':<8s} {'value':>8s}  success  time (s)        energy (J)       "
          f"power (W)  dev (m)  misses")
    for s in summary:
        v = f"{s['value']:g}" if s["value"] is not None else "-"
        print(f"{s['variant']:<16s} {s['wind']:<8s} {v:>8s}  {100 * s['success_rate']:5.0f}%   "
              f"{s['time_s_mean']:5.2f} ± {s['time_s_std']:4.2f}   {s['energy_j_mean']:6.1f} ± {s['energy_j_std']:4.1f}"
              f"   {s['mean_power_w_mean']:5.2f}     {s['plan_dev_mean_m_mean']:.3f}   {s['gate_misses_mean']:.2f}")
    if not consistent:
        print("WARNING: runs with the same wind label used different wind params (see results.csv)")
    print(f"\ndone in {time.perf_counter() - tic:.0f} s, saved to {out}/")


if __name__ == "__main__":
    main()
