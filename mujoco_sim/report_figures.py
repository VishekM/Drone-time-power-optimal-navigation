"""Figures for the report's Results section, sized for a single column (3.5 in wide).

    python -m mujoco_sim.report_figures [--out report_figures] [--only 1 2 ...]

Each figure is written as <name>.png (300 dpi) and <name>.pdf (vector; fig 6 embeds its render).
No titles (captions live in the report). One colour per controller in every figure (CTRL below,
the same RGB as the drones in configs/multi_race*.yaml, i.e. matplotlib tab10).

Sources (all read-only):
  fig1  results/multi_race_20261206/free/trajectories.npz + finish_order.csv
  fig2  results/benchmark_20261206/results.csv + summary.csv
  fig3  results/power_sweep_nominal_20261206/results.csv + summary.csv
  fig4  results/benchmark_mcu_20261206/summary.csv
  fig5  results/benchmark_mcu_sensitivity_20261206/sensitivity_summary.csv
  fig6  re-simulated: configs/multi_race.yaml (deterministic, seed 0) rendered at t = 7.75 s
        (mujoco_sim.multi_run --snapshot)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# controller -> (label, RGB). Same as the drone colours in configs/multi_race*.yaml.
CTRL = {
    "tube_mppi": ("Tube-MPPI", (0.17, 0.63, 0.17)),
    "cem":       ("CEM",       (1.00, 0.50, 0.05)),
    "icem":      ("iCEM+LQR",  (0.84, 0.15, 0.16)),
    "mppi":      ("MPPI",      (0.12, 0.47, 0.71)),
    "minsnap":   ("MinSnap",   (0.55, 0.34, 0.29)),
    "dwa":       ("DWA",       (0.58, 0.40, 0.74)),
    "geometric": ("Geometric", (0.50, 0.50, 0.50)),
}
ORDER = list(CTRL)
LABEL_TO_CTRL = {v[0]: k for k, v in CTRL.items()}
WIDTH = 3.5                     # in, single column
FIG6_T = 7.75                   # s, race time of the fig 6 still


def _style():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.title_fontsize": 8, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
        "grid.linewidth": 0.4, "grid.alpha": 0.5, "grid.linestyle": "--",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "legend.handlelength": 1.6, "legend.borderpad": 0.35, "legend.labelspacing": 0.3,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.0, "legend.framealpha": 0.92,
    })
    return plt


def _read(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  {name}.png/.pdf")


# --------------------------------------------------------------- fig 1
def fig1(out, plt):
    from . import DroneEnv
    from .config import load_config
    from .multi_run import draw_course
    src = Path("results/multi_race_20261206/free")
    tr = np.load(src / "trajectories.npz")
    fin = {r["label"]: r for r in _read(src / "finish_order.csv")}
    cfg = load_config("configs/default.yaml")
    cfg.sim.viewer = False
    env = DroneEnv(cfg)
    fig, ax = plt.subplots(figsize=(WIDTH, 4.05))
    draw_course(ax, cfg, env, gate_color="0.15", gate_labels=False)
    for line in ax.lines:                    # gates a little thinner at this size
        line.set_linewidth(3.5)
    ax.lines[-1].set_markersize(5)           # start marker
    gate_text = {0: (4.05, 6.4), 1: (6.0, 10.35), 2: (10.95, 5.75), 3: (5.0, 1.85)}   # clear of the traces
    for k, xy in gate_text.items():
        ax.text(*xy, f"G{k}", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    labels = [r["label"] for r in sorted(fin.values(), key=lambda r: int(r["rank"]))]
    for lab in labels:
        c = CTRL[LABEL_TO_CTRL[lab]][1]
        x = tr[lab]
        ax.plot(x[:, 0], x[:, 1], color=c, lw=1.0, alpha=0.95, zorder=4,
                label=f"{lab} {float(fin[lab]['time_s']):.1f} s")
    ax.annotate("start", cfg.world.start_pos[:2], textcoords="offset points", xytext=(5, -9), fontsize=8)
    ax.annotate("goal", cfg.world.goal_pos[:2], textcoords="offset points", xytext=(-12, -18), fontsize=8)
    lo, hi = cfg.world.bounds_min, cfg.world.bounds_max
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xticks(range(0, 13, 2)); ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    h, lbl = ax.get_legend_handles_labels()
    keep = [i for i, l in enumerate(lbl) if l != "start"]
    fig.legend([h[i] for i in keep], [lbl[i] for i in keep], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
    ax.grid(True)
    fig.tight_layout(pad=0.3, rect=(0, 0.135, 1, 1))
    _save(fig, out, "fig1_trajectories_free")


# --------------------------------------------------------------- fig 2
def fig2(out, plt):
    from matplotlib.lines import Line2D
    src = Path("results/benchmark_20261206")
    rows, summ = _read(src / "results.csv"), _read(src / "summary.csv")
    winds = ["none", "nominal", "strong"]
    marks = {"none": "o", "nominal": "s", "strong": "^"}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ctrls = [c for c in ORDER if any(r["controller"] == c for r in rows)]
    for r in rows:
        if r["success"] == "True":
            ax.scatter(_f(r["time_s"]), _f(r["energy_j"]), color=CTRL[r["controller"]][1],
                       marker=marks[r["wind"]], s=9, alpha=0.45, lw=0, zorder=2)
    for s in summ:
        if _f(s["success_rate"]) > 0:
            ax.plot(_f(s["time_s_mean"]), _f(s["energy_j_mean"]), marker=marks[s["wind"]], ms=5,
                    color=CTRL[s["controller"]][1], mec="k", mew=0.5, ls="", zorder=4)
    plotted = [c for c in ctrls if any(s["controller"] == c and _f(s["success_rate"]) > 0 for s in summ)]
    h1 = [Line2D([], [], color=CTRL[c][1], marker="o", ls="", ms=5, label=CTRL[c][0]) for c in plotted]
    h2 = [Line2D([], [], color="0.25", marker=marks[w], ls="", ms=5, mfc="none", label=w) for w in winds]
    l1 = ax.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, title="controller")
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.0, 0.62), title="wind")
    ax.set_xlabel("race time (s)")
    ax.set_ylabel("total energy (J)")
    ax.grid(True)
    fig.tight_layout(pad=0.3)
    _save(fig, out, "fig2_energy_vs_time")
    return [c for c in ctrls if c not in plotted]


# --------------------------------------------------------------- fig 3
def fig3(out, plt):
    """Two panels sharing x (sweep values, evenly spaced): race time (top), energy (bottom)."""
    src = Path("results/power_sweep_nominal_20261206")
    rows, summ = _read(src / "results.csv"), _read(src / "summary.csv")
    summ.sort(key=lambda s: _f(s["value"]))
    v = [_f(s["value"]) for s in summ]
    pos = {x: i for i, x in enumerate(v)}
    X = np.arange(len(v))
    tm, ts = np.array([_f(s["time_s_mean"]) for s in summ]), np.array([_f(s["time_s_std"]) for s in summ])
    em, es = np.array([_f(s["energy_j_mean"]) for s in summ]), np.array([_f(s["energy_j_std"]) for s in summ])
    succ = np.array([_f(s["success_rate"]) for s in summ])
    col = CTRL["mppi"][1]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(WIDTH, 3.3), sharex=True)
    for r in rows:                               # every run, finished ones as dots
        if r["success"] == "True":
            jit = (int(r["seed"]) - 3.5) * 0.035
            ax.plot(pos[_f(r["value"])] + jit, _f(r["time_s"]), ".", color=col, ms=3, alpha=0.4, zorder=2)
            ax2.plot(pos[_f(r["value"])] + jit, _f(r["energy_j"]), ".", color=col, ms=3, alpha=0.4, zorder=2)
    ax.errorbar(X, tm, yerr=ts, color=col, marker="o", ms=4, capsize=2, lw=1.2, zorder=4, label="mean ± std")
    ax2.errorbar(X, em, yerr=es, color=col, marker="s", ms=4, capsize=2, lw=1.2, zorder=4)
    fails = [r for r in rows if r["success"] != "True"]
    lim = _f(fails[0].get("time_limit_s", 25)) if fails else 25.0
    for x in sorted({_f(r["value"]) for r in fails}):
        n = sum(_f(r["value"]) == x for r in fails)
        ax.plot(pos[x], lim, "x", color="k", ms=6, mew=1.4, zorder=5)
        ax.annotate(f"{n} timeout{'s' if n > 1 else ''}\n({lim:g} s limit)", (pos[x], lim),
                    textcoords="offset points", xytext=(-7, -2), ha="right", va="top", fontsize=8)
    for i, s in enumerate(succ):
        if s < 1:
            ax2.annotate(f"{100 * s:.0f}% finished", (X[i], em[i] + es[i]), textcoords="offset points",
                         xytext=(-6, -1), ha="right", va="top", fontsize=8)
    ax.set_ylabel("race time (s)")
    ax2.set_ylabel("total energy (J)")
    ax2.set_xticks(X)
    ax2.set_xticklabels([f"{x:g}" for x in v])
    ax2.set_xlabel(r"energy weight $w_{energy}$ (cost per J)")
    ax.set_ylim(10, lim + 1.2)
    for a in (ax, ax2):
        a.grid(True)
    fig.tight_layout(pad=0.3, h_pad=0.4)
    _save(fig, out, "fig3_energy_weight_sweep")
    return {int(_f(s["value"])): (_f(s["time_s_mean"]), _f(s["time_s_std"]), _f(s["energy_j_mean"]),
                                  _f(s["energy_j_std"]), _f(s["success_rate"])) for s in summ}


# --------------------------------------------------------------- fig 4
def _kind(s):
    if Path(s["config"]).stem.endswith("_mcu"):
        return "mcu_lat" if _f(s["latency_mflops"]) else "mcu_free"
    return "lat" if _f(s["latency_mflops"]) else "free"


def fig4(out, plt):
    from matplotlib.lines import Line2D
    summ = _read("results/benchmark_mcu_20261206/summary.csv")
    marks = {"free": ("o", "original, free compute"), "lat": ("s", "original, MCU latency"),
             "mcu_free": ("v", "_mcu, free compute"), "mcu_lat": ("^", "_mcu, MCU latency")}
    XMIN = 1.0                                    # ms; MinSnap (~0.003 ms) is drawn at the axis edge
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0))
    ok = [_f(s["time_s_mean"]) for s in summ if _f(s["success_rate"]) > 0]
    y_fail = max(ok) + 2.2
    for c in ORDER:
        pts = {}
        for s in summ:
            if s["controller"] != c:
                continue
            k = _kind(s)
            x = _f(s["mcu_ms_pess_mean_mean"])
            edge = x < XMIN
            x = XMIN * 1.12 if edge else x
            col = CTRL[c][1]
            if _f(s["success_rate"]) > 0:
                y = _f(s["time_s_mean"])
                ax.errorbar(x, y, yerr=_f(s["time_s_std"]), color=col, marker=marks[k][0], ms=4.5, mec="k",
                            mew=0.4, capsize=1.5, elinewidth=0.7, ls="", zorder=4)
                if _f(s["success_rate"]) < 1:          # free-compute labels below, latency labels above
                    up = k != "free"
                    ax.annotate(f"{100 * _f(s['success_rate']):.0f}%", (x, y), textcoords="offset points",
                                xytext=(5, 2 if up else -2), fontsize=8, color=col, va="bottom" if up else "top")
            else:
                y = y_fail
                ax.plot(x, y, "x", color=col, ms=6, mew=1.4, zorder=4)
                ax.annotate("0%", (x, y), textcoords="offset points", xytext=(4, 2), fontsize=8, color=col)
            pts[k] = (x, y)
            if edge and k == "free":
                ax.annotate("MinSnap: ~0.003 ms\n(plans once, offline)", (x, y), textcoords="offset points",
                            xytext=(6, 4), fontsize=8, color=col)
        for a, b in (("free", "lat"), ("lat", "mcu_lat")):
            if a in pts and b in pts and pts[a] != pts[b]:
                ax.annotate("", pts[b], pts[a], arrowprops=dict(arrowstyle="->", color=CTRL[c][1], lw=0.7,
                                                              alpha=0.7, shrinkA=3, shrinkB=3))
    ax.axvline(50, color="0.2", ls="--", lw=0.9)
    ax.axvline(200, color="0.45", ls=":", lw=0.9)
    ax.axhline(y_fail, color="0.75", lw=0.6)
    ax.text(XMIN * 1.05, y_fail + 0.25, "no run finished", fontsize=8, color="0.4", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(XMIN, 600)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_ylim(9.5, y_fail + 1.6)
    ax.set_xlabel("MCU time per replan (ms, 100 MFLOPS)")
    ax.set_ylabel("race time (s)")
    present = [c for c in ORDER if any(s["controller"] == c for s in summ)]
    h1 = [Line2D([], [], color=CTRL[c][1], marker="o", ls="", ms=4.5, label=CTRL[c][0]) for c in present]
    h2 = [Line2D([], [], color="0.25", marker=m, ls="", ms=4.5, mfc="none", label=l) for m, l in marks.values()]
    h2 += [Line2D([], [], color="0.2", ls="--", lw=0.9, label="50 ms budget (20 Hz)"),
           Line2D([], [], color="0.45", ls=":", lw=0.9, label="200 ms budget (iCEM, 5 Hz)")]
    h1 += [Line2D([], [], ls="", label="")] * (len(h2) - len(h1))
    fig.legend(handles=h1 + h2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    ax.grid(True, which="major")
    fig.tight_layout(pad=0.3, rect=(0, 0.27, 1, 1))
    _save(fig, out, "fig4_time_vs_mcu_compute")


# --------------------------------------------------------------- fig 5
def fig5(out, plt):
    from matplotlib.lines import Line2D
    summ = _read("results/benchmark_mcu_sensitivity_20261206/sensitivity_summary.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    ok = [_f(s["time_s_mean"]) for s in summ if _f(s["success_rate"]) > 0]
    top = max(ok) + 2.0
    variants = list(dict.fromkeys(s["variant"] for s in summ))
    # where the success-rate labels go (points per variant/throughput), to keep them apart
    # (dx, dy points, ha, va) per (variant, MFLOPS); default right of the point
    offs = {("icem", 100): (6, 4, "left", "bottom"), ("icem", 200): (6, -4, "left", "top"),
            ("tube_mppi", 200): (-7, 2, "right", "bottom"), ("mppi_mcu", 200): (6, 1, "left", "bottom"),
            ("mppi", 200): (6, 2, "left", "bottom"), ("mppi", 100): (6, -1, "left", "center")}
    for v in variants:
        ss = sorted([s for s in summ if s["variant"] == v], key=lambda s: _f(s["mflops"]))
        c = ss[0]["controller"]
        col = CTRL[c][1]
        mcu = v.endswith("_mcu")
        xs = [_f(s["mflops"]) for s in ss]
        ys = [_f(s["time_s_mean"]) if _f(s["success_rate"]) > 0 else top for s in ss]
        ax.plot(xs, ys, ls="--" if mcu else "-", color=col, lw=1.1, marker="s" if mcu else "o",
                ms=3.2, mfc="white" if mcu else col, zorder=3)
        for s, y in zip(ss, ys):
            sr = _f(s["success_rate"])
            if sr < 1:
                ax.plot(_f(s["mflops"]), y, "x", color=col, ms=7, mew=1.5, zorder=5)
                dx, dy, ha, va = offs.get((v, int(_f(s["mflops"]))), (6, 1, "left", "bottom"))
                ax.annotate(f"{100 * sr:.0f}%", (_f(s["mflops"]), y), textcoords="offset points",
                            xytext=(dx, dy), ha=ha, va=va, fontsize=8, color=col, zorder=6,
                            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax.axhline(top, color="0.75", lw=0.6)
    ax.text(300, top + 0.3, "no run finished", fontsize=8, color="0.4", ha="right", va="bottom")
    ax.set_xticks([100, 200, 300])
    ax.set_xlim(85, 330)
    ax.set_ylim(11, top + 1.8)
    ax.set_xlabel("assumed sustained MCU throughput (MFLOPS)")
    ax.set_ylabel("race time (s)")
    ax.grid(True)
    present = [c for c in ORDER if any(s["controller"] == c for s in summ)]
    h = [Line2D([], [], color=CTRL[c][1], lw=2.2, label=CTRL[c][0]) for c in present]
    h += [Line2D([], [], color="0.25", ls="-", marker="o", ms=3.2, label="original config"),
          Line2D([], [], color="0.25", ls="--", marker="s", ms=3.2, mfc="white", label="_mcu config"),
          Line2D([], [], color="0.25", ls="", marker="x", ms=6, mew=1.5, label="some runs failed (% finished)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0.215, 1, 1))
    _save(fig, out, "fig5_time_vs_throughput")


# --------------------------------------------------------------- fig 6
def fig6(out, plt):
    from .multi_run import main as multi_main
    multi_main(["--config", "configs/multi_race.yaml", "--snapshot", f"{FIG6_T}",
                str(out / "fig6_multidrone_race.png")])


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report_figures")
    ap.add_argument("--only", nargs="+", type=int, choices=sorted(FIGS))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt = _style()
    for k in a.only or sorted(FIGS):
        print(f"fig {k}:")
        r = FIGS[k](out, plt)
        if k == 2 and r:
            print(f"  not in fig 2 (no finished run): {', '.join(CTRL[c][0] for c in r)}")
        if k == 3:
            for w in (0, 300):
                t, ts, e, es, s = r[w]
                print(f"  w_energy {w}: time {t:.2f} ± {ts:.2f} s, energy {e:.1f} ± {es:.1f} J, "
                      f"{100 * s:.0f}% finished")


if __name__ == "__main__":
    main()
