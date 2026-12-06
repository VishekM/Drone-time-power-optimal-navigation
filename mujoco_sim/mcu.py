"""Compute and memory model of the planners on a microcontroller.

Target: STM32H743 (Cortex-M7, 480 MHz, single/double-precision FPU, ~1 MB SRAM,
2 MB flash). The planners are counted as if hand-ported to C in float32, doing
the same arithmetic as the Python code.

Assumptions (stated once, used everywhere)
------------------------------------------
- Sustained throughput: 100 MFLOPS float32 (pessimistic) and 300 MFLOPS
  (optimistic) for hand-written C with the FPU. The M7 peaks near 960 MFLOPS
  (one fused multiply-add per cycle); loads/stores, branches and the slow
  divide and square root (14 cycles each) bring sustained loops far below that.
- FLOP-equivalents: + - * compare min max abs select = 1; divide and square
  root = 4; exp = 10; one Gaussian sample = 10 (ziggurat + xorshift). A
  normalisation is 1 divide + n multiplies. Integer index arithmetic is free.
- Memory: float32 words (4 bytes). "Working" memory is what a direct C port
  needs at its peak during one replan (sample buffers, rollout states, costs);
  plotting buffers (all rollout paths) are left out. Static tables (the
  geodesic cost-to-go grid) would live in flash. Usable SRAM for planner
  buffers: 512 KB.

How the count works
-------------------
Each planner's FLOPs per replan = (fixed terms from the config: samples K,
horizon T, iterations I, shapes S, ...) + (data-dependent terms from counters
the controllers keep: points tested against each shape's bounding box, points
that needed the exact signed distance, DWA's visibility checks and Dijkstra
size). formulas() gives the formula per controller; flops() evaluates it.
The per-operation constants below were counted line by line from the code and
are cross-checked by mujoco_sim/opcount.py, which runs the real rollout code on
numpy object arrays that count every arithmetic operation.

Latency simulation: LatencyModel(mflops) turns the FLOPs of each replan into a
solve time; MPPIController.compute then makes the plan available only after it.
"""

from __future__ import annotations

import math

import numpy as np

MCU = {
    "name": "STM32H743 (Cortex-M7, 480 MHz, FPU)",
    "clock_mhz": 480,
    "mflops_pess": 100.0,
    "mflops_opt": 300.0,
    "sram_kb": 1024,
    "sram_usable_kb": 512,
    "flash_kb": 2048,
}

W_DIV, W_SQRT, W_EXP, W_RANDN = 4, 4, 10, 10


def fe(add=0, div=0, sqrt=0, exp=0, randn=0) -> float:
    """FLOP-equivalents of a block of code."""
    return add + W_DIV * div + W_SQRT * sqrt + W_EXP * exp + W_RANDN * randn


# --- building blocks, per sample and step (counted from mppi.py) -------------
OPS = {
    # _step: lag, drag on airspeed (incl. the quadratic term), speed cap, trapezoid
    "step": fe(58, div=1, sqrt=2),
    # predicted_power + energy accumulation: |a+g|, T^1.5 = T sqrt(T)
    "power": fe(14, sqrt=2),
    # _reached(with_miss): closest point on the step, gate-plane crossing, in/out of the opening
    "reached": fe(82, div=2, sqrt=1) + 4,              # + idx / reached bookkeeping
    # _geo: bilinear lookup of the geodesic field, gradient from the field by
    # differences (C port; the Python keeps a gradient table), normalisations
    "ctg_geodesic": fe(60, div=2, sqrt=3),
    "ctg_euclid": fe(12, div=1, sqrt=1),
    # stage cost: target + remaining path, velocity alignment, control, gate miss, energy, smoothness
    "stage": 32,
    # MPPI _obstacle_cost outside the per-shape loop: arena box, step midpoint, speed
    "obs_base_mppi": fe(28, sqrt=1),
    # per shape, after its distance: collision test, speed-dependent band test
    "obs_post_mppi": 8,
    # proximity penalty (quadratic + quartic), only for steps inside a shape's band. The band
    # lies inside the culling distance, so this is charged per exact-SDF point (2 points/step)
    "band_penalty_mppi": fe(12, div=1) / 2,
    # Tube-MPPI _obstacle_cost: tightened walls for 2 points, then per shape
    "obs_base_tube": fe(62, sqrt=1),
    "obs_post_tube_obstacle": 3,
    "obs_post_tube_gate": 8,
    "band_penalty_tube_gate": fe(10, div=1) / 2,
    # bounding-box distance of one point to one shape (sdf_near), incl. the near test
    "aabb": fe(18, sqrt=1),
    # _clip_u on one control: box clip + tilt cap
    "clip": fe(13, div=1, sqrt=1),
    # one Gaussian control (3) + wind (3) sample per sample-step, scaled, clipped, noise kept
    "sample_mppi": fe(9 + 6, randn=6) + fe(13, div=1, sqrt=1),
    "update_mppi": 6,                                    # weighted noise sum (3 FMA)
    "weight_mppi": fe(5, exp=1),                         # per sample
    "terminal": fe(60, div=2, sqrt=3) + 10,              # terminal cost-to-go + bookkeeping
    # DWA per arc and step: command() (drag, pursuit / PD, clip), walls, midpoint, per shape
    "dwa_command": fe(35, sqrt=1) + fe(13, div=1, sqrt=1),
    "dwa_walls": 13 + 6,
    "dwa_post_shape": 6,
    "dwa_arc_score": fe(95, sqrt=1, div=2),              # braking rule + 5 score terms per arc
    "dwa_candidate": 10,                                 # per arc set-up
    # min-snap: spline evaluation at one time (pos, vel, acc), LQR + integral, clock
    "spline_eval": 200,
    "minsnap_lqr": fe(45, div=1, sqrt=2) + fe(8, div=1, sqrt=1),
    # low level
    "cbf_qp": 10000,                                     # small OSQP solve, 3 vars (~25 ADMM iterations)
    "observer_tick": 90,                                 # wind observer, 3x3 solve
    "attitude_step": fe(150, div=3, sqrt=3),             # track_acceleration + mixer
    "accumulate_step": fe(130, sqrt=4),                  # observer sums (R K R^T, rotor speeds)
}


def sdf_cost(shape) -> float:
    """FLOP-equivalents of one exact signed distance (one point) for a shape."""
    from .controllers.mppi import _Box, _Boxes, _Capsule, _Cylinder, _Ellipsoid, _Prism, _Sphere
    if isinstance(shape, _Boxes):
        n = len(shape.cs)
        return fe(37 * n - 1, sqrt=n)
    if isinstance(shape, _Prism):
        V = len(shape.v)
        return fe(28 + 22 * V, sqrt=V + 1)
    if isinstance(shape, _Box):
        return fe(36, sqrt=1)
    if isinstance(shape, _Cylinder):
        return fe(32, sqrt=2)
    if isinstance(shape, _Capsule):
        return fe(27, sqrt=1)
    if isinstance(shape, _Sphere):
        return fe(9, sqrt=1)
    if isinstance(shape, _Ellipsoid):
        return fe(37, div=1, sqrt=2)
    raise TypeError(type(shape))


def kind(ctrl) -> str:
    from .controllers.cem import CEMController
    from .controllers.dwa import DWAController
    from .controllers.icem import ICEMController
    from .controllers.minsnap import MinSnapLQRController
    from .controllers.mppi import MPPIController
    from .controllers.tube_mppi import TubeMPPIController
    for cls, name in ((MinSnapLQRController, "minsnap"), (DWAController, "dwa"), (ICEMController, "icem"),
                      (CEMController, "cem"), (TubeMPPIController, "tube_mppi"), (MPPIController, "mppi")):
        if isinstance(ctrl, cls):
            return name
    return ""


# --- counters ----------------------------------------------------------------
def snapshot(ctrl) -> dict:
    shapes = getattr(ctrl, "shapes", [])
    return {
        "runs": int(getattr(ctrl, "n_planner_runs", 0)),
        "pts": np.array([s.n_pts for s in shapes], float),
        "exact": np.array([s.n_exact for s in shapes], float),
        "clear_pts": float(getattr(ctrl, "n_clear_pts", 0)),
        "dijkstra_nn": float(getattr(ctrl, "n_dijkstra_nn", 0)),
    }


def delta(a: dict, b: dict) -> dict:
    return {k: b[k] - a[k] for k in a}


# --- FLOPs per replan ----------------------------------------------------------
def _sort(K):
    return K * max(math.log2(max(K, 2)), 1.0)


def _elite(E, T):
    return E * 3 * T * 4 + 3 * T * (6 + 4 + 4) + 3 * T * W_SQRT


def _irfft(T):
    return 2.5 * T * math.log2(max(T, 2))


def _colored(T):
    """Coloured noise for one sample: 3 axes of (complex Gaussian spectrum, scaling, inverse FFT), normalised."""
    nf = T // 2 + 1
    return 3 * (2 * nf * W_RANDN + 4 * nf + _irfft(T)) + 3 * T * 5


def flops(ctrl, d: dict) -> dict:
    """FLOP-equivalents of the planner work in counter delta d (one or more planner runs).
    Returns the terms and their total."""
    k = kind(ctrl)
    runs = d["runs"]
    shapes = getattr(ctrl, "shapes", [])
    S = len(shapes)
    sdf = np.array([sdf_cost(s) for s in shapes], float)
    terms = {}
    if S:
        terms["bounding-box tests"] = float(d["pts"] @ np.full(S, OPS["aabb"]))
        terms["exact SDFs"] = float(d["exact"] @ sdf)
    p = getattr(ctrl, "params", {})
    if k in ("mppi", "cem", "icem") and S:
        terms["band penalties"] = float(d["exact"].sum() * OPS["band_penalty_mppi"])
    elif k == "tube_mppi" and S:
        terms["band penalties"] = float(d["exact"][len(ctrl.obstacles):].sum() * OPS["band_penalty_tube_gate"])
    if k in ("mppi", "tube_mppi", "cem", "icem"):
        K, T = ctrl.K, ctrl.T
        ctg = OPS["ctg_geodesic"] if p.get("cost_to_go") == "geodesic" else OPS["ctg_euclid"]
        if k == "tube_mppi":
            n_obs = len(ctrl.obstacles)
            obs = OPS["obs_base_tube"] + n_obs * OPS["obs_post_tube_obstacle"] + (S - n_obs) * OPS["obs_post_tube_gate"]
        else:
            obs = OPS["obs_base_mppi"] + S * OPS["obs_post_mppi"]
        roll = OPS["step"] + OPS["power"] + OPS["reached"] + ctg + OPS["stage"] + obs + 2
        nominal = T * (OPS["step"] + OPS["power"] + OPS["clip"])
        if k in ("mppi", "tube_mppi"):
            terms["rollout dynamics + cost"] = runs * K * T * roll
            terms["sampling"] = runs * K * T * OPS["sample_mppi"]
            terms["update"] = runs * (K * T * OPS["update_mppi"] + K * (OPS["weight_mppi"] + OPS["terminal"]))
            terms["nominal"] = runs * (nominal + (40 if k == "tube_mppi" else 0))
        elif k == "cem":
            I, E = int(p["num_iterations"]), ctrl.num_elites
            terms["rollout dynamics + cost"] = runs * I * K * T * roll
            terms["sampling"] = runs * I * K * T * (fe(12, randn=6) + OPS["clip"])
            terms["update"] = runs * I * (K * OPS["terminal"] + _sort(K) + _elite(E, T))
            terms["nominal"] = runs * nominal
        else:   # icem
            I, E, keep = int(p["num_iterations"]), ctrl.num_elites, ctrl.num_keep
            n_new = K - keep
            terms["rollout dynamics + cost"] = runs * I * K * T * roll
            terms["sampling"] = runs * (I * (n_new * (_colored(T) + T * (6 + OPS["clip"]))
                                             + K * T * fe(6, randn=3))
                                        + keep * _colored(ctrl.shift))
            terms["update"] = runs * I * (K * OPS["terminal"] + _sort(K) + _elite(E, T))
            terms["nominal"] = runs * nominal
    elif k == "dwa":
        K, T = ctrl.n_arcs, ctrl.T
        n_obs = len(ctrl.obstacles)
        arc_step = OPS["dwa_command"] + OPS["step"] + OPS["reached"] + OPS["dwa_walls"] + S * OPS["dwa_post_shape"]
        terms["rollout dynamics + cost"] = runs * K * T * arc_step
        terms["update"] = runs * K * (OPS["dwa_arc_score"] + OPS["dwa_candidate"]) + runs * T * (OPS["power"] + 6)
        sdf_obs = float(sdf[:n_obs].sum())
        terms["subgoal visibility"] = d["clear_pts"] * (9 + sdf_obs + n_obs + 1) + 3 * d["dijkstra_nn"]
    elif k == "minsnap":
        terms["spline + LQR"] = runs * (OPS["spline_eval"] + OPS["minsnap_lqr"])
    terms = {a: float(b) for a, b in terms.items()}
    terms["total"] = float(sum(terms.values()))
    return terms


def cbf_tick_flops(ctrl) -> float:
    """Sequential CBF filter, once per 20 Hz tick (all barriers active, 3 passes)."""
    obs = getattr(ctrl, "obstacles", [])
    n = len(obs)
    return 7 * sum(sdf_cost(s) for s in obs) + n * fe(14, div=1, sqrt=1) + 12 + fe(18, sqrt=1) \
        + 3 * (6 + n) * 22


def lowlevel_flops_per_s(ctrl, tick_hz=20.0, step_hz=500.0) -> float:
    """Everything outside the planner: CBF + observer per tick, attitude loop + observer sums per step."""
    tick = cbf_tick_flops(ctrl) + OPS["observer_tick"]
    if kind(ctrl) == "icem":
        tick += 3 * 6 + OPS["clip"]                         # LQR tracking, between iCEM replans
    step = OPS["attitude_step"] + OPS["accumulate_step"]
    return tick_hz * tick + step_hz * step


# --- formulas (text) ------------------------------------------------------------
def formulas(ctrl) -> str:
    k = kind(ctrl)
    if k in ("mppi", "tube_mppi"):
        return ("K*T*(step+power+reached+ctg+stage+obs_base+S*obs_post + sample + update) "
                "+ K*(weight+terminal) + T*(step+power+clip) + N_box*aabb + sum_s N_exact_s*sdf_s")
    if k == "cem":
        return ("I*[K*T*(step+power+reached+ctg+stage+obs_base+S*obs_post + sample) + K*terminal "
                "+ K log2 K + elite(E,T)] + T*(step+power+clip) + N_box*aabb + sum_s N_exact_s*sdf_s")
    if k == "icem":
        return ("I*[K*T*(step+power+reached+ctg+stage+obs_base+S*obs_post) + (K-keep)*(colored(T) + T*clip) "
                "+ K*T*3 randn + K*terminal + K log2 K + elite(E,T)] + keep*colored(shift) "
                "+ T*(step+power+clip) + N_box*aabb + sum_s N_exact_s*sdf_s ; "
                "colored(T) = 3*(2*(T/2+1)*randn + IRFFT(T) + ...), IRFFT(T) = 2.5 T log2 T")
    if k == "dwa":
        return ("A*T*(command+step+reached+walls+S*post) + A*(score+candidate) + T*power "
                "+ N_box*aabb + sum_s N_exact_s*sdf_s + N_vis*(9 + sum_obs sdf + n_obs + 1) + 3*N_dijkstra^2 ; "
                "A = arcs = (angles*magnitudes + 1 + pursuits) * z_modes")
    if k == "minsnap":
        return "spline_eval + LQR (per 20 Hz tick); the spline QP is solved once before the race"
    return ""


def sizes(ctrl) -> dict:
    k = kind(ctrl)
    p = ctrl.params
    d = {"S_shapes": len(getattr(ctrl, "shapes", [])), "n_obstacles": len(getattr(ctrl, "obstacles", []))}
    if k in ("mppi", "tube_mppi", "cem", "icem"):
        d.update(K=ctrl.K, T=ctrl.T, I=int(p.get("num_iterations", 1)))
        if k in ("cem", "icem"):
            d["E"] = ctrl.num_elites
    elif k == "dwa":
        d.update(K=ctrl.n_arcs, T=ctrl.T, I=1)
    elif k == "minsnap":
        d.update(K=1, T=1, I=1, segments=len(ctrl.seg_T))
    return d


# --- memory ---------------------------------------------------------------------
def memory(ctrl) -> dict:
    """float32 words: working (C port, peak per replan), as implemented (numpy arrays at peak,
    counted as float32), static tables (flash)."""
    k = kind(ctrl)
    p = ctrl.params
    work, impl, static = {}, {}, {}
    state = 16          # per sample: pos, vel, acc, prev (12), cost, energy, waypoint index, flags
    if k in ("mppi", "tube_mppi", "cem", "icem"):
        K, T = ctrl.K, ctrl.T
        work["control samples (K*T*3)"] = 3 * K * T
        work["rollout state + cost (16*K)"] = state * K
        work["nominal / mean / std"] = 9 * (T + 1)
        impl["arrays (noise, samples, winds, paths)"] = (15 if k != "mppi" and k != "tube_mppi" else 18) * K * T \
            + 3 * K + 30 * K
        if k == "mppi" or k == "tube_mppi":
            work["weights (K)"] = K
        if k in ("cem", "icem"):
            work["elites"] = ctrl.num_elites * (1 + (3 * T if k == "icem" else 0))
        if k == "icem":
            work["kept elites"] = ctrl.num_keep * 3 * T
            work["FFT scratch"] = 2 * 3 * (T + 2)
            impl["arrays (noise, samples, winds, paths)"] += 4 * 3 * K * (T // 2 + 1)
        if p.get("cost_to_go") == "geodesic":
            M, ny, nx = ctrl.geo_F.shape
            static["geodesic field (waypoints*grid)"] = M * ny * nx
            impl["geodesic field + gradient tables"] = 3 * M * ny * nx
    elif k == "dwa":
        K, T = ctrl.n_arcs, ctrl.T
        work["arc state + scores (26*A)"] = (state + 10) * K
        work["best arc controls"] = 3 * T
        n = len(ctrl.via)
        work["visibility graph (n^2)"] = n * n
        impl["arrays (arc paths, controls, scores)"] = 6 * K * (T + 1) + 30 * K + n * n
    elif k == "minsnap":
        M = len(ctrl.seg_T)
        work["spline coefficients + knots"] = M * (24 + 4)
        impl["spline coefficients + knots"] = M * (24 + 4)
    out = {"working_floats": int(sum(work.values())), "implemented_floats": int(sum(impl.values()) or
                                                                              sum(work.values())),
           "static_floats": int(sum(static.values())), "working_terms": work, "static_terms": static}
    out["working_kb"] = 4 * out["working_floats"] / 1024
    out["implemented_kb"] = 4 * out["implemented_floats"] / 1024
    out["static_kb"] = 4 * out["static_floats"] / 1024
    return out


def planner_interval(ctrl) -> float:
    """Seconds between replans (the planner's time budget)."""
    if kind(ctrl) == "icem":
        return ctrl.params["replan_interval"] * ctrl.dt
    return ctrl.dt


class LatencyModel:
    """Solve time of one replan on the MCU: FLOPs / sustained MFLOPS."""

    def __init__(self, mflops: float = MCU["mflops_pess"]):
        self.mflops = float(mflops)

    def __call__(self, ctrl, d: dict) -> float:
        return flops(ctrl, d)["total"] / (self.mflops * 1e6)

    def __repr__(self):
        return f"LatencyModel({self.mflops:g} MFLOPS)"
