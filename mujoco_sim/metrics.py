"""Per-episode benchmark metrics, recorded alongside run_episode.

    rec = MetricsRecorder(env, controller)
    run_episode(env, controller, logger, metrics=rec)
    m = rec.summary(logger.summary(env))

Recorded every control step:
  - motor saturation: any motor at f_min or f_max (fraction of control steps)
  - command jitter: mean over steps of the mean |delta thrust| across the 4 motors (N)
  - wind speed at the drone (the wind the drag model actually used)
  - clearance: physical surface-to-surface distance from the drone's collision
    geom to the nearest world obstacle and gate frame (mj_geomDistance; negative
    = penetration)
Recorded around controller.compute():
  - solve time: wall time of compute() calls that replanned (controller.plan_times
    grew); every call for controllers without plan_times. Controller setup
    (reset, e.g. the minsnap spline) is reported separately.
  - plan deviation: how far the drone is from where the controller's own plan
    said it would be.
      * controllers with a tracking reference (ref_pos, e.g. minsnap's spline):
        |p - ref_pos| at every replan;
      * planners exposing plan_traj (MPPI, CEM, iCEM, Tube-MPPI, DWA): at each
        replan, |p - prediction of the previous replan's plan for this time|,
        i.e. the plan step that matches the time since that replan. For iCEM and
        Tube-MPPI the plan starts at the nominal state, so this is the tracking
        error to the nominal trajectory; for MPPI, CEM and DWA it is the
        one-replan-ahead prediction error (the plan starts at the measured state).
      * controllers without a plan (geometric): NaN.
  - MCU estimate: FLOPs of every replan (mujoco_sim/mcu.py, from the work
    counters) and the STM32H743 time at the pessimistic 100 MFLOPS.
With simulated compute latency (controller.latency_model set):
  - latency_ms: the solve time each replan was given; replans: how many ran
  - plan_age_ms: at every 20 Hz tick, the age of the plan being flown (time
    since the state it was planned from), i.e. how far the planner lags.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from . import mcu


def outcome(termination: str) -> str:
    """finished / collision / timeout / out_of_bounds (or unstable / battery_empty)."""
    if termination == "goal":
        return "finished"
    if termination.startswith("collision:"):
        return "collision"
    return termination or "running"


class MetricsRecorder:
    def __init__(self, env, controller, clearance_cutoff: float = 3.0):
        self.env, self.ctrl = env, controller
        self.cutoff = float(clearance_cutoff)
        lab = env._geom_label
        self.obstacle_geoms = [g for g, n in lab.items() if n.startswith("obstacle")]
        self.gate_geoms = [g for g, n in lab.items() if n.startswith("gate")]
        self._fromto = np.zeros(6)

    # ------------------------------------------------------------- hooks
    def on_reset(self, setup_s: float) -> None:
        self.setup_ms = 1e3 * setup_s
        self.solve_ms, self.dev = [], []
        self.sat, self.sat_hi, self.jitter, self.wind = [], [], [], []
        self.clear_obs, self.clear_gate = np.inf, np.inf
        self._prev_u = None
        self._prev_plan = None                     # (t, plan positions, dt)
        self.mcu_flops = []
        self._counts = hasattr(self.ctrl, "n_planner_runs") and mcu.kind(self.ctrl) != ""

    def _n_plans(self) -> int:
        pt = getattr(self.ctrl, "plan_times", None)
        return len(pt) if pt is not None else -1

    def before_compute(self) -> None:
        self._n_before = self._n_plans()
        self._c0 = mcu.snapshot(self.ctrl) if self._counts else None
        self._tic = time.perf_counter()

    def after_compute(self, obs: dict) -> None:
        dt = time.perf_counter() - self._tic
        if self._c0 is not None:
            d = mcu.delta(self._c0, mcu.snapshot(self.ctrl))
            if d["runs"] > 0:
                self.mcu_flops.append(mcu.flops(self.ctrl, d)["total"] / d["runs"])
        n = self._n_plans()
        replanned = n < 0 or n > self._n_before
        if not replanned:
            return
        self.solve_ms.append(1e3 * dt)
        if n < 0:
            return
        t, p = obs["t"], obs["pos"]
        ref = getattr(self.ctrl, "ref_pos", None)
        if ref is not None:
            self.dev.append(float(np.linalg.norm(p - ref)))
            return
        if self._prev_plan is not None:
            t0, traj, pdt = self._prev_plan
            j = int(round((t - t0) / pdt))
            if 0 <= j < len(traj):
                self.dev.append(float(np.linalg.norm(p - traj[j])))
        plan = getattr(self.ctrl, "plan_traj", None)
        pdt = getattr(self.ctrl, "dt", None)
        if plan is not None and pdt:
            self._prev_plan = (t, np.array(plan, float).copy(), float(pdt))

    def after_step(self, obs: dict) -> None:
        env, P = self.env, self.env.P
        u = env.u
        tol = 1e-6 * P.f_max
        self.sat.append(bool(np.any(u >= P.f_max - tol) or np.any(u <= P.f_min + tol)))
        self.sat_hi.append(bool(np.any(u >= P.f_max - tol)))
        if self._prev_u is not None:
            self.jitter.append(float(np.mean(np.abs(u - self._prev_u))))
        self._prev_u = u.copy()
        self.wind.append(float(np.linalg.norm(obs["wind"])))
        m, d, dg = env.model, env.data, env.drone_geom
        for g in self.obstacle_geoms:
            self.clear_obs = min(self.clear_obs, mujoco.mj_geomDistance(m, d, dg, g, self.cutoff, self._fromto))
        for g in self.gate_geoms:
            self.clear_gate = min(self.clear_gate, mujoco.mj_geomDistance(m, d, dg, g, self.cutoff, self._fromto))

    # ------------------------------------------------------------ summary
    def summary(self, ep: dict) -> dict:
        """Flat dict of metrics. ep = EpisodeLogger.summary(env)."""
        env = self.env
        ng = len(env.gate_centres)
        misses = [0] * ng
        for e in ep["events"]:
            ev = e["event"]
            if ev.startswith("gate") and ev.endswith("_missed"):
                misses[int(ev[4:].split("_")[0])] += 1
        f = lambda xs, fn, default=float("nan"): float(fn(xs)) if len(xs) else default   # noqa: E731
        term = ep["termination"] or ""
        coll = term.split(":", 1)[1] if term.startswith("collision:") else ""
        p = env.position
        out = {
            "termination": term,
            "outcome": outcome(term),
            "time_limit_s": float(env.cfg.sim.duration),
            "success": bool(ep["success"]),
            "time_s": ep["time_s"],
            "energy_j": ep["energy_j"],
            "mean_power_w": ep["mean_power_w"],
            "gates_passed": ep["gates_passed"],
            "num_gates": ep["num_gates"],
            "completion": ep["gates_passed"] / max(ep["num_gates"], 1),
            "collisions": len(ep["collisions"]),
            "collision_object": coll,
            "collision_t": ep["time_s"] if coll else float("nan"),
            "collision_x": float(p[0]) if coll else float("nan"),
            "collision_y": float(p[1]) if coll else float("nan"),
            "collision_z": float(p[2]) if coll else float("nan"),
            "gate_misses": int(sum(misses)),
            "gates_missed_first_pass": int(sum(m > 0 for m in misses)),
            **{f"misses_gate{k}": misses[k] for k in range(ng)},
            "plan_dev_mean_m": f(self.dev, np.mean),
            "plan_dev_max_m": f(self.dev, np.max),
            "min_clearance_obstacle_m": float(self.clear_obs),
            "min_clearance_gate_m": float(self.clear_gate),
            "thrust_sat_frac": f(self.sat, np.mean),
            "thrust_sat_max_frac": f(self.sat_hi, np.mean),
            "solve_ms_mean": f(self.solve_ms, np.mean),
            "solve_ms_p99": f(self.solve_ms, lambda x: np.percentile(x, 99)),
            "setup_ms": self.setup_ms,
            "cmd_jitter_mN": 1e3 * f(self.jitter, np.mean),
            "wind_mean_mps": f(self.wind, np.mean),
            "wind_peak_mps": f(self.wind, np.max),
            "path_length_m": ep["path_length_m"],
            "max_speed_mps": ep["max_speed_mps"],
        }
        pess = mcu.MCU["mflops_pess"] * 1e6
        fl = np.asarray(self.mcu_flops, float)
        out.update({
            "mcu_mflop_per_replan": f(fl, np.mean) / 1e6,
            "mcu_ms_pess_mean": 1e3 * f(fl, np.mean) / pess,
            "mcu_ms_pess_p99": 1e3 * f(fl, lambda x: np.percentile(x, 99)) / pess,
            "mcu_ms_pess_max": 1e3 * f(fl, np.max) / pess,
            "replan_budget_ms": 1e3 * mcu.planner_interval(self.ctrl) if self._counts else float("nan"),
        })
        if hasattr(self.ctrl, "cbf_summary"):
            out.update(self.ctrl.cbf_summary())
        lat = getattr(self.ctrl, "latency_log", None)
        if getattr(self.ctrl, "latency_model", None) is not None and lat is not None:
            age = getattr(self.ctrl, "plan_age_log", [])
            out.update({
                "replans": len(lat),
                "replan_hz": len(lat) / max(ep["time_s"], 1e-9),
                "latency_ms_mean": 1e3 * f(lat, np.mean),
                "latency_ms_max": 1e3 * f(lat, np.max),
                "plan_age_ms_mean": 1e3 * f(age, np.mean),
                "plan_age_ms_max": 1e3 * f(age, np.max),
            })
        return out
