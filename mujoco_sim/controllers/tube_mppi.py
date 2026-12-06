"""3D Tube-MPPI racing controller, ported from the 2D TubeMPPIController in
tube_mppi_2d_drone_racing_simulation.py (branch v1.0).

How it runs
-----------
At reset:
  - Ancillary LQR gain K from the discrete Riccati equation of the linearised
    drone (double integrator with drag damping c1 + 0.12), and from it the
    disturbance-invariant tube radius: the worst-case position error that an
    unmodelled 0.65 m/s^2 gust can build up against that feedback, summed over
    40 steps (clipped to 0.12-0.28 m).
Every plan_dt (0.05 s, as in 2D):
  1. Nominal state x_nom (where the drone "should" be, under the estimated
     wind only). If the real drone has drifted more than 1.35 tube radii from
     it, x_nom is pulled to the tube edge around the real state (re-anchoring).
  2. MPPI from x_nom, not from the real state, with obstacle and wall margins
     tightened by the tube radius, and less rollout wind noise (0.35 m/s
     instead of 1.05: the feedback, not the plan, handles gusts).
  3. u = u_nom + K (x - x_nom): the plan's first control plus LQR feedback
     that pulls the real drone back to the nominal one.
  4. CBF safety filter, then x_nom is advanced with u_nom.

Everything else is inherited from the 3D MPPI (MPPIController): rollouts,
cost terms, update rule, Crazyflie model with drag and attitude lag, wind
observer, gates, geodesic cost-to-go, SDFs, CBF, attitude loop.

3D changes vs 2D
----------------
- The 2D script flies its own course (different obstacles, checkpoints and
  drag). Here it flies the same course as the other controllers, so the
  results are comparable.
- Controls and states are 3D. The ancillary LQR is decoupled per axis (same
  gains on x, y, z). The tube radius uses the horizontal error (as in 2D, x-y):
  the obstacles are full-height columns.
- Walls include floor and ceiling, tightened like the side walls.
- Gate frames are not tightened (a 0.2 m tube on both sides would leave
  ~0.1 m of a 1 m opening): they keep the MPPI's proximity band
  (gate_safety_margin) around the drone radius.
- The nominal state also carries the attitude-lag acceleration, like the
  rollouts.
"""

from __future__ import annotations

import numpy as np

from .base import register
from .mppi import MPPIController


@register("tube_mppi")
class TubeMPPIController(MPPIController):
    defaults = {
        **MPPIController.defaults,
        # --- Tube-MPPI (2D values unless noted) ---
        "num_samples": 650,
        "horizon": 28,
        "lambda_temp": 1.35,
        "noise_sigma": [2.35, 2.35, 0.94],   # m/s^2; z scaled like the MPPI's (new)
        "w_target": 13.5,
        "w_terminal": 21.6,              # 2D: 1.6 * w_target
        "w_vel_align": 3.5,
        "w_ctrl": 0.04,
        "w_smooth": 0.12,
        "w_proximity": 560.0,
        "w_collision": 1.0e5,
        "safety_margin": 0.30,           # m, proximity band (plus half the tube radius)
        "wind_rollout_sigma": 0.35,      # m/s, residual gust inside the tube
        "cbf_clearance_extra": 0.04,     # m
        "seed": 123,

        # ancillary LQR (per axis) and tube
        "anc_q_pos": 26.0,
        "anc_q_vel": 6.5,
        "anc_r": 0.45,
        "anc_drag_extra": 0.12,          # 1/s added to the drag in the linear model
        "gust_accel_bound": 0.65,        # m/s^2, worst-case unmodelled gust
        "tube_steps": 40,
        "tube_pos_clip": [0.12, 0.28],   # m
        "reanchor_factor": 1.35,         # re-anchor x_nom beyond this many tube radii
    }

    def reset(self, obs):
        super().reset(obs)
        self._tube_setup()
        self.nom_pos = obs["pos"].copy()
        self.nom_vel = obs["vel"].copy()
        self.nom_acc = np.zeros(3)
        self.tube_err = 0.0
        self.reanchors = 0

    def _tube_setup(self):
        from scipy.linalg import solve_discrete_are
        p, dt = self.params, self.dt
        d_eff = self.c1 + p["anc_drag_extra"]
        A = np.array([[1.0, dt], [0.0, 1.0 - d_eff * dt]])
        B = np.array([[0.5 * dt * dt], [dt]])
        Q, R = np.diag([p["anc_q_pos"], p["anc_q_vel"]]), np.array([[p["anc_r"]]])
        P = solve_discrete_are(A, B, Q, R)
        K = -np.linalg.solve(B.T @ P @ B + R, B.T @ P @ A)[0]    # u = K [e_p, e_v]
        self.k_pos, self.k_vel = float(K[0]), float(K[1])

        A_cl = A + B @ K[None]
        w = np.array([0.5 * dt * dt, dt]) * p["gust_accel_bound"]
        bound, Ak = np.zeros(2), np.eye(2)
        for _ in range(int(p["tube_steps"])):
            bound += np.abs(Ak) @ w
            Ak = Ak @ A_cl
        lo, hi = p["tube_pos_clip"]
        self.tube_r = float(np.clip(np.hypot(bound[0], bound[0]), lo, hi))   # x-y, as in 2D
        self.reanchor_r = p["reanchor_factor"] * self.tube_r

    # Rollout cost: tube-tightened obstacles and walls (2D _evaluate_tightened_obstacle_cost)
    def _obstacle_cost(self, prev, pos, vel):
        p = self.params
        K = pos.shape[0]
        r, rt = p["drone_radius"], self.tube_r
        tight = r + rt
        pts = np.concatenate([0.5 * (prev + pos), pos])
        speed = np.linalg.norm(vel, axis=1)

        wall = np.minimum(pts - self.bounds_lo, self.bounds_hi - pts).min(axis=1) - tight
        clear = np.minimum(wall[:K], wall[K:])
        n_obs = len(self.obstacles)
        cost = np.zeros(K)
        collided = np.zeros(K, bool)
        for j, (shape, cull) in enumerate(zip(self.shapes, self.cull)):
            d2 = shape.sdf_near(pts, max(cull, tight + p["safety_margin"]))
            sd = np.minimum(d2[:K], d2[K:])
            if j < n_obs:
                clear = np.minimum(clear, sd - tight)
            else:                                        # gate frame: MPPI band, not tightened
                collided |= sd - r <= 0.02
                band = shape.safety_margin + 0.03 * speed
                buf = (sd > r) & (sd < band)
                pen = (band[buf] - sd[buf]) / np.maximum(band[buf] - r, 1e-3)
                cost[buf] += p["w_proximity"] * (1.0 + 0.16 * speed[buf]) * pen ** 2

        collided |= clear + rt <= 0.02                   # physical body (not the tube) hits
        eff = p["safety_margin"] + 0.5 * rt
        pen = np.maximum(0.0, eff - np.maximum(clear, 0.0)) / eff
        cost += np.where(clear < eff, p["w_proximity"] * (1.0 + 0.16 * speed) * pen ** 2, 0.0)
        return cost, collided

    def _reanchor(self, pos0, vel0, acc0):
        err = pos0 - self.nom_pos
        e = float(np.linalg.norm(err[:2]))
        if e > self.reanchor_r:                           # pull x_nom onto the tube boundary
            self.nom_pos = pos0 - err * (self.tube_r / e)
            self.nom_vel = 0.5 * (self.nom_vel + vel0)
            self.nom_acc = acc0.copy()
            self.reanchors += 1

    def plan(self, pos0, vel0, acc0=None):
        """One Tube-MPPI cycle: re-anchor, MPPI from the nominal state, ancillary feedback."""
        acc0 = np.zeros(3) if acc0 is None else acc0
        self._reanchor(pos0, vel0, acc0)

        u_nom = super().plan(self.nom_pos, self.nom_vel, self.nom_acc)
        u = u_nom + self.k_pos * (pos0 - self.nom_pos) + self.k_vel * (vel0 - self.nom_vel)
        self.tube_err = float(np.linalg.norm(pos0 - self.nom_pos))   # real vs nominal, same instant

        self.nom_pos, self.nom_vel, self.nom_acc = self._step(
            self.nom_pos, self.nom_vel, self.nom_acc, u_nom, self.wind_est)
        return self._clip_u(u)

    # --- compute latency (MPPIController._compute_latency) -------------------
    def _run_planner(self, t, pos0, vel0, acc0):
        """Replan from the nominal state at t (on the previous plan's nominal trajectory),
        then return the new nominal trajectory; the ancillary feedback u = u_nom + K (x - x_nom)
        runs at 20 Hz in MPPIController._follow."""
        n = self._elapsed_steps(t)
        prev = getattr(self, "_tube_plan", None) if self._job_t_prev is not None else None
        if prev is not None:
            k = min(n, len(prev["Xp"]) - 1)
            self.nom_pos, self.nom_vel, self.nom_acc = prev["Xp"][k].copy(), prev["Xv"][k].copy(), prev["Xa"][k].copy()
        self._shift_warm_start(n - 1)
        self._reanchor(pos0, vel0, acc0)
        u_nom = MPPIController.plan(self, self.nom_pos, self.nom_vel, self.nom_acc)
        U = np.vstack([u_nom[None], self.U[:-1]])
        T = len(U)
        Xp, Xv, Xa = np.zeros((T + 1, 3)), np.zeros((T + 1, 3)), np.zeros((T + 1, 3))
        Xp[0], Xv[0], Xa[0] = self.nom_pos, self.nom_vel, self.nom_acc
        for i in range(T):
            Xp[i + 1], Xv[i + 1], Xa[i + 1] = self._step(Xp[i], Xv[i], Xa[i], U[i], self.wind_est)
        self.tube_err = float(np.linalg.norm(pos0 - self.nom_pos))
        self._tube_plan = {"U": U, "Xp": Xp, "Xv": Xv, "Xa": Xa, "kp": -self.k_pos, "kv": -self.k_vel}
        return dict(self._tube_plan)
