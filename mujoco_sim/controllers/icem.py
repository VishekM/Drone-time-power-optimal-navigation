"""3D multi-rate iCEM + LQR racing controller, ported from the 2D
ICEMLQRController in 2d_drone_racing_with_5hz_icem_and_20hz_lqr_cbf.py (branch v1.0).

How it runs
-----------
Outer planner, 5 Hz (every replan_interval = 4 ticks of plan_dt = 0.05 s):
  improved Cross-Entropy Method (iCEM) from the current state:
  - samples are coloured noise (power spectrum 1/f^beta, beta = 1.65), so each
    control sequence is smooth in time instead of white;
  - the best elites are kept: across the 3 inner iterations, and from one
    replan to the next (shifted by 4 steps, with a fresh coloured-noise tail);
  - the plan is the single best sequence seen, not the elites' mean (a mean
    can average a path left of an obstacle with one right of it).
  The best sequence is rolled out under the estimated wind: the nominal
  trajectory X_nom, U_nom.
Inner tracker, 20 Hz (every tick):
  u = U_nom[k] + K (X_nom[k] - x), k = ticks since the last replan, with K from
  the discrete Riccati equation of a drag-damped double integrator, then the
  CBF safety filter.

Cost, rollout model, wind observer, gates, geodesic cost-to-go, SDFs, CBF and
attitude loop are inherited from the 3D MPPI (MPPIController._rollout_cost), as
for the CEM: the 2D iCEM uses the same cost as the 2D CEM/MPPI, with
w_smooth 0.20, w_proximity 390, a 0.03 m wider safety margin and wall buffer,
and 1.10 m/s rollout wind noise.

3D changes vs 2D
----------------
- Controls are 3D. The coloured noise has a z channel, init_std and min_std
  get a z entry scaled like the MPPI's vertical noise.
- The ancillary LQR is decoupled per axis (same gains on x, y, z).
- The nominal trajectory includes the attitude lag, like the rollouts, and the
  LQR tracks its position and velocity.
- Sampling is seeded (params seed); the 2D script used an unseeded RNG, so its
  race time varies from run to run (15.3-16.7 s).
"""

from __future__ import annotations

import numpy as np

from .base import register
from .mppi import MPPIController


@register("icem")
class ICEMController(MPPIController):
    defaults = {
        **MPPIController.defaults,
        # --- iCEM outer planner (2D values unless noted) ---
        "horizon": 28,
        "num_samples": 72,               # rollouts per iteration
        "num_iterations": 3,
        "elite_frac": 0.14,              # elites = max(6, round(num_samples * elite_frac)) = 10
        "elite_keep_frac": 0.35,         # elites kept = max(2, round(elites * this)) = 4
        "colored_noise_beta": 1.65,      # noise power spectrum ~ 1/f^beta
        "alpha_smooth": 0.72,            # Polyak blend of mean and std towards the elites
        "init_std": [2.8, 2.8, 1.1],     # m/s^2 (z new)
        "min_std": [0.32, 0.32, 0.13],   # m/s^2 (z new)
        "replan_interval": 4,            # ticks of plan_dt between iCEM replans (5 Hz)
        "w_smooth": 0.20,
        "w_proximity": 390.0,
        "safety_margin": 0.35,           # 2D: 0.32 + 0.03 buffer for the 5 Hz replanning
        "wall_buffer": 0.16,
        "wind_rollout_sigma": 1.10,
        "num_vis_samples": 25,

        # --- inner LQR tracker, 20 Hz (2D values) ---
        "lqr_q_pos": 28.0,
        "lqr_q_vel": 6.5,
        "lqr_r": 0.35,
        "lqr_drag_extra": 0.15,          # 1/s added to the drag in the linear model
    }

    def reset(self, obs):
        super().reset(obs)
        p = self.params
        self.init_std = np.asarray(p["init_std"], float).reshape(3)
        self.min_std = np.asarray(p["min_std"], float).reshape(3)
        self.num_elites = max(6, int(round(self.K * p["elite_frac"])))
        self.num_keep = max(2, int(round(self.num_elites * p["elite_keep_frac"])))
        self.shift = int(p["replan_interval"])
        self.elite_memory = None
        self.X_nom = np.zeros((self.T + 1, 2, 3))         # [pos, vel] per step
        self.tick = 0
        self.k = 0
        self.replans = 0
        self._lqr_gains()

    def _lqr_gains(self):
        """Per-axis DARE (2D _solve_discrete_lqr_gain): u_fb = kp (p_nom - p) + kv (v_nom - v)."""
        p, dt = self.params, self.dt
        cd = self.c1 + p["lqr_drag_extra"]
        A = np.array([[1.0, dt], [0.0, 1.0 - cd * dt]])
        B = np.array([[0.5 * dt * dt], [dt]])
        Q, R = np.diag([p["lqr_q_pos"], p["lqr_q_vel"]]), np.array([[p["lqr_r"]]])
        P = Q.copy()
        for _ in range(500):
            BtP = B.T @ P
            Kg = np.linalg.solve(R + BtP @ B, BtP @ A)
            Pn = Q + A.T @ P @ (A - B @ Kg)
            done = np.max(np.abs(Pn - P)) < 1e-10
            P = Pn
            if done:
                break
        self.kp, self.kv = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]

    def _colored_noise(self, n, horizon):
        """(n, horizon, 3) Gaussian noise with power spectrum 1/f^beta, unit std per axis."""
        if n <= 0:
            return np.zeros((0, horizon, 3))
        if horizon <= 1:
            return self.rng.normal(size=(n, horizon, 3))
        f = np.fft.rfftfreq(horizon, d=self.dt)
        scale = np.ones_like(f)
        nz = f > 0
        scale[nz] = (f[nz] / f[nz][0]) ** (-0.5 * self.params["colored_noise_beta"])
        spec = (self.rng.normal(size=(n, len(f), 3)) + 1j * self.rng.normal(size=(n, len(f), 3))) * scale[None, :, None]
        x = np.fft.irfft(spec, n=horizon, axis=1)
        return x / np.maximum(x.std(axis=(0, 1), keepdims=True), 1e-6)

    def _plan_icem(self, pos0, vel0, acc0):
        p, K, T, s = self.params, self.K, self.T, self.shift
        self.n_planner_runs += 1
        a = p["alpha_smooth"]
        mean = np.zeros((T, 3))
        mean[:-s] = self.U[s:]                              # warm start, shifted by one replan
        std = np.broadcast_to(self.init_std, (T, 3)).copy()
        kept = None
        if self.elite_memory is not None:
            tail = self._clip_u(self._colored_noise(len(self.elite_memory), s) * self.init_std)
            kept = np.concatenate([self.elite_memory[:, s:], tail], axis=1)

        best_U, best_cost = mean.copy(), np.inf
        n_it = int(p["num_iterations"])
        for it in range(n_it):
            keep = kept[:self.num_keep] if kept is not None else np.zeros((0, T, 3))
            n_new = K - len(keep)
            U = self._clip_u(mean[None] + self._colored_noise(n_new, T) * std[None])
            if it == n_it - 1 and n_new > 1:
                U[0] = self._clip_u(mean)                   # never regress past the mean
            U = np.concatenate([keep, U])
            winds = self.wind_est + self.rng.normal(0.0, p["wind_rollout_sigma"], size=(K, T, 3))
            total, collided, paths, energy = self._rollout_cost(pos0, vel0, acc0, U, winds)
            elite = np.argsort(total)[:self.num_elites]
            kept = U[elite].copy()
            if total[elite[0]] < best_cost:
                best_cost, best_U = float(total[elite[0]]), U[elite[0]].copy()
            mean = a * U[elite].mean(axis=0) + (1.0 - a) * mean
            std = a * (U[elite].std(axis=0) + self.min_std) + (1.0 - a) * std

        self.elite_memory = kept[:self.num_keep].copy()
        self.U = self._clip_u(best_U)
        self.sample_trajs = paths[elite[:int(p["num_vis_samples"])]]
        self.plan_energy = float(energy[elite[0]])
        self.all_collided = bool(np.all(collided[elite]))

        # Nominal trajectory of the best sequence under the estimated wind.
        X = np.zeros((T + 1, 2, 3)); X[0] = pos0, vel0
        pp, vv, aa = pos0.copy(), vel0.copy(), acc0.copy()
        pw = np.zeros(T)
        for t in range(T):
            pp, vv, aa = self._step(pp, vv, aa, self.U[t], self.wind_est)
            X[t + 1] = pp, vv
            pw[t] = self.predicted_power(aa)
        self.X_nom, self.nom_power = X, pw
        self.replans += 1

    def plan(self, pos0, vel0, acc0=None):
        """20 Hz tick: iCEM every replan_interval ticks, LQR tracking of the nominal every tick."""
        acc0 = np.zeros(3) if acc0 is None else acc0
        if self.tick % self.shift == 0:
            self._plan_icem(pos0, vel0, acc0)
            self.k = 0
        else:
            self.k = min(self.k + 1, self.T - 1)
        self.tick += 1
        k = self.k
        u = self.U[k] + self.kp * (self.X_nom[k, 0] - pos0) + self.kv * (self.X_nom[k, 1] - vel0)
        self.plan_traj = self.X_nom[k:, 0]                  # rest of the nominal (plotting)
        self.plan_power = self.nom_power[k:]
        return self._clip_u(u)

    # --- compute latency (MPPIController._compute_latency) -------------------
    def _planner_interval(self):
        return int(self.params["replan_interval"]) * self.dt

    def _run_planner(self, t, pos, vel, acc):
        """iCEM replan; the 20 Hz LQR tracking of its nominal is MPPIController._follow."""
        n = int(self.params["replan_interval"]) if self._job_t_prev is None else self._elapsed_steps(t)
        self.shift = int(np.clip(n, 1, self.T - 1))          # warm start shifted by the real elapsed time
        self._plan_icem(pos, vel, acc)
        self.shift = int(self.params["replan_interval"])
        self.plan_traj, self.plan_power = self.X_nom[:, 0], self.nom_power
        return {"U": self.U.copy(), "Xp": self.X_nom[:, 0].copy(), "Xv": self.X_nom[:, 1].copy(),
                "kp": self.kp, "kv": self.kv}
