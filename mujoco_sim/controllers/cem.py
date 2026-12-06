"""3D Cross-Entropy Method (CEM) racing controller, ported from the 2D
CEMController in 2d_drone_racing_cem_simulation.py (branch v1.0).

How it runs
-----------
Every plan_dt (0.05 s, as in 2D):
  1. Start from the previous plan (shifted by one step) as the mean control
     sequence, and reset the standard deviation to init_std.
  2. Repeat num_iterations times: sample num_samples control sequences from
     N(mean, std^2), roll them out, score them, take the elite_frac lowest-cost
     ones, and move the mean and std towards the elites' mean and std
     (Polyak blend alpha_smooth, std floor min_std).
  3. Fly the first control of the final mean, through the CBF safety filter.

The 2D CEM script uses the 2D MPPI's drone, cost function (target and terminal
distance, velocity alignment, control and smoothness, obstacle proximity and
collision) and CBF filter, and only replaces the MPPI update. This port does the
same: everything except the update step is inherited from the 3D MPPI
(MPPIController), so both fly the same Crazyflie model with the same wind
observer, gates, geodesic cost-to-go, SDFs, energy term and attitude loop.

MPPI vs CEM, per replan:
  MPPI: one batch of 650 rollouts, new mean = softmax(-cost / lambda)-weighted
        average of the noise.
  CEM:  4 batches of 220 rollouts (880 in all), each refitting a Gaussian to the
        best 26 (12 %); the spread shrinks as it converges.

3D changes vs 2D
----------------
- Controls are 3D accelerations. init_std and min_std get a z entry, scaled
  like the MPPI's vertical noise (z needs less: the gates are 1 m tall).
- Gate crossings outside the opening cost w_gate_miss, and the cost-to-go is
  geodesic (around obstacles), as in the 3D MPPI.
- Rollout noise is seeded (params seed); the 2D script used an unseeded RNG.
"""

from __future__ import annotations

import numpy as np

from .base import register
from .mppi import MPPIController


@register("cem")
class CEMController(MPPIController):
    defaults = {
        **MPPIController.defaults,
        # --- CEM (2D values unless noted) ---
        "horizon": 28,
        "num_samples": 220,             # rollouts per iteration
        "num_iterations": 4,
        "elite_frac": 0.12,             # elites = max(5, round(num_samples * elite_frac))
        "alpha_smooth": 0.72,           # Polyak blend of the mean and std towards the elites
        "init_std": [2.8, 2.8, 1.1],    # m/s^2, sampling spread at the start of each replan (z new)
        "min_std": [0.35, 0.35, 0.15],  # m/s^2, added to the elites' std (z new)
        "num_vis_samples": 25,          # elite rollouts kept for plotting
    }

    def reset(self, obs):
        super().reset(obs)
        p = self.params
        self.init_std = np.asarray(p["init_std"], float).reshape(3)
        self.min_std = np.asarray(p["min_std"], float).reshape(3)
        self.num_elites = max(5, int(round(self.K * p["elite_frac"])))

    def plan(self, pos0, vel0, acc0=None):
        """One CEM replan (2D compute_control in 3D). Returns the first control."""
        p, K, T = self.params, self.K, self.T
        self.n_planner_runs += 1
        acc0 = np.zeros(3) if acc0 is None else acc0
        a = p["alpha_smooth"]
        mean = self.U.copy()
        std = np.broadcast_to(self.init_std, (T, 3)).copy()

        for _ in range(int(p["num_iterations"])):
            U = self._clip_u(mean[None] + self.rng.normal(0.0, 1.0, size=(K, T, 3)) * std[None])
            winds = self.wind_est + self.rng.normal(0.0, p["wind_rollout_sigma"], size=(K, T, 3))
            total, collided, paths, energy = self._rollout_cost(pos0, vel0, acc0, U, winds)
            elite = np.argsort(total)[:self.num_elites]
            mean = a * U[elite].mean(axis=0) + (1.0 - a) * mean
            std = a * (U[elite].std(axis=0) + self.min_std) + (1.0 - a) * std

        self.U = self._clip_u(mean)
        self.sample_trajs = paths[elite[:int(p["num_vis_samples"])]]   # last iteration's elites
        self.plan_energy = float(energy[elite].mean())
        self.all_collided = bool(np.all(collided[elite]))

        # Nominal trajectory under the mean wind estimate (for plotting / inspection)
        traj = np.zeros((T + 1, 3)); traj[0] = pos0
        pp, vv, aa = pos0.copy(), vel0.copy(), acc0.copy()
        pw = np.zeros(T)
        for t in range(T):
            pp, vv, aa = self._step(pp, vv, aa, self.U[t], self.wind_est)
            traj[t + 1] = pp
            pw[t] = self.predicted_power(aa)
        self.plan_traj, self.plan_power = traj, pw

        u0 = self.U[0].copy()
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0.0
        return u0
