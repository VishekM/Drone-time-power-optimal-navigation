"""3D Dynamic Window Approach (DWA) racing controller, ported from the 2D
DWAController in 2d_drone_racing_dwa_simulation.py (branch v1.0).

How it runs
-----------
Every plan_dt (0.05 s, as in 2D):
  1. Local subgoal: the active waypoint, blended towards the next one near the
     end of an approach leg. If an obstacle blocks the straight line, Dijkstra
     over a visibility graph of inflated obstacle corners picks the first corner
     to fly to (the 2D "visibility-aware subgoal").
  2. Dynamic window: in x-y, the 2D candidate set: a polar grid of constant
     accelerations (36 directions x 8 magnitudes, scaled to what the drone can
     reach and shifted by the estimated drag) plus velocity-pursuit arcs towards
     the subgoal. Each is combined with each vertical mode (a PD law that
     brings the drone to the subgoal height).
  3. Admissibility: reject arcs that hit an obstacle, gate frame or wall, or
     cannot stop in time: obstacle clearance >= v^2 / (2 a_brake) (2D rule),
     and for each wall, distance >= (speed towards it)^2 / (2 a_brake).
  4. Score = progress + heading + clearance + speed - smoothness (2D weights),
     take the best arc's first acceleration, pass it through the CBF filter.
     Arcs that pass the active waypoint (through the gate opening) get full
     progress; arcs crossing the gate plane outside the opening are rejected.

Shared with the 3D MPPI (inherited from MPPIController, so both controllers fly
the same model): Crazyflie point-mass rollouts with drag and attitude lag,
thrust-based wind observer, gates with approach points, exact obstacle SDFs,
CBF safety filter, geometric attitude loop. Only the planning step differs.

3D changes vs 2D
----------------
- Vertical channel: num z modes, each a PD law to the subgoal height with
  different gains (z_gains). Constant vertical accelerations, held for 0.8 s,
  overshoot a 1 m gate opening.
- Pursuit arcs track their target velocity during the rollout (the 2D held the
  pursuit acceleration constant), at a few speeds (pursuit_fracs x v_max).
- Walls include floor and ceiling, with a braking rule on the speed towards
  each wall. The 2D rule (total speed vs nearest surface) would cap speed at
  ~2.9 m/s everywhere because the floor is always within ~0.7 m.
- Gate frames are collision checks only: they are left out of the braking rule
  and the clearance score, which would otherwise slow every gate pass to
  ~1.8 m/s and score flying through the opening worse than going around it.
- Passing the waypoint counts as full progress. Without it, flying through a
  gate (and so past its centre) scored worse than hovering in front of it,
  and the drone could stall there for 20 s.
- The visibility graph (step 1) uses world obstacles only, sampled in
  x-y at the mean waypoint height (they are full-height columns here).
- Corner-cut blending only happens from an approach point towards its gate,
  never from a gate towards the next waypoint (that would cut past the frame).
- The node-to-node visibility is computed once at reset (obstacles are static).
"""

from __future__ import annotations

import numpy as np

from .base import register
from .mppi import MPPIController, _Prism, _Cylinder


@register("dwa")
class DWAController(MPPIController):
    defaults = {
        **{k: v for k, v in MPPIController.defaults.items() if k != "w_energy"},   # MPPI-only cost
        "horizon": 16,                  # = predict_steps; sizes the plotted plan
        "cost_to_go": "euclidean",      # DWA steers with its own subgoals (no geodesic field)

        # --- DWA (2D values unless noted) ---
        "predict_steps": 16,            # rollout length (0.8 s at plan_dt 0.05)
        "num_angles": 36,               # horizontal directions
        "num_magnitudes": 8,            # horizontal magnitudes 0.15..1 x max
        "z_gains": [[4.0, 4.0], [9.0, 6.0], [16.0, 8.0]],   # vertical PD modes (kp 1/s^2, kd 1/s), new in 3D
        "pursuit_fracs": [0.4, 0.7, 1.0],   # pursuit arcs at these fractions of v_max (2D: one, at v_max)
        "w_progress": 3.2,
        "w_heading": 1.6,
        "w_clearance": 1.4,
        "w_velocity": 0.85,
        "w_smooth": 0.12,
        "pursuit_gain": 3.8,            # 1/s, the direct goal-pursuit candidate
        "clearance_cap": 1.2,           # m, clearance score saturates here
        "collide_margin": 0.05,         # m, arcs closer than this to a surface are rejected
        "wall_pad": 0.14,               # m, on top of drone_radius
        "node_clearance": 0.45,         # m, inflation of visibility-graph corners
        "path_clearance": 0.28,         # m, clearance for a "clear" straight segment
        "blend_dist": 1.35,             # m, start blending towards the next waypoint
        "num_vis_samples": 22,          # admissible arcs kept for plotting
    }

    # ------------------------------------------------------------------ setup
    def reset(self, obs):
        super().reset(obs)
        p = self.params
        self.T = int(p["predict_steps"])
        ang = np.linspace(0.0, 2.0 * np.pi, int(p["num_angles"]), endpoint=False)
        mag = np.linspace(0.15, 1.0, int(p["num_magnitudes"]))
        A, M = np.meshgrid(ang, mag, indexing="ij")
        self.cand_xy = np.vstack([np.zeros((1, 2)),
                                  np.column_stack([(M * np.cos(A)).ravel(), (M * np.sin(A)).ravel()])])
        self.z_gains = np.asarray(p["z_gains"], float).reshape(-1, 2)
        self.prev_u = np.zeros(3)
        self.subgoal = self.wp[self.active].copy()
        self.plan_traj = np.repeat(obs["pos"][None], self.T + 1, axis=0)
        self.plan_power = np.zeros(self.T)
        self._z_ref = float(np.mean(self.wp[:, 2]))
        self._build_visibility()

    def _clearance(self, pts):
        """Min clearance (m) from drone body to world obstacles, per point (N, 3)."""
        self.n_clear_pts = getattr(self, "n_clear_pts", 0) + len(pts)      # MCU compute model
        d = np.full(len(pts), np.inf)
        for s in self.obstacles:
            d = np.minimum(d, s.sdf(pts))
        return d - self.params["drone_radius"]

    def _segments_clear(self, a, b, clearance):
        """Vectorised: is each straight segment a[i] -> b[i] at least `clearance` from obstacles?
        clearance may be a scalar or one value per segment."""
        a, b = np.atleast_2d(a), np.atleast_2d(b)
        ts = np.linspace(0.0, 1.0, 25)
        pts = a[:, None, :] + ts[None, :, None] * (b - a)[:, None, :]
        pts = pts.reshape(-1, 3).copy()
        pts[:, 2] = self._z_ref                      # obstacles are columns: check in x-y
        return self._clearance(pts).reshape(len(a), -1).min(axis=1) >= np.asarray(clearance, float)

    def _build_visibility(self):
        """Inflated corner nodes around each obstacle (2D _build_visibility_nodes), plus
        which pairs see each other."""
        p = self.params
        pad = p["drone_radius"] + p["node_clearance"]
        lo, hi = self.bounds_lo, self.bounds_hi
        cand = []
        for s in self.obstacles:
            if isinstance(s, _Prism):
                v = s.c[:2] + s.v @ s.R[:2, :2].T                     # world x-y vertices (yaw only)
                n = s.n @ s.R[:2, :2].T
                for i in range(len(v)):
                    n_prev, n_cur = n[i - 1], n[i]
                    bis = n_prev + n_cur
                    bis = bis / np.linalg.norm(bis) if np.linalg.norm(bis) > 1e-8 else n_cur
                    cand += [v[i] + d * pad for d in (bis, n_prev, n_cur)]
            else:
                r = s.r if isinstance(s, _Cylinder) else float(np.max(s.aabb_h[:2]))
                c = s.c[:2] if isinstance(s, _Cylinder) else s.aabb_c[:2]
                cand += [c + (r + pad) * np.array([np.cos(a), np.sin(a)])
                         for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
        nodes = []
        for q in cand:
            if not (lo[0] + 0.25 <= q[0] <= hi[0] - 0.25 and lo[1] + 0.25 <= q[1] <= hi[1] - 0.25):
                continue
            if self._clearance(np.array([[q[0], q[1], self._z_ref]]))[0] >= 0.9 * p["node_clearance"]:
                nodes.append([q[0], q[1], self._z_ref])
        self.via = np.asarray(nodes, float).reshape(-1, 3)
        n = len(self.via)
        W = np.full((n, n), np.inf)
        if n:
            i, j = np.triu_indices(n, 1)
            ok = self._segments_clear(self.via[i], self.via[j], p["path_clearance"])
            L = np.linalg.norm(self.via[i, :2] - self.via[j, :2], axis=1)
            W[i[ok], j[ok]] = L[ok]
            W[j[ok], i[ok]] = L[ok]
        self.via_W = W

    # --------------------------------------------------------------- subgoal
    def _select_subgoal(self, pos):
        p = self.params
        i = self.active
        target = self.wp[i].copy()
        last = len(self.wp) - 1
        # Blend towards the gate near the end of an approach leg (2D corner cutting).
        if i < last and not self.wp_gate[i] and self.wp_gate[i + 1]:
            d = float(np.linalg.norm(target - pos))
            if d < p["blend_dist"] and self._segments_clear(pos, self.wp[i + 1], p["path_clearance"] + 0.02)[0]:
                blend = np.clip((p["blend_dist"] - d) / 0.85, 0.0, 0.65)
                target = (1.0 - blend) * target + blend * self.wp[i + 1]
        # Segments that touch the drone or the target only need the clearance that end
        # already has (capped at path_clearance). Otherwise, when either is closer than
        # path_clearance to an obstacle (e.g. CP2's approach point is 0.14 m from the
        # cylinder), every segment from it fails, Dijkstra finds no path and the drone
        # is sent straight at the blocked target (a 2D bug).
        ends_c = self._clearance(np.array([[pos[0], pos[1], self._z_ref], [target[0], target[1], self._z_ref]]))
        c_start, c_end = (min(p["path_clearance"], max(float(c) - 0.05, 0.0)) for c in ends_c)
        if self._segments_clear(pos, target, min(c_start, c_end))[0] or len(self.via) == 0:
            return target

        # Dijkstra over [pos, via nodes..., target]
        from scipy.sparse.csgraph import dijkstra
        n = len(self.via)
        W = np.full((n + 2, n + 2), np.inf)
        W[1:n + 1, 1:n + 1] = self.via_W
        ends = np.vstack([np.repeat(pos[None], n, 0), np.repeat(target[None], n, 0)])
        req = np.r_[np.full(n, c_start), np.full(n, c_end)]
        ok = self._segments_clear(ends, np.vstack([self.via, self.via]), req)
        L = np.linalg.norm(np.vstack([self.via, self.via])[:, :2] - ends[:, :2], axis=1)
        W[0, 1:n + 1] = np.where(ok[:n], L[:n], np.inf)
        W[n + 1, 1:n + 1] = np.where(ok[n:], L[n:], np.inf)
        W[1:n + 1, 0], W[1:n + 1, n + 1] = W[0, 1:n + 1], W[n + 1, 1:n + 1]
        G = np.where(np.isfinite(W), W, 0.0)
        self.n_dijkstra_nn = getattr(self, "n_dijkstra_nn", 0) + (n + 2) ** 2
        dist, pred = dijkstra(G, directed=False, indices=0, return_predecessors=True)
        if not np.isfinite(dist[n + 1]):
            return target
        k = n + 1
        while pred[k] != 0 and pred[k] >= 0:
            k = pred[k]
        if k == n + 1:
            return target
        node = self.via[k - 1].copy()
        node[2] = target[2]                           # fly the corner at the target's height
        return node

    # ---------------------------------------------------------------- planner
    def plan(self, pos0, vel0, acc0=None):
        p, T = self.params, self.T
        self.n_planner_runs += 1
        acc0 = np.zeros(3) if acc0 is None else acc0
        last = len(self.wp) - 1
        is_final = self.active == last

        subgoal = self._select_subgoal(pos0)
        self.subgoal = subgoal
        to_sub = subgoal - pos0
        d_sub = float(np.linalg.norm(to_sub))
        goal_dir = to_sub / max(d_sub, 1e-6)

        rel = vel0 - self.wind_est
        est_drag = self.c1 * rel + self.c2 * np.linalg.norm(rel) * rel

        # Horizontal candidates: constant accelerations (2D grid) + pursuit arcs.
        max_net = max(3.5, p["a_max"] - 0.65 * float(np.linalg.norm(est_drag[:2])))
        const_xy = self.cand_xy * max_net + est_drag[:2]
        fracs = np.asarray(p["pursuit_fracs"], float)
        d_xy = float(np.linalg.norm(to_sub[:2]))
        dir_xy = to_sub[:2] / max(d_xy, 1e-6)
        v_top = min(p["v_max"], max(0.8, 2.6 * d_sub)) if is_final else p["v_max"]
        n_c, n_p, n_z = len(const_xy), len(fracs), len(self.z_gains)
        n_h = n_c + n_p
        K = n_h * n_z
        self.n_arcs = K
        h_idx = np.tile(np.arange(n_h), n_z)                 # horizontal candidate per arc
        z_idx = np.repeat(np.arange(n_z), n_h)               # vertical mode per arc
        pursuit = h_idx >= n_c
        u_const = np.zeros((K, 2))
        u_const[~pursuit] = const_xy[h_idx[~pursuit]]
        v_des = np.zeros((K, 2))
        v_des[pursuit] = dir_xy * v_top * fracs[h_idx[pursuit] - n_c][:, None]
        kz, dz = self.z_gains[z_idx, 0], self.z_gains[z_idx, 1]
        z_ref = subgoal[2]

        def command(pos, vel):
            rel = vel - self.wind_est
            drag = self.c1 * rel + self.c2 * np.linalg.norm(rel, axis=1, keepdims=True) * rel
            u = np.empty((K, 3))
            u[:, :2] = np.where(pursuit[:, None], p["pursuit_gain"] * (v_des - vel[:, :2]) + drag[:, :2], u_const)
            u[:, 2] = kz * (z_ref - pos[:, 2]) - dz * vel[:, 2] + drag[:, 2]
            return self._clip_u(u)

        pos = np.repeat(pos0[None], K, 0)
        vel = np.repeat(vel0[None], K, 0)
        acc = np.repeat(acc0[None], K, 0)
        trajs = np.empty((K, T + 1, 3)); trajs[:, 0] = pos0
        clear = np.full(K, np.inf)                           # world obstacles (2D clearance)
        collided = np.zeros(K, bool)
        wall_ok = np.ones(K, bool)
        r = p["drone_radius"]
        a_brake = max(2.5, p["a_max"] - float(np.linalg.norm(est_drag)))
        thresh = max(p["clearance_cap"], p["v_max"] ** 2 / (2.0 * a_brake) + 0.08) + r + 0.05
        lo = self.bounds_lo + r + p["wall_pad"]
        hi = self.bounds_hi - r - p["wall_pad"]
        n_obs = len(self.obstacles)
        reached = np.zeros(K, bool)
        i_act = self.active

        u0 = None
        U_arcs = np.empty((K, T, 3))
        for t in range(T):
            prev = pos
            u = command(pos, vel)
            U_arcs[:, t] = u
            if u0 is None:
                u0 = u
            pos, vel, acc = self._step(pos, vel, acc, u, self.wind_est)
            trajs[:, t + 1] = pos
            hit, miss = self._reached(prev, pos, i_act, with_miss=True)
            collided |= miss & ~reached                      # through the gate frame's plane, outside it
            reached |= hit
            d_lo, d_hi = pos - lo, hi - pos
            collided |= (np.minimum(d_lo, d_hi).min(axis=1) <= 0.0)
            pts = np.concatenate([0.5 * (prev + pos), pos])
            for j, sh in enumerate(self.shapes):
                d2 = sh.sdf_near(pts, thresh) - r
                d = np.minimum(d2[:K], d2[K:])
                collided |= d <= p["collide_margin"]
                if j < n_obs:                                # gate frames: collision only
                    clear = np.minimum(clear, d)

        # Braking rule. Obstacles: 2D rule on total speed. Walls: speed towards each wall.
        speed = np.linalg.norm(vel, axis=1)
        brake = lambda v: v ** 2 / (2.0 * a_brake) + 0.08     # noqa: E731
        d_lo, d_hi = pos - lo, hi - pos
        wall_ok = np.all((d_lo >= brake(np.maximum(-vel, 0.0))) & (d_hi >= brake(np.maximum(vel, 0.0))), axis=1)
        admissible = ~collided & (clear >= brake(speed)) & wall_ok
        if not np.any(admissible):
            admissible = ~collided
        if not np.any(admissible):
            admissible = np.ones(K, bool)
        cand = u0

        horizon_len = max(p["v_max"] * T * self.dt, 1e-4)
        progress = (d_sub - np.linalg.norm(subgoal - pos, axis=1)) / horizon_len
        # A rollout that passes the active waypoint gets full progress: otherwise
        # flying through a gate (and past its centre) scores worse than hovering
        # in front of it, and the drone can stall there.
        progress = np.where(reached, d_sub / horizon_len + 0.5, progress)
        to_end = subgoal - pos
        dir_end = to_end / np.maximum(np.linalg.norm(to_end, axis=1, keepdims=True), 1e-6)
        heading = np.sum(vel / np.maximum(speed[:, None], 1e-6) * dir_end, axis=1)
        heading = np.where(reached, 1.0, heading)
        clear_score = np.clip(clear, 0.0, p["clearance_cap"]) / p["clearance_cap"]
        if is_final and d_sub < 1.6:
            speed_score = 1.0 - np.abs(speed - max(0.9, 2.4 * d_sub)) / p["v_max"]
        else:
            speed_score = speed / p["v_max"]
        smooth = np.linalg.norm(cand - self.prev_u, axis=1) / p["a_max"]
        score = (p["w_progress"] * progress + p["w_heading"] * heading + p["w_clearance"] * clear_score
                 + p["w_velocity"] * speed_score - p["w_smooth"] * smooth)
        score = np.where(admissible, score, -1e6 + clear)

        best = int(np.argmax(score))
        u = cand[best].copy()
        self.prev_u = u.copy()

        # For plotting / inspection
        self.plan_traj = trajs[best]
        self.plan_U = U_arcs[best]                           # the arc's controls (latency mode)
        adm = np.flatnonzero(admissible)
        top = adm[np.argsort(score[adm])[-int(p["num_vis_samples"]):]] if len(adm) else np.arange(min(K, 22))
        self.sample_trajs = trajs[top]
        aa, pw = acc0.copy(), np.zeros(T)
        for t in range(T):
            aa = aa + self.lag_gain * (u - aa)
            pw[t] = self.predicted_power(aa)
        self.plan_power = pw
        self.num_admissible = int(admissible.sum())
        return u

    # --- compute latency (MPPIController._compute_latency) -------------------
    def _run_planner(self, t, pos, vel, acc):
        """DWA replan; until the next one is available the best arc's controls are flown."""
        self.plan(pos, vel, acc)
        return {"U": self.plan_U.copy()}
