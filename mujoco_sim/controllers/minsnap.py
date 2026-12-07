"""3D minimum-snap spline + LQR tracking controller, ported from the 2D
CVXPY version, 2d_drone_racing_simulation_cvxpy_min_snap_lqr.py (branch v1.0).
(It replaces the earlier port of 2d_drone_racing_min_snap_spline_lqr_simulation
(2).py, which solved the same problem with one KKT linear solve and a
sequential CBF projection.)

How it runs
-----------
At reset (once, offline, like the 2D script):
  1. Knots: start -> every waypoint (approach point, gate, ..., goal). A leg
     whose straight line passes too close to an obstacle is replaced by the
     shortest path over a visibility graph of inflated obstacle corners.
  2. Minimum snap: one 7th-order polynomial per segment and axis, minimising
     the integral of squared snap with C^3 continuity at the knots, as a CVXPY
     QP (OSQP) that also keeps the curve inside the arena (minus drone_radius
     + 0.05 m) at 1/4, 1/2 and 3/4 of every segment. Segment times start at length / 4.25 m/s + 0.14 s, then the whole
     spline is slowed until peak speed <= v_ref_max and accel <= a_ref_max.
  3. Clearance repair: if the curve comes within spline_clearance of an
     obstacle, push the nearest detour knot outwards (or insert a new knot
     next to a waypoint) and re-solve, up to 4 times.
Every plan_dt (0.05 s, as in 2D):
  4. LQR: u = a_ref + drag(v - wind_est) - K [p - p_ref, v - v_ref]
     - ki * integral(p - p_ref), with K from the discrete Riccati equation of a
     double integrator, through the CBF safety filter, solved as a CVXPY QP
     over all active barriers at once (with slack), only when the LQR command
     violates one.
  5. The reference clock runs slower when the drone lags the reference by more
     than 0.45 m (2D adaptive clock).

Shared with the 3D MPPI (inherited): Crazyflie drag and attitude lag, wind
observer, gates with approach points, obstacle SDFs, geometric attitude loop,
and the sequential CBF projection as a fallback if the CBF-QP fails. The visibility graph is the 3D DWA's.

3D changes vs 2D
----------------
- Three axes: the same 1D min-snap QP per axis (x, y, z; the arena bounds
  include floor and ceiling), the same 1D LQR gains per axis (the double
  integrator is decoupled), and a 3D CBF-QP (6 walls + obstacles). After the
  QP the command gets the tilt cap (_clip_u).
- Knots: the 2D checkpoints become each gate's approach point and centre, so
  the spline goes straight through the opening along the gate normal.
  Visibility detour nodes get heights interpolated along the leg.
- An exit knot exit_dist past each gate, along its normal. Without it the
  spline can swing back through the frame when the next leg turns sharply.
- Graph edges need path_clearance 0.28 m (2D 0.45 m): chords between
  neighbouring inflated corners are only ~0.37 m from the obstacle, so at
  0.45 m the graph fell apart and legs fell back to straight lines through
  obstacles. The spline repair still keeps the curve spline_clearance away.
- The clearance repair only asks for the clearance a waypoint has within
  0.6 m of it (approach points can sit closer than spline_clearance).
- Waypoints are never dropped when they fall within 0.35 m of the previous
  knot (only detour nodes are), and segment end points only need the clearance
  they already have (an approach point can be 0.14 m from an obstacle; in the
  2D code that made every detour fail and the leg went straight through).
"""

from __future__ import annotations

import numpy as np

from .base import register
from .dwa import DWAController
from .mppi import MPPIController


def _basis(tau, deriv):
    """Rows [d^k/dtau^k tau^0 .. tau^7] for each tau (N,) -> (N, 8)."""
    tau = np.atleast_1d(np.asarray(tau, float))
    out = np.zeros((len(tau), 8))
    for p in range(deriv, 8):
        c = 1.0
        for m in range(deriv):
            c *= p - m
        out[:, p] = c * tau ** (p - deriv)
    return out


def _snap_hessian(T):
    H = np.zeros((8, 8))
    for r in range(4, 8):
        fr = r * (r - 1) * (r - 2) * (r - 3)
        for s in range(4, 8):
            fs = s * (s - 1) * (s - 2) * (s - 3)
            pw = r + s - 7
            H[r, s] = fr * fs / pw * T ** pw
    return H + 1e-9 * np.eye(8)


def solve_min_snap_1d(vals, durations, v0=0.0, vf=0.0, pos_bounds=None):
    """1D minimum-snap QP over M segments, solved with CVXPY (2D _solve_1d_min_snap_cvxpy).

    min  sum_i c_i^T H_i c_i                      (integrated squared snap)
    s.t. waypoint passage at every knot, start/end velocity, zero accel and jerk,
         C^3 continuity at interior knots, and (if pos_bounds) the curve at 1/4,
         1/2 and 3/4 of every segment inside [lo, hi].   -> coefficients (M, 8)
    """
    import cvxpy as cp
    M = len(durations)
    n = 8 * M
    Q = np.zeros((n, n))
    for i in range(M):
        Q[8 * i:8 * i + 8, 8 * i:8 * i + 8] = _snap_hessian(durations[i])
    A, b = [], []

    def row(entries, val):
        r = np.zeros(n)
        for i, vec in entries:
            r[8 * i:8 * i + 8] += vec
        A.append(r); b.append(val)

    for i in range(M):
        row([(i, _basis(0.0, 0)[0])], vals[i])
        row([(i, _basis(durations[i], 0)[0])], vals[i + 1])
    for d, v in ((1, v0), (2, 0.0), (3, 0.0)):
        row([(0, _basis(0.0, d)[0])], v)
    for d, v in ((1, vf), (2, 0.0), (3, 0.0)):
        row([(M - 1, _basis(durations[-1], d)[0])], v)
    for i in range(M - 1):
        for d in (1, 2, 3):
            row([(i, _basis(durations[i], d)[0]), (i + 1, -_basis(0.0, d)[0])], 0.0)

    c = cp.Variable(n)
    cons = [np.asarray(A) @ c == np.asarray(b)]
    if pos_bounds is not None:
        G = np.zeros((3 * M, n))
        for i in range(M):
            G[3 * i:3 * i + 3, 8 * i:8 * i + 8] = _basis(np.array([0.25, 0.5, 0.75]) * durations[i], 0)
        cons += [G @ c >= pos_bounds[0], G @ c <= pos_bounds[1]]
    prob = cp.Problem(cp.Minimize(cp.quad_form(c, cp.psd_wrap(Q))), cons)
    for solver in (cp.OSQP, cp.CLARABEL, cp.SCS):
        if solver not in cp.installed_solvers():
            continue
        try:
            prob.solve(solver=solver, verbose=False)
        except cp.SolverError:
            continue
        if c.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            break
    else:
        prob.solve(verbose=False)
    if c.value is None:
        raise RuntimeError(f"min-snap QP failed (status {prob.status})")
    return np.asarray(c.value, float).reshape(M, 8)


@register("minsnap")
class MinSnapLQRController(MPPIController):
    defaults = {
        **{k: v for k, v in MPPIController.defaults.items() if k != "w_energy"},   # MPPI-only cost
        "cost_to_go": "euclidean",      # not used (no rollouts); skips the geodesic grid

        # --- min-snap planner (2D values) ---
        "nominal_cruise": 4.25,         # m/s, initial segment time allocation
        "v_ref_max": 4.45,              # m/s, peak planned speed
        "a_ref_max": 5.40,              # m/s^2, peak planned acceleration
        "node_clearance": 0.45,         # m, visibility corner inflation (2D desired_clearance)
        "path_clearance": 0.28,         # m, clearance for a straight leg / graph edge (2D: 0.45,
                                        # but chords between neighbouring corner nodes sit at
                                        # ~0.37 m, so the graph fell apart; 0.28 as in the DWA)
        "exit_dist": 0.6,               # m, knot past each gate along its normal (new in 3D)
        "spline_clearance": 0.24,       # m, repair the spline if it comes closer than this
        "min_knot_spacing": 0.35,       # m, detour knots closer than this are dropped
        "repair_iters": 4,

        # --- LQR tracker (2D values) ---
        "q_pos": 28.0,
        "q_vel": 6.5,
        "r_acc": 0.35,
        "ki_pos": 3.2,                  # 1/s^2, integral gain on position error
        "integral_clip": 1.2,           # m s
        "lag_slowdown": 0.35,           # clock rate = 1 / (1 + this * max(0, lag - lag_free))
        "lag_free": 0.45,               # m
        "preview_time": 1.4,            # s of reference shown as the planned path
    }

    # Visibility graph helpers from the 3D DWA (x-y at the mean waypoint height).
    _clearance = DWAController._clearance
    _segments_clear = DWAController._segments_clear
    _build_visibility = DWAController._build_visibility

    # ------------------------------------------------------------------ setup
    def reset(self, obs):
        super().reset(obs)
        p = self.params
        self._z_ref = float(np.mean(self.wp[:, 2]))
        self._build_visibility()
        self._lqr_gains()
        self._plan_spline(obs["pos"].copy(), obs["vel"].copy())
        self.clock = 0.0
        self.integral = np.zeros(3)
        self.cbf_active_count = 0                       # replans where the CBF-QP changed u
        dense = self.evaluate(np.linspace(0.0, self.duration, 400))[0]
        self.sample_trajs = dense[None]                 # whole spline, drawn faintly
        self.plan_traj = self.evaluate(np.linspace(0.0, p["preview_time"], 28))[0]

    def _lqr_gains(self):
        """1D discrete LQR for e = [p - p_ref, v - v_ref] (2D DARE iteration), same per axis."""
        p, dt = self.params, self.dt
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([[0.5 * dt * dt], [dt]])
        Q, R = np.diag([p["q_pos"], p["q_vel"]]), np.array([[p["r_acc"]]])
        P = Q.copy()
        for _ in range(500):
            BtP = B.T @ P
            Pn = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + BtP @ B, BtP @ A)
            done = np.max(np.abs(Pn - P)) < 1e-10
            P = Pn
            if done:
                break
        self.kp, self.kv = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]

    # ---------------------------------------------------------------- knots
    def _shortest_leg(self, a, b):
        """Points from a to b (excluding a) around obstacles, via the visibility graph."""
        p = self.params
        ends_c = self._clearance(np.array([[a[0], a[1], self._z_ref], [b[0], b[1], self._z_ref]]))
        c_a, c_b = (min(p["path_clearance"], max(float(c) - 0.05, 0.0)) for c in ends_c)
        n = len(self.via)
        if n == 0 or self._segments_clear(a, b, min(c_a, c_b))[0]:
            return [b]
        from scipy.sparse.csgraph import dijkstra
        W = np.full((n + 2, n + 2), np.inf)
        W[1:n + 1, 1:n + 1] = self.via_W
        ends = np.vstack([np.repeat(a[None], n, 0), np.repeat(b[None], n, 0)])
        ok = self._segments_clear(ends, np.vstack([self.via, self.via]), np.r_[np.full(n, c_a), np.full(n, c_b)])
        L = np.linalg.norm(np.vstack([self.via, self.via])[:, :2] - ends[:, :2], axis=1)
        W[0, 1:n + 1] = np.where(ok[:n], L[:n], np.inf)
        W[n + 1, 1:n + 1] = np.where(ok[n:], L[n:], np.inf)
        W[1:n + 1, 0], W[1:n + 1, n + 1] = W[0, 1:n + 1], W[n + 1, 1:n + 1]
        dist, pred = dijkstra(np.where(np.isfinite(W), W, 0.0), directed=False, indices=0,
                              return_predecessors=True)
        if not np.isfinite(dist[n + 1]):
            return [b]
        chain, k = [], pred[n + 1]
        while k > 0:
            chain.append(self.via[k - 1].copy())
            k = pred[k]
        chain.reverse()
        # Heights: interpolate a -> b along the x-y path length.
        pts = [a] + chain + [b]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.asarray(pts)[:, :2], axis=0), axis=1))]
        for q, si in zip(chain, s[1:-1]):
            q[2] = a[2] + (b[2] - a[2]) * si / max(s[-1], 1e-9)
        return chain + [b]

    def _build_knots(self, start):
        p = self.params
        knots, protected = [start], [True]
        for i, wp in enumerate(self.wp):
            for q in self._shortest_leg(knots[-1], wp)[:-1]:
                if np.linalg.norm(q - knots[-1]) >= p["min_knot_spacing"]:
                    knots.append(q); protected.append(False)
            if not protected[-1] and np.linalg.norm(wp - knots[-1]) < p["min_knot_spacing"]:
                knots.pop(); protected.pop()            # keep the waypoint, drop the detour knot
            knots.append(wp.copy()); protected.append(True)
            if self.wp_gate[i] and p["exit_dist"] > 0:  # leave the gate straight, not back through it
                q = wp + p["exit_dist"] * self.wp_n[i]
                if self._clearance(q[None])[0] >= 0.1:
                    knots.append(q); protected.append(True)
        return np.asarray(knots), np.asarray(protected)

    # --------------------------------------------------------------- spline
    def _solve(self, knots, durations, v0):
        self.knots, self.seg_T = knots, durations
        self.cum_T = np.r_[0.0, np.cumsum(durations)]
        self.duration = float(self.cum_T[-1])
        pad = self.params["drone_radius"] + 0.05                         # 2D arena corridor
        lo, hi = self.bounds_lo + pad, self.bounds_hi - pad
        self.coef = np.stack([solve_min_snap_1d(knots[:, ax], durations, v0[ax], 0.0, (lo[ax], hi[ax]))
                              for ax in range(3)], axis=-1)              # (M, 8, 3)

    def evaluate(self, t):
        """Reference (pos, vel, acc), each (N, 3), at times t (N,). Holds still after the end."""
        t = np.atleast_1d(np.asarray(t, float))
        tc = np.clip(t, 0.0, self.duration)
        seg = np.clip(np.searchsorted(self.cum_T, tc, side="right") - 1, 0, len(self.seg_T) - 1)
        tau = tc - self.cum_T[seg]
        C = self.coef[seg]                                                # (N, 8, 3)
        out = [np.einsum("nk,nkj->nj", _basis(tau, d), C) for d in range(3)]
        after = t >= self.duration
        out[1][after] = 0.0
        out[2][after] = 0.0
        return out

    def _plan_spline(self, start, v0):
        p = self.params
        knots, protected = self._build_knots(start)
        for _ in range(int(p["repair_iters"])):
            lens = np.maximum(np.linalg.norm(np.diff(knots, axis=0), axis=1), 0.45)
            dur = lens / p["nominal_cruise"] + 0.14
            dur[0] += 0.14
            dur[-1] += 0.12
            self._solve(knots, dur, v0)
            ts = np.linspace(0.0, self.duration, 600)
            _, vel, acc = self.evaluate(ts)
            scale = max(1.0, np.linalg.norm(vel, axis=1).max() / p["v_ref_max"],
                        np.sqrt(np.linalg.norm(acc, axis=1).max() / p["a_ref_max"]))
            if scale > 1.001:                           # time scaling: v / s, a / s^2
                self._solve(knots, dur * scale, v0)
                ts = np.linspace(0.0, self.duration, 600)
            pos = self.evaluate(ts)[0]
            clear = self._clearance(pos)
            # Near a waypoint that is itself closer than spline_clearance (CP2's approach
            # point is 0.14 m from the cylinder), only ask for the clearance it has;
            # otherwise the repair keeps inserting knots beside it and the curve loops.
            need = np.full(len(pos), p["spline_clearance"])
            for q in knots[protected]:
                near = np.linalg.norm(pos - q, axis=1) < 0.6
                need[near] = np.minimum(need[near], self._clearance(q[None])[0] - 0.03)
            k = int(np.argmin(clear - need))
            if clear[k] >= need[k]:
                break
            # Push the knot nearest in time outwards, or insert one next to a waypoint.
            sh = min(self.obstacles, key=lambda s: float(s.sdf(pos[k:k + 1])[0]))
            n = sh.normal(pos[k]); n[2] = 0.0; n /= max(np.linalg.norm(n), 1e-9)
            j = int(np.argmin(np.abs(self.cum_T - ts[k])))
            push = need[k] - clear[k]
            if not protected[j]:
                knots[j] = knots[j] + n * (push + 0.18)        # 2D: 0.42 - clearance
            else:
                seg = int(np.clip(np.searchsorted(self.cum_T, ts[k]) - 1, 0, len(knots) - 2))
                knots = np.insert(knots, seg + 1, pos[k] + n * (push + 0.22), axis=0)
                protected = np.insert(protected, seg + 1, False)
        self.spline_min_clearance = float(self._clearance(self.evaluate(np.linspace(0, self.duration, 600))[0]).min())

    # -------------------------------------------------------------------- CBF
    def cbf_filter(self, pos, vel, u_nom):
        """CBF as a QP over all active barriers at once (2D CVXPY CBF-QP):
            min |u - u_nom|^2 + 1e4 |slack|^2
            s.t. n_i . (u - drag) >= -(k1 + k2) n_i . v - k1 k2 h_i - slack_i,  |u| <= a_lim.
        Falls back to the sequential projection (MPPIController.cbf_filter) if the QP fails."""
        p = self.params
        u0 = self._clip_u(np.asarray(u_nom, float).copy())
        rel = vel - self.wind_est
        drag = self.c1 * rel + self.c2 * np.linalg.norm(rel) * rel
        cons = []
        for ax in range(3):
            e = np.zeros(3); e[ax] = 1.0
            cons.append((pos[ax] - self.bounds_lo[ax], e))
            cons.append((self.bounds_hi[ax] - pos[ax], -e))
        for s in self.obstacles:
            cons.append((float(s.sdf(pos[None])[0]), s.normal(pos)))
        clear = p["drone_radius"] + p["cbf_clearance_extra"]
        k1, k2 = p["cbf_k1"], p["cbf_k2"]
        N, rhs, act = [], [], []
        for (sd, n), name in zip(cons, self._cbf_names()):
            h = sd - clear
            if h > p["cbf_activation"]:
                continue
            N.append(n); rhs.append(-(k1 + k2) * float(vel @ n) - k1 * k2 * h); act.append(name)
        if not N:
            return u0
        N, rhs = np.asarray(N), np.asarray(rhs)
        if np.all(N @ (u0 - drag) >= rhs):              # nominal command already safe
            return u0
        self.cbf_active_count += 1
        for name, v in zip(act, rhs - N @ (u0 - drag)):  # logging: barriers the nominal violates
            if v > 0:
                self._cbf_note(name, v)
        import cvxpy as cp
        u, slack = cp.Variable(3), cp.Variable(len(N), nonneg=True)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(u - u0) + 1e4 * cp.sum_squares(slack)),
                          [N @ u >= rhs + N @ drag - slack, u >= -self.a_lim, u <= self.a_lim])
        try:
            prob.solve(solver=cp.OSQP, verbose=False)
            if u.value is not None and prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return self._clip_u(np.asarray(u.value, float))
        except cp.SolverError:
            pass
        return super().cbf_filter(pos, vel, u_nom)

    # ---------------------------------------------------------------- control
    def plan(self, pos0, vel0, acc0=None):
        """One LQR step on the spline reference (called every plan_dt by compute)."""
        p, dt = self.params, self.dt
        self.n_planner_runs += 1
        ref_p, ref_v, ref_a = (x[0] for x in self.evaluate(self.clock))
        err_p = pos0 - ref_p
        self.integral = np.clip(self.integral + err_p * dt, -p["integral_clip"], p["integral_clip"])
        rel = vel0 - self.wind_est
        drag = self.c1 * rel + self.c2 * np.linalg.norm(rel) * rel
        u = ref_a + drag - self.kp * err_p - self.kv * (vel0 - ref_v) - p["ki_pos"] * self.integral
        u = self._clip_u(u)

        lag = float(np.linalg.norm(err_p))
        self.clock = min(self.duration, self.clock + dt / (1.0 + p["lag_slowdown"] * max(0.0, lag - p["lag_free"])))

        # Reference preview (plotting) and the power it needs.
        ts = np.linspace(self.clock, min(self.clock + p["preview_time"], self.duration), 28)
        pp, vv, aa = self.evaluate(ts)
        relp = vv - self.wind_est
        self.plan_traj = pp
        self.plan_power = self.predicted_power(aa + self.c1 * relp + self.c2 * np.linalg.norm(relp, axis=1, keepdims=True) * relp)
        self.ref_pos = ref_p
        return u

    # --- compute latency (MPPIController._compute_latency) -------------------
    def _run_planner(self, t, pos, vel, acc):
        """The 20 Hz LQR step on the spline (the spline itself is planned once, at reset)."""
        return {"U": self.plan(pos, vel, acc)[None]}
