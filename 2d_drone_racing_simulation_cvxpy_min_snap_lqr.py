"""
2D Drone Racing Simulation with CVXPY Minimum-Snap Spline Planning & LQR Tracking.

This script preserves the exact 2D drone racing environment, dynamics, stochastic
wind shear field, battery consumption model, CBF safety filter, and live
telemetry visualization from the previous simulations, using CVXPY to formulate
and solve the Minimum-Snap 7th-order piecewise polynomial trajectory QP:
  1. Collision-free via-point corridor refinement + Minimum-Snap 7th-order
     piecewise polynomial trajectory generation solved via CVXPY Quadratic
     Programming (C^3 smooth in position, velocity, acceleration, and jerk,
     with arena corridor bounds and waypoint passage constraints).
  2. Discrete-Time Linear Quadratic Regulator (LQR) feedback tracking with
     reference acceleration feedforward and online aerodynamic wind-drag
     cancellation.

Dependencies:
    pip install numpy matplotlib cvxpy
"""

import sys
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation


# ==============================================================================
# 1. Environment & Obstacle Geometry Utilities
# ==============================================================================

class ConvexPolygonObstacle:
    """Represents a convex polygonal obstacle with vertices in counter-clockwise order."""

    def __init__(self, vertices: np.ndarray, safety_margin: float = 0.32):
        self.vertices = np.asarray(vertices, dtype=float)
        self.safety_margin = safety_margin
        # Precompute edges and outward edge normals for fast vectorized half-space checks
        self.edges = np.roll(self.vertices, -1, axis=0) - self.vertices
        self.edge_len_sq = np.sum(self.edges ** 2, axis=1)
        # For CCW vertices, outward normal is (dy, -dx) normalized
        normals = np.column_stack((self.edges[:, 1], -self.edges[:, 0]))
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        self.normals = normals / np.maximum(norms, 1e-8)

    def signed_distance_batch(self, points: np.ndarray) -> np.ndarray:
        """
        Computes exact Euclidean signed distance for a batch of 2D points.
        Negative values indicate points strictly inside the polygon.
        """
        pts = np.asarray(points, dtype=float)
        orig_shape = pts.shape[:-1]
        flat_pts = pts.reshape(-1, 2)

        # Half-space projections for interior check
        diff = flat_pts[:, np.newaxis, :] - self.vertices[np.newaxis, :, :]
        projections = np.sum(diff * self.normals[np.newaxis, :, :], axis=-1)
        max_proj = np.max(projections, axis=-1)

        # Exact distance to polygon boundary segments
        t = np.sum(diff * self.edges[np.newaxis, :, :], axis=-1) / np.maximum(
            self.edge_len_sq[np.newaxis, :], 1e-8
        )
        t = np.clip(t, 0.0, 1.0)
        closest_pts = self.vertices[np.newaxis, :, :] + t[:, :, np.newaxis] * self.edges[np.newaxis, :, :]
        edge_dists = np.linalg.norm(flat_pts[:, np.newaxis, :] - closest_pts, axis=-1)
        min_edge_dist = np.min(edge_dists, axis=-1)

        signed_dist = np.where(max_proj <= 0.0, max_proj, min_edge_dist)
        return signed_dist.reshape(orig_shape)

    def closest_point_and_normal(self, point: np.ndarray):
        """Returns signed distance and unit outward normal at a single 2D point."""
        p = np.asarray(point, dtype=float)
        diff = p[np.newaxis, :] - self.vertices
        projections = np.sum(diff * self.normals, axis=-1)
        max_proj = float(np.max(projections))

        t = np.clip(np.sum(diff * self.edges, axis=-1) / np.maximum(self.edge_len_sq, 1e-8), 0.0, 1.0)
        closest_pts = self.vertices + t[:, np.newaxis] * self.edges
        dists = np.linalg.norm(p[np.newaxis, :] - closest_pts, axis=-1)
        idx = int(np.argmin(dists))

        if max_proj <= 0.0:
            max_idx = int(np.argmax(projections))
            return max_proj, self.normals[max_idx].copy()

        vec = p - closest_pts[idx]
        norm = float(np.linalg.norm(vec))
        out_normal = vec / norm if norm > 1e-8 else self.normals[idx].copy()
        return float(dists[idx]), out_normal


class CircleObstacle:
    """Represents a circular obstacle defined by center and radius."""

    def __init__(self, center: tuple, radius: float, safety_margin: float = 0.32):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.safety_margin = safety_margin

    def signed_distance_batch(self, points: np.ndarray) -> np.ndarray:
        """Computes exact signed distance from circle boundary for a batch of 2D points."""
        dist_to_center = np.linalg.norm(points - self.center, axis=-1)
        return dist_to_center - self.radius

    def closest_point_and_normal(self, point: np.ndarray):
        """Returns signed distance and unit outward normal at a single 2D point."""
        vec = np.asarray(point, dtype=float) - self.center
        dist = float(np.linalg.norm(vec))
        out_normal = vec / dist if dist > 1e-8 else np.array([1.0, 0.0])
        return dist - self.radius, out_normal


# ==============================================================================
# 1b. Stochastic Wind Shear Field Model
# ==============================================================================

class StochasticWindShearField:
    """
    2D Spatially-Varying Stochastic Wind Shear Field.

    Combines spatial shear layers, temporally correlated Ornstein-Uhlenbeck
    gusts, and high-frequency stochastic turbulence fluctuations.
    """

    def __init__(
        self,
        base_shear_strength: float = 3.6,
        gust_sigma: float = 1.15,
        ou_theta: float = 0.85,
        seed: int = 42,
    ):
        self.base_shear_strength = base_shear_strength
        self.gust_sigma = gust_sigma
        self.ou_theta = ou_theta
        self.rng = np.random.default_rng(seed)
        self.gust_state = np.array([0.4, -0.3, 0.0], dtype=float)

    def step_stochastic_process(self, dt: float) -> None:
        """Advances the stochastic Ornstein-Uhlenbeck wind gust state by dt."""
        dW = self.rng.normal(0.0, np.sqrt(dt), size=3)
        self.gust_state += (
            -self.ou_theta * self.gust_state * dt + self.gust_sigma * dW
        )

    def sample_wind(
        self,
        positions: np.ndarray,
        t: float,
        add_turbulence: bool = True,
    ) -> np.ndarray:
        """Evaluates the 2D wind velocity vector [wx, wy] (m/s) at given positions."""
        pts = np.asarray(positions, dtype=float)
        x = pts[..., 0]
        y = pts[..., 1]

        gx, gy, shear_mod = self.gust_state
        shear_amp = self.base_shear_strength * (1.0 + 0.35 * np.tanh(shear_mod))

        wx = (
            shear_amp * np.tanh((y - 6.0) / 2.6)
            + 0.85 * np.sin(0.55 * y + 0.7 * t)
            + gx
        )

        wy = (
            0.75 * shear_amp * np.sin((x - 5.5) / 2.4) * np.cos(0.35 * y)
            - 0.65 * np.cos(0.5 * x - 0.6 * t)
            + gy
        )

        wind = np.stack((wx, wy), axis=-1)

        if add_turbulence:
            turb = self.rng.normal(0.0, 0.35, size=wind.shape)
            wind = wind + turb

        return wind


# ==============================================================================
# 1c. Quadrotor LiPo Battery Consumption Model
# ==============================================================================

class BatteryModel:
    """
    Physics-based LiPo battery and propulsion power consumption model.
    """

    def __init__(
        self,
        capacity_mah: float = 450.0,
        num_cells: int = 3,
        mass_kg: float = 0.45,
        gravity: float = 9.81,
        prop_efficiency: float = 0.66,
        k_induced: float = 5.2,
        avionics_power_w: float = 2.8,
        r_internal_ohm: float = 0.048,
        initial_soc: float = 1.0,
    ):
        self.capacity_ah = capacity_mah / 1000.0
        self.num_cells = num_cells
        self.mass_kg = mass_kg
        self.gravity = gravity
        self.prop_efficiency = prop_efficiency
        self.k_induced = k_induced
        self.avionics_power_w = avionics_power_w
        self.r_internal_ohm = r_internal_ohm

        self.nominal_voltage = 3.7 * num_cells
        self.total_energy_j = self.capacity_ah * self.nominal_voltage * 3600.0

        self.soc = float(np.clip(initial_soc, 0.0, 1.0))
        self.energy_used_j = (1.0 - self.soc) * self.total_energy_j
        self.voltage = self.open_circuit_voltage(self.soc)
        self.current_a = 0.0
        self.power_w = 0.0

    def open_circuit_voltage(self, soc: float) -> float:
        """Non-linear LiPo discharge curve (4.20V/cell full -> 3.30V/cell empty)."""
        s = float(np.clip(soc, 0.0, 1.0))
        v_cell = 3.30 + 0.72 * s + 0.18 * (s ** 3)
        return self.num_cells * v_cell

    def step(self, u_cmd: np.ndarray, a_max: float, dt: float) -> dict:
        """Updates battery state over timestep dt given commanded horizontal acceleration u_cmd."""
        u_clipped = np.clip(u_cmd, -a_max, a_max)
        horiz_acc = float(np.linalg.norm(u_clipped))

        f_hover = self.mass_kg * self.gravity
        f_horiz = self.mass_kg * horiz_acc
        total_thrust = np.hypot(f_hover, f_horiz)

        p_rotor = (
            self.k_induced * (total_thrust ** 1.5)
            + 0.35 * self.mass_kg * (horiz_acc ** 2)
        ) / max(self.prop_efficiency, 1e-3)

        p_load = self.avionics_power_w + p_rotor

        v_oc = self.open_circuit_voltage(self.soc)
        discriminant = max(v_oc ** 2 - 4.0 * self.r_internal_ohm * p_load, 0.1)
        current = (v_oc - np.sqrt(discriminant)) / (2.0 * self.r_internal_ohm)
        v_term = max(v_oc - current * self.r_internal_ohm, 3.0 * self.num_cells)

        p_total = v_oc * current
        self.energy_used_j = min(self.total_energy_j, self.energy_used_j + p_total * dt)
        self.soc = max(0.0, 1.0 - self.energy_used_j / self.total_energy_j)
        self.voltage = v_term
        self.current_a = current
        self.power_w = p_total

        return {
            "soc_pct": self.soc * 100.0,
            "voltage": self.voltage,
            "current": self.current_a,
            "power_w": self.power_w,
            "energy_wh": self.energy_used_j / 3600.0,
        }


# ==============================================================================
# 2. 2D Drone Dynamics Model
# ==============================================================================

class Drone2D:
    """
    2D Point-Mass Double-Integrator Drone Dynamics with relative-airspeed
    aerodynamic drag (linear + quadratic) and acceleration/velocity limits.

    State x: [px, py, vx, vy]
    Control u: [ax, ay]
    """

    def __init__(
        self,
        dt: float = 0.05,
        v_max: float = 4.8,
        a_max: float = 7.2,
        drag_coeff: float = 0.52,
        quad_drag_coeff: float = 0.08,
    ):
        self.dt = dt
        self.v_max = v_max
        self.a_max = a_max
        self.drag_coeff = drag_coeff
        self.quad_drag_coeff = quad_drag_coeff

    def step_batch(
        self,
        states: np.ndarray,
        controls: np.ndarray,
        wind_vectors: np.ndarray = None,
    ) -> np.ndarray:
        """Advances a batch of states forward by dt under commanded thrust and wind."""
        u_clipped = np.clip(controls, -self.a_max, self.a_max)

        pos = states[:, :2]
        vel = states[:, 2:]

        if wind_vectors is None:
            rel_vel = vel
        else:
            rel_vel = vel - wind_vectors

        rel_speed = np.linalg.norm(rel_vel, axis=1, keepdims=True)
        aero_drag = (
            self.drag_coeff * rel_vel
            + self.quad_drag_coeff * rel_speed * rel_vel
        )

        acc = u_clipped - aero_drag
        next_vel = vel + acc * self.dt

        speeds = np.linalg.norm(next_vel, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.v_max / np.maximum(speeds, 1e-8))
        next_vel = next_vel * scale

        next_pos = pos + 0.5 * (vel + next_vel) * self.dt
        return np.hstack((next_pos, next_vel))

    def step_single(
        self,
        state: np.ndarray,
        control: np.ndarray,
        wind_vector: np.ndarray = None,
    ) -> np.ndarray:
        """Advances a single state vector of shape (4,)."""
        w_batch = None if wind_vector is None else wind_vector[np.newaxis, :]
        return self.step_batch(state[np.newaxis, :], control[np.newaxis, :], w_batch)[0]


# ==============================================================================
# 3. CVXPY Minimum-Snap Spline Trajectory Generator & LQR Tracking Controller
# ==============================================================================

class MinSnapSplinePlanner:
    """
    Collision-Free Minimum-Snap Piecewise 7th-Order Polynomial Trajectory Planner
    solved via CVXPY Quadratic Programming (QP).

    Pipeline:
      1. Generates collision-free intermediate via-points around convex obstacles
         between sequential race gates so the corridor avoids obstacle interiors.
      2. Formulates and solves a convex Quadratic Program in CVXPY minimizing
         integrated squared snap:  J = int_0^T ||p^(4)(t)||^2 dt
         subject to waypoint passage, C^3 continuity (position, velocity,
         acceleration, and jerk across interior knots), and arena corridor bounds.
      3. Automatically scales segment durations so peak planned speed and
         acceleration stay within (v_max, a_max) with margin for wind rejection,
         and iteratively refines via-points if curved spline segments dip near
         any obstacle boundary.
    """

    def __init__(
        self,
        obstacles: list,
        bounds: tuple = (0.0, 12.0, 0.0, 12.0),
        drone_radius: float = 0.18,
        v_ref_max: float = 4.1,
        a_ref_max: float = 4.4,
    ):
        self.obstacles = obstacles
        self.bounds = bounds
        self.drone_radius = drone_radius
        self.v_ref_max = v_ref_max
        self.a_ref_max = a_ref_max

        self.knots = None          # (M+1, 2) via-points including start & waypoints
        self.seg_durations = None  # (M,) duration T_i for each segment
        self.cum_times = None      # (M+1,) cumulative knot timestamps
        self.coeffs_x = None       # (M, 8) polynomial coeffs for x(tau)
        self.coeffs_y = None       # (M, 8) polynomial coeffs for y(tau)

    def _min_obstacle_clearance(self, points: np.ndarray) -> float:
        """Returns minimum surface-to-surface clearance from drone body to all obstacles."""
        pts = np.atleast_2d(points)
        min_clear = np.inf
        for obs in self.obstacles:
            s_dist = obs.signed_distance_batch(pts) - self.drone_radius
            min_clear = min(min_clear, float(np.min(s_dist)))
        return min_clear

    def _segment_is_clear(self, p0: np.ndarray, p1: np.ndarray, clearance: float) -> bool:
        """Checks whether straight line segment [p0, p1] maintains required surface clearance."""
        ts = np.linspace(0.0, 1.0, 30)
        samples = p0[np.newaxis, :] + ts[:, np.newaxis] * (p1 - p0)[np.newaxis, :]
        return self._min_obstacle_clearance(samples) >= clearance

    def _generate_candidate_via_nodes(self, clearance: float) -> np.ndarray:
        """Generates inflated obstacle boundary vertices to serve as visibility-graph nodes."""
        xmin, xmax, ymin, ymax = self.bounds
        pad = self.drone_radius + clearance
        nodes = []

        for obs in self.obstacles:
            if isinstance(obs, CircleObstacle):
                r_inf = obs.radius + pad
                for angle in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
                    pt = obs.center + r_inf * np.array([np.cos(angle), np.sin(angle)])
                    if xmin + 0.25 <= pt[0] <= xmax - 0.25 and ymin + 0.25 <= pt[1] <= ymax - 0.25:
                        if self._min_obstacle_clearance(pt) >= clearance * 0.92:
                            nodes.append(pt)
            elif isinstance(obs, ConvexPolygonObstacle):
                n_v = len(obs.vertices)
                for i in range(n_v):
                    v = obs.vertices[i]
                    n_prev = obs.normals[(i - 1) % n_v]
                    n_curr = obs.normals[i]
                    bisector = n_prev + n_curr
                    b_norm = float(np.linalg.norm(bisector))
                    bisector = bisector / b_norm if b_norm > 1e-8 else n_curr
                    for direction in (bisector, n_prev, n_curr):
                        pt = v + direction * pad
                        if xmin + 0.25 <= pt[0] <= xmax - 0.25 and ymin + 0.25 <= pt[1] <= ymax - 0.25:
                            if self._min_obstacle_clearance(pt) >= clearance * 0.92:
                                nodes.append(pt)

        return np.array(nodes, dtype=float) if nodes else np.empty((0, 2), dtype=float)

    def _shortest_safe_leg(
        self, p_start: np.ndarray, p_end: np.ndarray, via_nodes: np.ndarray, clearance: float
    ) -> list:
        """Finds shortest piecewise-linear path from p_start to p_end avoiding obstacles."""
        if self._segment_is_clear(p_start, p_end, clearance):
            return [p_start, p_end]

        all_nodes = np.vstack((p_start[np.newaxis, :], via_nodes, p_end[np.newaxis, :]))
        n = len(all_nodes)
        start_idx = 0
        goal_idx = n - 1

        dist = np.full(n, np.inf, dtype=float)
        parent = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        dist[start_idx] = 0.0

        for _ in range(n):
            unvisited_dists = np.where(visited, np.inf, dist)
            u = int(np.argmin(unvisited_dists))
            if u == goal_idx or not np.isfinite(dist[u]):
                break
            visited[u] = True

            for v in range(n):
                if visited[v] or v == u:
                    continue
                edge_len = float(np.linalg.norm(all_nodes[v] - all_nodes[u]))
                if dist[u] + edge_len < dist[v]:
                    if self._segment_is_clear(all_nodes[u], all_nodes[v], clearance):
                        dist[v] = dist[u] + edge_len
                        parent[v] = u

        if not np.isfinite(dist[goal_idx]):
            return [p_start, p_end]

        path = []
        curr = goal_idx
        while curr != -1:
            path.append(all_nodes[curr])
            curr = parent[curr]
        path.reverse()
        return path

    def _build_collision_free_knots(self, start_pos: np.ndarray, waypoints: np.ndarray) -> np.ndarray:
        """Builds a globally collision-free sequence of knots through all checkpoints to goal."""
        raw_pts = [start_pos.copy()] + [wp.copy() for wp in waypoints]
        desired_clearance = 0.45
        via_nodes = self._generate_candidate_via_nodes(desired_clearance)

        knots = [raw_pts[0]]
        for i in range(len(raw_pts) - 1):
            leg_path = self._shortest_safe_leg(raw_pts[i], raw_pts[i + 1], via_nodes, desired_clearance)
            for pt in leg_path[1:]:
                if np.linalg.norm(pt - knots[-1]) >= 0.35:
                    knots.append(pt)

        return np.array(knots, dtype=float)

    @staticmethod
    def _poly_deriv_basis(tau: float, deriv: int) -> np.ndarray:
        """Evaluates [d^k/dtau^k (tau^0), ..., d^k/dtau^k (tau^7)] for k=deriv."""
        row = np.zeros(8, dtype=float)
        for p in range(deriv, 8):
            coeff = 1.0
            for m in range(deriv):
                coeff *= (p - m)
            row[p] = coeff * (tau ** (p - deriv))
        return row

    @staticmethod
    def _segment_snap_hessian(T: float) -> np.ndarray:
        """Computes 8x8 positive-semidefinite Hessian H_i for int_0^T (p^(4)(tau))^2 dtau."""
        H = np.zeros((8, 8), dtype=float)
        for r in range(4, 8):
            fr = r * (r - 1) * (r - 2) * (r - 3)
            for s in range(4, 8):
                fs = s * (s - 1) * (s - 2) * (s - 3)
                power = r + s - 7
                H[r, s] = (fr * fs / power) * (T ** power)
        # Small positive-definite regularization for numerical conditioning in CVXPY
        H += 1e-9 * np.eye(8)
        return H

    def _solve_1d_min_snap_cvxpy(
        self,
        knot_vals: np.ndarray,
        durations: np.ndarray,
        v0: float = 0.0,
        vf: float = 0.0,
        pos_bounds: tuple = None,
    ) -> np.ndarray:
        """
        Formulates and solves the 1D Minimum-Snap piecewise 7th-order polynomial
        trajectory optimization as a Quadratic Program (QP) using CVXPY.

        Minimizes:
            sum_{i=0}^{M-1} c_i^T H_i c_i   (integrated squared snap)
        Subject to:
            - Exact waypoint passage at every knot
            - Initial & terminal velocity, acceleration, and jerk boundary conditions
            - C^3 continuity (position, velocity, acceleration, jerk) across all interior knots
            - Arena boundary corridor inequalities at interior segment collocation points
        """
        M = len(durations)
        n_vars = 8 * M

        # Block-diagonal positive-definite Hessian Q (8M x 8M)
        Q = np.zeros((n_vars, n_vars), dtype=float)
        for i in range(M):
            Q[8 * i : 8 * (i + 1), 8 * i : 8 * (i + 1)] = self._segment_snap_hessian(durations[i])
        Q_psd = cp.psd_wrap(Q)

        # CVXPY decision variable vector for all M segment polynomial coefficients
        c = cp.Variable(n_vars)

        # Equality constraints: 2M waypoint endpoints + 6 boundary derivs + 3(M-1) continuity
        n_eq = 5 * M + 3
        A_eq = np.zeros((n_eq, n_vars), dtype=float)
        b_eq = np.zeros(n_eq, dtype=float)
        row = 0

        # 1. Waypoint position constraints at start and end of each segment
        for i in range(M):
            A_eq[row, 8 * i : 8 * (i + 1)] = self._poly_deriv_basis(0.0, 0)
            b_eq[row] = knot_vals[i]
            row += 1

            A_eq[row, 8 * i : 8 * (i + 1)] = self._poly_deriv_basis(durations[i], 0)
            b_eq[row] = knot_vals[i + 1]
            row += 1

        # 2. Initial boundary conditions at t = 0: velocity=v0, accel=0, jerk=0
        for deriv, val in ((1, v0), (2, 0.0), (3, 0.0)):
            A_eq[row, 0:8] = self._poly_deriv_basis(0.0, deriv)
            b_eq[row] = val
            row += 1

        # 3. Terminal boundary conditions at t = T_total: velocity=vf, accel=0, jerk=0
        last = M - 1
        for deriv, val in ((1, vf), (2, 0.0), (3, 0.0)):
            A_eq[row, 8 * last : 8 * (last + 1)] = self._poly_deriv_basis(durations[last], deriv)
            b_eq[row] = val
            row += 1

        # 4. C^3 continuity (velocity, acceleration, jerk) across interior knots
        for i in range(M - 1):
            for deriv in (1, 2, 3):
                A_eq[row, 8 * i : 8 * (i + 1)] = self._poly_deriv_basis(durations[i], deriv)
                A_eq[row, 8 * (i + 1) : 8 * (i + 2)] = -self._poly_deriv_basis(0.0, deriv)
                b_eq[row] = 0.0
                row += 1

        constraints = [A_eq @ c == b_eq]

        # 5. Inequality constraints: keep interior spline collocation points strictly within arena bounds
        if pos_bounds is not None:
            p_min, p_max = pos_bounds
            ineq_rows = []
            for i in range(M):
                for frac in (0.25, 0.50, 0.75):
                    row_vec = np.zeros(n_vars, dtype=float)
                    row_vec[8 * i : 8 * (i + 1)] = self._poly_deriv_basis(frac * durations[i], 0)
                    ineq_rows.append(row_vec)
            A_ineq = np.array(ineq_rows, dtype=float)
            constraints.append(A_ineq @ c >= p_min)
            constraints.append(A_ineq @ c <= p_max)

        # Solve convex QP with CVXPY (OSQP / CLARABEL)
        objective = cp.Minimize(cp.quad_form(c, Q_psd))
        problem = cp.Problem(objective, constraints)

        solved = False
        for solver_name in (cp.OSQP, cp.CLARABEL, cp.SCS):
            if solver_name in cp.installed_solvers():
                try:
                    problem.solve(solver=solver_name, verbose=False)
                    if c.value is not None and problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                        solved = True
                        break
                except cp.SolverError:
                    continue

        if not solved:
            problem.solve(verbose=False)

        if c.value is None:
            raise RuntimeError(f"CVXPY Minimum-Snap QP failed to solve (status={problem.status}).")

        return np.asarray(c.value, dtype=float).reshape(M, 8)

    def plan(self, start_state: np.ndarray, waypoints: np.ndarray) -> dict:
        """
        Generates a dynamically feasible, collision-free Minimum-Snap spline
        using CVXPY passing through all checkpoints and ending at the goal.
        """
        start_pos = start_state[:2]
        start_vel = start_state[2:]
        knots = self._build_collision_free_knots(start_pos, waypoints)

        xmin, xmax, ymin, ymax = self.bounds
        x_bounds = (xmin + self.drone_radius + 0.05, xmax - self.drone_radius - 0.05)
        y_bounds = (ymin + self.drone_radius + 0.05, ymax - self.drone_radius - 0.05)

        # Iterative curve-clearance & kinematic time-scaling refinement
        for _ in range(4):
            seg_vecs = np.diff(knots, axis=0)
            seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=1), 0.45)

            # Fast nominal time allocation per segment
            nominal_cruise = 4.25
            durations = seg_lens / nominal_cruise + 0.14
            durations[0] += 0.14
            durations[-1] += 0.12

            coeffs_x = self._solve_1d_min_snap_cvxpy(
                knots[:, 0], durations, v0=start_vel[0], vf=0.0, pos_bounds=x_bounds
            )
            coeffs_y = self._solve_1d_min_snap_cvxpy(
                knots[:, 1], durations, v0=start_vel[1], vf=0.0, pos_bounds=y_bounds
            )

            self.knots = knots
            self.seg_durations = durations
            self.cum_times = np.concatenate(([0.0], np.cumsum(durations)))
            self.coeffs_x = coeffs_x
            self.coeffs_y = coeffs_y

            # Sample densely to check peak velocity, acceleration, and obstacle clearance
            t_samples = np.linspace(0.0, self.cum_times[-1], 600)
            refs = [self.evaluate(t) for t in t_samples]
            pos_arr = np.array([r["pos"] for r in refs])
            vel_arr = np.array([r["vel"] for r in refs])
            acc_arr = np.array([r["acc"] for r in refs])

            max_v = float(np.max(np.linalg.norm(vel_arr, axis=1)))
            max_a = float(np.max(np.linalg.norm(acc_arr, axis=1)))

            # Rescale total time using homogeneous polynomial time-scaling property:
            # v(t/s) = s * v(t), a(t/s) = s^2 * a(t)
            scale_v = max(1.0, max_v / self.v_ref_max)
            scale_a = max(1.0, np.sqrt(max_a / self.a_ref_max))
            time_scale = max(scale_v, scale_a)

            if time_scale > 1.001:
                durations = durations * time_scale
                coeffs_x = self._solve_1d_min_snap_cvxpy(
                    knots[:, 0], durations, v0=start_vel[0], vf=0.0, pos_bounds=x_bounds
                )
                coeffs_y = self._solve_1d_min_snap_cvxpy(
                    knots[:, 1], durations, v0=start_vel[1], vf=0.0, pos_bounds=y_bounds
                )
                self.seg_durations = durations
                self.cum_times = np.concatenate(([0.0], np.cumsum(durations)))
                self.coeffs_x = coeffs_x
                self.coeffs_y = coeffs_y
                refs = [self.evaluate(t) for t in np.linspace(0.0, self.cum_times[-1], 600)]
                pos_arr = np.array([r["pos"] for r in refs])

            # Check if smooth spline curve dipped too close to any obstacle
            min_clear = self._min_obstacle_clearance(pos_arr)
            if min_clear >= 0.24:
                break

            # Push the nearest interior via-point outward rather than creating tiny segments
            worst_idx = 0
            best_d = np.inf
            worst_obs = None
            for idx_p, pt in enumerate(pos_arr):
                for obs in self.obstacles:
                    d = float(obs.signed_distance_batch(pt)) - self.drone_radius
                    if d < best_d:
                        best_d = d
                        worst_idx = idx_p
                        worst_obs = obs

            if worst_obs is not None:
                _, out_n = worst_obs.closest_point_and_normal(pos_arr[worst_idx])
                t_worst = np.linspace(0.0, self.cum_times[-1], 600)[worst_idx]
                nearest_knot_idx = int(np.argmin(np.abs(self.cum_times - t_worst)))
                # Protect start, checkpoints, and goal; shift interior detour knot outward
                protected_pts = np.vstack((start_pos[np.newaxis, :], waypoints))
                is_protected = np.any(
                    np.linalg.norm(protected_pts - knots[nearest_knot_idx], axis=1) < 1e-3
                )
                if not is_protected:
                    knots[nearest_knot_idx] = knots[nearest_knot_idx] + out_n * (0.42 - best_d)
                else:
                    pushed_pt = pos_arr[worst_idx] + out_n * (0.46 - best_d)
                    seg_idx = int(
                        np.clip(
                            np.searchsorted(self.cum_times, t_worst) - 1,
                            0,
                            len(knots) - 2,
                        )
                    )
                    knots = np.insert(knots, seg_idx + 1, pushed_pt, axis=0)

        t_dense = np.linspace(0.0, self.cum_times[-1], 400)
        dense_pos = np.array([self.evaluate(t)["pos"] for t in t_dense])
        return {
            "total_duration": float(self.cum_times[-1]),
            "knots": self.knots.copy(),
            "dense_pos": dense_pos,
        }

    def evaluate(self, t: float) -> dict:
        """Evaluates reference pos, vel, acc, jerk, and snap at trajectory time t."""
        t_clamped = float(np.clip(t, 0.0, self.cum_times[-1]))
        seg_idx = int(np.clip(np.searchsorted(self.cum_times, t_clamped, side="right") - 1, 0, len(self.seg_durations) - 1))
        tau = t_clamped - self.cum_times[seg_idx]

        cx = self.coeffs_x[seg_idx]
        cy = self.coeffs_y[seg_idx]

        b0 = self._poly_deriv_basis(tau, 0)
        b1 = self._poly_deriv_basis(tau, 1)
        b2 = self._poly_deriv_basis(tau, 2)
        b3 = self._poly_deriv_basis(tau, 3)
        b4 = self._poly_deriv_basis(tau, 4)

        pos = np.array([cx @ b0, cy @ b0], dtype=float)
        vel = np.array([cx @ b1, cy @ b1], dtype=float)
        acc = np.array([cx @ b2, cy @ b2], dtype=float)
        jerk = np.array([cx @ b3, cy @ b3], dtype=float)
        snap = np.array([cx @ b4, cy @ b4], dtype=float)

        # Hold zero velocity/acceleration after trajectory end
        if t >= self.cum_times[-1]:
            vel = np.zeros(2, dtype=float)
            acc = np.zeros(2, dtype=float)
            jerk = np.zeros(2, dtype=float)
            snap = np.zeros(2, dtype=float)

        return {"pos": pos, "vel": vel, "acc": acc, "jerk": jerk, "snap": snap}


class LQRTrackerController:
    """
    Discrete-Time Linear Quadratic Regulator (LQR) Trajectory Tracker with:
      - Exact DARE gain synthesis for 2D double-integrator tracking error
      - Reference acceleration feedforward (a_ref)
      - Online aerodynamic wind-drag feedforward cancellation
      - CVXPY Quadratic Program (QP) Control Barrier Function (CBF) safety filter
    """

    def __init__(
        self,
        drone: Drone2D,
        obstacles: list,
        bounds: tuple = (0.0, 12.0, 0.0, 12.0),
        q_pos: float = 28.0,
        q_vel: float = 6.5,
        r_acc: float = 0.35,
    ):
        self.drone = drone
        self.obstacles = obstacles
        self.bounds = bounds
        self.drone_radius = 0.18

        # Build discrete-time error state-space matrices: e_{k+1} = A_d e_k + B_d du_k
        dt = drone.dt
        A_d = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt ],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=float)
        B_d = np.array([
            [0.5 * dt * dt, 0.0          ],
            [0.0,           0.5 * dt * dt],
            [dt,            0.0          ],
            [0.0,           dt           ],
        ], dtype=float)

        Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        R = np.diag([r_acc, r_acc])

        # Solve Discrete-Time Algebraic Riccati Equation (DARE) via fixed-point iteration
        P = Q.copy()
        for _ in range(300):
            BtP = B_d.T @ P
            P_next = Q + A_d.T @ P @ A_d - A_d.T @ P @ B_d @ np.linalg.solve(R + BtP @ B_d, BtP @ A_d)
            if np.max(np.abs(P_next - P)) < 1e-10:
                P = P_next
                break
            P = P_next

        # Optimal LQR state-feedback gain matrix K (2x4): du = -K @ (x - x_ref)
        self.K_lqr = np.linalg.solve(R + B_d.T @ P @ B_d, B_d.T @ P @ A_d)
        self.ki_pos = 3.2
        self.pos_err_integral = np.zeros(2, dtype=float)

    def compute_control(
        self,
        state: np.ndarray,
        ref: dict,
        estimated_wind: np.ndarray,
    ) -> np.ndarray:
        """
        Computes LQR + Integral + Feedforward + Wind-Drag Compensation control input [ax, ay].
        """
        pos = state[:2]
        vel = state[2:]

        # Tracking error e = [px - px_ref, py - py_ref, vx - vx_ref, vy - vy_ref]
        pos_err = pos - ref["pos"]
        self.pos_err_integral = np.clip(
            self.pos_err_integral + pos_err * self.drone.dt, -1.2, 1.2
        )
        err = np.concatenate((pos_err, vel - ref["vel"]))
        u_fb = -self.K_lqr @ err - self.ki_pos * self.pos_err_integral

        # Feedforward reference acceleration + aerodynamic drag cancellation
        rel_vel = vel - estimated_wind
        rel_speed = float(np.linalg.norm(rel_vel))
        est_drag_acc = (
            self.drone.drag_coeff * rel_vel
            + self.drone.quad_drag_coeff * rel_speed * rel_vel
        )

        u_cmd = ref["acc"] + est_drag_acc + u_fb
        return np.clip(u_cmd, -self.drone.a_max, self.drone.a_max)

    def apply_cbf_safety_filter(
        self,
        state: np.ndarray,
        u_nom: np.ndarray,
        estimated_wind: np.ndarray,
    ) -> np.ndarray:
        """
        CVXPY Quadratic Program (QP) Control Barrier Function (CBF) Safety Filter:
            min_{u, slack} ||u - u_nom||_2^2 + 1e4 * ||slack||_2^2
            s.t.  n_i^T (u - f_drag) >= -(k1 + k2)*(n_i^T v) - (k1*k2)*h_i - slack_i
                  -a_max <= u <= a_max,  slack >= 0
        Guarantees minimal-deviation safety projection across all active barriers simultaneously.
        """
        pos = state[:2]
        vel = state[2:]
        u_clipped = np.clip(u_nom.copy(), -self.drone.a_max, self.drone.a_max)

        rel_vel = vel - estimated_wind
        rel_speed = float(np.linalg.norm(rel_vel))
        aero_drag = (
            self.drone.drag_coeff * rel_vel
            + self.drone.quad_drag_coeff * rel_speed * rel_vel
        )

        constraints_list = []
        xmin, xmax, ymin, ymax = self.bounds
        constraints_list.append((pos[0] - xmin, np.array([1.0, 0.0])))
        constraints_list.append((xmax - pos[0], np.array([-1.0, 0.0])))
        constraints_list.append((pos[1] - ymin, np.array([0.0, 1.0])))
        constraints_list.append((ymax - pos[1], np.array([0.0, -1.0])))

        for obs in self.obstacles:
            s_dist, normal = obs.closest_point_and_normal(pos)
            constraints_list.append((s_dist, normal))

        safe_clearance = self.drone_radius + 0.06
        k1, k2 = 7.5, 9.5

        active_normals = []
        active_rhs = []
        needs_filter = False

        for s_dist, normal in constraints_list:
            h = s_dist - safe_clearance
            if h > 0.55:
                continue
            v_n = float(np.dot(vel, normal))
            cbf_rhs = -(k1 + k2) * v_n - (k1 * k2) * h
            active_normals.append(normal)
            active_rhs.append(cbf_rhs)
            if float(np.dot(u_clipped - aero_drag, normal)) < cbf_rhs:
                needs_filter = True

        # Fast bypass when nominal LQR thrust already satisfies every active CBF half-space
        if not needs_filter:
            return u_clipped

        # Solve minimal-deviation CBF-QP via CVXPY
        m_act = len(active_normals)
        A_cbf = np.array(active_normals, dtype=float)
        b_cbf = np.array(active_rhs, dtype=float) + A_cbf @ aero_drag

        u_var = cp.Variable(2)
        slack = cp.Variable(m_act, nonneg=True)
        qp_obj = cp.Minimize(cp.sum_squares(u_var - u_clipped) + 1e4 * cp.sum_squares(slack))
        qp_cons = [
            A_cbf @ u_var >= b_cbf - slack,
            u_var >= -self.drone.a_max,
            u_var <= self.drone.a_max,
        ]
        qp = cp.Problem(qp_obj, qp_cons)
        try:
            qp.solve(solver=cp.OSQP, verbose=False)
            if u_var.value is not None and qp.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
                return np.clip(np.asarray(u_var.value, dtype=float), -self.drone.a_max, self.drone.a_max)
        except cp.SolverError:
            pass

        # Fallback sequential projection if solver encounters numerical issues
        u_safe = u_clipped.copy()
        for _ in range(3):
            for normal, rhs_val in zip(active_normals, active_rhs):
                net_acc_n = float(np.dot(u_safe - aero_drag, normal))
                if net_acc_n < rhs_val:
                    u_safe = np.clip(u_safe + (rhs_val - net_acc_n) * normal, -self.drone.a_max, self.drone.a_max)
        return u_safe

    @staticmethod
    def segment_point_distance(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> float:
        """Computes minimum Euclidean distance from target point to line segment [p0, p1]."""
        seg = p1 - p0
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq < 1e-12:
            return float(np.linalg.norm(target - p0))
        t = float(np.clip(np.dot(target - p0, seg) / seg_len_sq, 0.0, 1.0))
        closest = p0 + t * seg
        return float(np.linalg.norm(target - closest))


# ==============================================================================
# 4. Simulation Setup & Visualization
# ==============================================================================

def build_race_course():
    """Creates the 2D racing course with start, checkpoints, goal, and convex obstacles."""
    start_state = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)

    checkpoints = np.array([
        [3.2, 6.8],   # Checkpoint 1
        [6.5, 9.2],   # Checkpoint 2
        [9.8, 6.2],   # Checkpoint 3
        [6.2, 2.8],   # Checkpoint 4
    ], dtype=float)
    goal_pos = np.array([10.8, 10.5], dtype=float)
    waypoints = np.vstack((checkpoints, goal_pos[np.newaxis, :]))

    obstacles = [
        ConvexPolygonObstacle(
            vertices=[[1.8, 3.2], [3.6, 3.5], [3.8, 5.2], [2.1, 4.8]],
            safety_margin=0.32,
        ),
        CircleObstacle(center=(4.8, 8.2), radius=0.95, safety_margin=0.32),
        ConvexPolygonObstacle(
            vertices=[[5.8, 5.2], [7.8, 5.5], [6.8, 7.2]],
            safety_margin=0.32,
        ),
        CircleObstacle(center=(8.3, 4.1), radius=0.90, safety_margin=0.32),
        ConvexPolygonObstacle(
            vertices=[[8.2, 7.8], [9.6, 7.6], [10.1, 8.8], [9.0, 9.6], [8.0, 8.9]],
            safety_margin=0.32,
        ),
    ]

    return start_state, checkpoints, goal_pos, waypoints, obstacles


def run_simulation():
    """Runs the CVXPY Minimum-Snap Spline + LQR drone racing simulation under stochastic wind shear."""
    try:
        dt = 0.05
        max_steps = 600
        checkpoint_radius = 0.50
        goal_radius = 0.45

        start_state, checkpoints, goal_pos, waypoints, obstacles = build_race_course()
        drone = Drone2D(dt=dt, v_max=4.8, a_max=7.2, drag_coeff=0.52, quad_drag_coeff=0.08)
        wind_field = StochasticWindShearField(
            base_shear_strength=3.6,
            gust_sigma=1.15,
            ou_theta=0.85,
            seed=42,
        )
        battery = BatteryModel(
            capacity_mah=450.0,
            num_cells=3,
            mass_kg=0.45,
            prop_efficiency=0.66,
            k_induced=5.2,
            avionics_power_w=2.8,
            r_internal_ohm=0.048,
            initial_soc=1.0,
        )

        # 1. Generate Global C^3 Minimum-Snap Spline Trajectory via CVXPY QP
        planner = MinSnapSplinePlanner(
            obstacles=obstacles,
            bounds=(0.0, 12.0, 0.0, 12.0),
            drone_radius=0.18,
            v_ref_max=4.45,
            a_ref_max=5.40,
        )
        plan_info = planner.plan(start_state, waypoints)
        spline_duration = plan_info["total_duration"]
        spline_knots = plan_info["knots"]
        spline_dense_pos = plan_info["dense_pos"]
        print(
            f"Solved CVXPY Minimum-Snap Spline QP ({len(spline_knots) - 1} segments, "
            f"nominal duration: {spline_duration:.2f}s)."
        )

        # 2. Synthesize Discrete-Time LQR Tracking Controller + CVXPY CBF-QP Filter
        lqr_tracker = LQRTrackerController(
            drone=drone,
            obstacles=obstacles,
            bounds=(0.0, 12.0, 0.0, 12.0),
            q_pos=28.0,
            q_vel=6.5,
            r_acc=0.35,
        )
        print(
            f"Synthesized Discrete-Time LQR Gains: Kp={lqr_tracker.K_lqr[0, 0]:.2f}, "
            f"Kv={lqr_tracker.K_lqr[0, 2]:.2f}"
        )

        # Precompute spatial grid for wind shear vector field visualization
        grid_coords = np.linspace(0.6, 11.4, 13)
        grid_x, grid_y = np.meshgrid(grid_coords, grid_coords)
        grid_points = np.stack((grid_x, grid_y), axis=-1)

        state = start_state.copy()
        active_wp_idx = 0
        estimated_wind = np.zeros(2, dtype=float)
        traj_clock = 0.0

        history_states = [state.copy()]
        history_accs = []
        history_local_wind = []
        history_est_wind = []
        history_wind_grids = []
        history_ref_pos = []
        history_lookahead_trajs = []
        history_active_idx = [active_wp_idx]
        history_soc = []
        history_power = []
        history_voltage = []
        history_min_clearance = []
        checkpoint_clear_times = []

        print("Running CVXPY Min-Snap Spline + LQR closed-loop tracking under stochastic wind shear...")
        for step in range(max_steps):
            t_curr = step * dt
            wind_field.step_stochastic_process(dt)

            true_local_wind = wind_field.sample_wind(state[:2], t_curr, add_turbulence=True)
            grid_wind = wind_field.sample_wind(grid_points, t_curr, add_turbulence=False)

            history_local_wind.append(true_local_wind.copy())
            history_est_wind.append(estimated_wind.copy())
            history_wind_grids.append(grid_wind)

            # Evaluate current reference state on the Minimum-Snap spline
            ref = planner.evaluate(traj_clock)
            history_ref_pos.append(ref["pos"].copy())

            # Record short-horizon reference preview segment for visualization
            preview_ts = np.linspace(traj_clock, min(traj_clock + 1.4, spline_duration), 28)
            preview_pts = np.array([planner.evaluate(ts)["pos"] for ts in preview_ts])
            history_lookahead_trajs.append(preview_pts)

            # Compute LQR feedback + acceleration feedforward + wind drag compensation
            u_lqr = lqr_tracker.compute_control(state, ref, estimated_wind=estimated_wind)
            # Apply CVXPY CBF-QP safety filter
            u_opt = lqr_tracker.apply_cbf_safety_filter(state, u_lqr, estimated_wind=estimated_wind)

            # Update battery discharge & instantaneous power draw
            batt_stats = battery.step(u_opt, drone.a_max, dt)
            history_soc.append(batt_stats["soc_pct"])
            history_power.append(batt_stats["power_w"])
            history_voltage.append(batt_stats["voltage"])

            # Advance actual drone state under true stochastic wind shear
            prev_pos = state[:2].copy()
            prev_vel = state[2:].copy()
            state = drone.step_single(state, u_opt, wind_vector=true_local_wind)
            realized_acc = (state[2:] - prev_vel) / dt

            # Adaptive trajectory clock progression: slow down reference clock slightly
            # only when severe wind gusts create a large lag error
            pos_lag = float(np.linalg.norm(ref["pos"] - state[:2]))
            clock_rate = 1.0 / (1.0 + 0.35 * max(0.0, pos_lag - 0.45))
            traj_clock = min(spline_duration, traj_clock + dt * clock_rate)

            # Track surface-to-surface clearance from drone body to nearest obstacle
            min_clear = min(
                float(obs.signed_distance_batch(state[:2])) - lqr_tracker.drone_radius
                for obs in obstacles
            )
            history_min_clearance.append(min_clear)

            # Online Wind Disturbance Observer (accounting for linear + quadratic drag)
            eff_drag = drone.drag_coeff + drone.quad_drag_coeff * float(
                np.linalg.norm(prev_vel - estimated_wind)
            )
            inferred_wind = prev_vel + (realized_acc - u_opt) / max(eff_drag, 1e-4)
            inferred_wind = np.clip(inferred_wind, -8.0, 8.0)
            estimated_wind = 0.65 * estimated_wind + 0.35 * inferred_wind

            history_states.append(state.copy())
            history_accs.append(realized_acc)

            # Check checkpoint / goal progression using segment-swept distance threshold
            swept_dist = LQRTrackerController.segment_point_distance(
                prev_pos, state[:2], waypoints[active_wp_idx]
            )
            if active_wp_idx < len(waypoints) - 1:
                if swept_dist <= checkpoint_radius:
                    print(f"Step {step:3d} ({step * dt:4.2f}s): Cleared Checkpoint {active_wp_idx + 1}!")
                    checkpoint_clear_times.append((step * dt, f"CP {active_wp_idx + 1}"))
                    active_wp_idx += 1
            else:
                if swept_dist <= goal_radius:
                    print(f"Step {step:3d} ({step * dt:4.2f}s): Reached Final Goal!")
                    checkpoint_clear_times.append((step * dt, "Goal"))
                    history_active_idx.append(active_wp_idx)
                    break

            history_active_idx.append(active_wp_idx)

        history_states = np.array(history_states)
        history_accs = np.array(history_accs)
        history_local_wind = np.array(history_local_wind)
        history_est_wind = np.array(history_est_wind)
        history_ref_pos = np.array(history_ref_pos)
        history_soc = np.array(history_soc)
        history_power = np.array(history_power)
        history_voltage = np.array(history_voltage)
        history_min_clearance = np.array(history_min_clearance)

        tracking_rmse = float(
            np.sqrt(np.mean(np.sum((history_states[: len(history_ref_pos), :2] - history_ref_pos) ** 2, axis=1)))
        )
        print(f"Minimum obstacle clearance across entire race: {np.min(history_min_clearance):.3f} m")
        print(f"LQR Trajectory Tracking RMSE: {tracking_rmse:.3f} m")

        num_frames = len(history_lookahead_trajs)
        time_axis = np.arange(num_frames) * dt
        total_time = max(time_axis[-1], dt)

        vel_history = history_states[:num_frames, 2:]
        speed_history = np.linalg.norm(vel_history, axis=1)
        acc_mag_history = np.linalg.norm(history_accs, axis=1)
        wind_mag_history = np.linalg.norm(history_local_wind, axis=1)

        # --- Visualization Setup (2D Arena + Velocity, Accel, Wind & Battery Telemetry) ---
        fig = plt.figure(figsize=(15.5, 9.6))
        gs = fig.add_gridspec(4, 2, width_ratios=[1.22, 1.0], hspace=0.44, wspace=0.26)

        ax = fig.add_subplot(gs[:, 0])
        ax_vel = fig.add_subplot(gs[0, 1])
        ax_acc = fig.add_subplot(gs[1, 1], sharex=ax_vel)
        ax_wind = fig.add_subplot(gs[2, 1], sharex=ax_vel)
        ax_batt = fig.add_subplot(gs[3, 1], sharex=ax_vel)
        ax_batt_pwr = ax_batt.twinx()

        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.0, 12.0)
        ax.set_aspect("equal")
        ax.set_xlabel("X Position (m)", fontsize=11)
        ax.set_ylabel("Y Position (m)", fontsize=11)
        ax.set_title("2D Drone Racing with CVXPY Minimum-Snap Spline + LQR under Wind Shear", fontsize=11.4, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

        # Configure Velocity Subplot
        ax_vel.set_xlim(0.0, total_time)
        ax_vel.set_ylim(-drone.v_max * 1.15, drone.v_max * 1.15)
        ax_vel.axhline(drone.v_max, color="#718096", linestyle=":", linewidth=1.1, label=f"v_max ({drone.v_max} m/s)")
        ax_vel.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_vel.set_ylabel("Vel (m/s)", fontsize=9.5)
        ax_vel.set_title("Drone Inertial Velocity Profile", fontsize=10.5, fontweight="bold")
        ax_vel.grid(True, linestyle="--", alpha=0.45)

        # Configure Acceleration Subplot
        acc_limit_display = max(drone.a_max, np.max(acc_mag_history)) * 1.15
        ax_acc.set_xlim(0.0, total_time)
        ax_acc.set_ylim(-acc_limit_display, acc_limit_display)
        ax_acc.axhline(drone.a_max, color="#718096", linestyle=":", linewidth=1.1, label=f"±a_max ({drone.a_max} m/s²)")
        ax_acc.axhline(-drone.a_max, color="#718096", linestyle=":", linewidth=1.1)
        ax_acc.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_acc.set_ylabel("Accel (m/s²)", fontsize=9.5)
        ax_acc.set_title("Drone Net Acceleration Profile", fontsize=10.5, fontweight="bold")
        ax_acc.grid(True, linestyle="--", alpha=0.45)

        # Configure Wind Perturbation Subplot
        wind_limit_display = max(4.5, np.max(np.abs(history_local_wind)) * 1.25, np.max(wind_mag_history) * 1.15)
        ax_wind.set_xlim(0.0, total_time)
        ax_wind.set_ylim(-wind_limit_display, wind_limit_display)
        ax_wind.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_wind.set_ylabel("Wind (m/s)", fontsize=9.5)
        ax_wind.set_title("Local Stochastic Wind Shear Experienced by Drone", fontsize=10.5, fontweight="bold")
        ax_wind.grid(True, linestyle="--", alpha=0.45)

        # Configure Battery SoC (%) & Power Draw (W) Subplot
        min_soc_display = max(0.0, np.min(history_soc) - 2.0)
        max_pwr_display = max(80.0, np.max(history_power) * 1.18)
        ax_batt.set_xlim(0.0, total_time)
        ax_batt.set_ylim(min_soc_display, 101.0)
        ax_batt.set_xlabel("Time (s)", fontsize=10.5)
        ax_batt.set_ylabel("SoC (%)", fontsize=9.5, color="#2f855a")
        ax_batt.tick_params(axis="y", labelcolor="#2f855a")
        ax_batt_pwr.set_ylim(0.0, max_pwr_display)
        ax_batt_pwr.set_ylabel("Power (W)", fontsize=9.5, color="#c53030")
        ax_batt_pwr.tick_params(axis="y", labelcolor="#c53030")
        ax_batt.set_title("Battery State of Charge (SoC) & Electrical Power Draw", fontsize=10.5, fontweight="bold")
        ax_batt.grid(True, linestyle="--", alpha=0.45)

        # Mark checkpoint clearing timestamps on all telemetry plots
        for t_clear, label_text in checkpoint_clear_times:
            for axis in (ax_vel, ax_acc, ax_wind, ax_batt):
                axis.axvline(t_clear, color="#38a169", linestyle="--", alpha=0.55, linewidth=1.0)
            ax_vel.text(
                t_clear,
                drone.v_max * 1.02,
                label_text,
                fontsize=8,
                color="#276749",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # Plot spatial wind shear vector field (quiver grid) in background
        init_grid_w = history_wind_grids[0]
        init_grid_mag = np.linalg.norm(init_grid_w, axis=-1)
        wind_field_quiver = ax.quiver(
            grid_x,
            grid_y,
            init_grid_w[..., 0],
            init_grid_w[..., 1],
            init_grid_mag,
            cmap="cool",
            clim=(0.0, 5.5),
            alpha=0.45,
            scale=38.0,
            width=0.0035,
            zorder=1,
        )
        cbar = fig.colorbar(wind_field_quiver, ax=ax, fraction=0.036, pad=0.02)
        cbar.set_label("Wind Shear Speed (m/s)", fontsize=9.5)

        # Draw convex obstacles
        for idx, obs in enumerate(obstacles):
            label = "Convex Obstacles" if idx == 0 else None
            if isinstance(obs, ConvexPolygonObstacle):
                patch = patches.Polygon(
                    obs.vertices,
                    closed=True,
                    facecolor="#4a5568",
                    edgecolor="#1a202c",
                    linewidth=1.5,
                    alpha=0.85,
                    label=label,
                    zorder=3,
                )
                ax.add_patch(patch)
            elif isinstance(obs, CircleObstacle):
                patch = patches.Circle(
                    obs.center,
                    obs.radius,
                    facecolor="#4a5568",
                    edgecolor="#1a202c",
                    linewidth=1.5,
                    alpha=0.85,
                    label=label,
                    zorder=3,
                )
                ax.add_patch(patch)

        # Draw Start and Goal
        ax.plot(start_state[0], start_state[1], "gs", markersize=10, label="Start", zorder=4)
        goal_circle = patches.Circle(
            goal_pos, goal_radius, facecolor="#48bb78", edgecolor="#22543d", alpha=0.35, zorder=2
        )
        ax.add_patch(goal_circle)
        ax.plot(goal_pos[0], goal_pos[1], "r*", markersize=15, label="Final Goal", zorder=4)

        # Draw Checkpoints (Gates)
        cp_circles = []
        for i, cp_pt in enumerate(checkpoints):
            c_patch = patches.Circle(
                cp_pt,
                checkpoint_radius,
                facecolor="#ecc94b",
                edgecolor="#b7791f",
                linewidth=2.0,
                alpha=0.55,
                label="Checkpoints" if i == 0 else None,
                zorder=2,
            )
            ax.add_patch(c_patch)
            cp_circles.append(c_patch)
            ax.text(
                cp_pt[0],
                cp_pt[1] + checkpoint_radius + 0.18,
                f"CP {i + 1}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#744210",
                zorder=4,
            )

        # Draw Global CVXPY Minimum-Snap Spline Curve & Detour Via-Points
        ax.plot(
            spline_dense_pos[:, 0],
            spline_dense_pos[:, 1],
            color="#ed8936",
            linestyle="--",
            linewidth=1.6,
            alpha=0.75,
            label="CVXPY Min-Snap Spline",
            zorder=3,
        )
        ax.plot(
            spline_knots[1:-1, 0],
            spline_knots[1:-1, 1],
            "d",
            color="#dd6b20",
            markersize=5.5,
            alpha=0.8,
            label="Spline Knots",
            zorder=4,
        )

        # Dynamic plot artists
        lookahead_line, = ax.plot([], [], color="#dd6b20", linewidth=2.4, label="LQR Active Horizon", zorder=4)
        ref_marker, = ax.plot([], [], "o", color="#dd6b20", markersize=6.5, markeredgecolor="white", zorder=5)
        exec_line, = ax.plot([], [], color="#2b6cb0", linewidth=2.4, label="Executed Path", zorder=4)
        drone_marker, = ax.plot([], [], "bo", markersize=9, markeredgecolor="white", markeredgewidth=1.5, label="Drone", zorder=6)
        vel_quiver = ax.quiver([0], [0], [0], [0], color="#2b6cb0", scale=22, width=0.0055, zorder=5)
        local_wind_quiver = ax.quiver([0], [0], [0], [0], color="#00a3c4", scale=22, width=0.0055, zorder=5)

        hud_text = ax.text(
            0.02,
            0.98,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e0", alpha=0.92),
            zorder=7,
        )

        ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

        # Telemetry plot artists
        vx_line, = ax_vel.plot([], [], color="#3182ce", linewidth=1.5, label="vx")
        vy_line, = ax_vel.plot([], [], color="#38a169", linewidth=1.5, label="vy")
        speed_line, = ax_vel.plot([], [], color="#1a202c", linewidth=1.9, linestyle="-", label="||v||")
        vel_cursor = ax_vel.axvline(0.0, color="#dd6b20", linewidth=1.2, alpha=0.85)
        ax_vel.legend(loc="lower left", ncol=4, fontsize=7.8, framealpha=0.9)

        ax_line, = ax_acc.plot([], [], color="#e53e3e", linewidth=1.5, label="ax")
        ay_line, = ax_acc.plot([], [], color="#805ad5", linewidth=1.5, label="ay")
        acc_mag_line, = ax_acc.plot([], [], color="#1a202c", linewidth=1.9, linestyle="-", label="||a||")
        acc_cursor = ax_acc.axvline(0.0, color="#dd6b20", linewidth=1.2, alpha=0.85)
        ax_acc.legend(loc="lower left", ncol=4, fontsize=7.8, framealpha=0.9)

        wx_line, = ax_wind.plot([], [], color="#00a3c4", linewidth=1.5, label="wx (true)")
        wy_line, = ax_wind.plot([], [], color="#d69e2e", linewidth=1.5, label="wy (true)")
        wmag_line, = ax_wind.plot([], [], color="#1a202c", linewidth=1.9, linestyle="-", label="||w||")
        west_line, = ax_wind.plot([], [], color="#718096", linewidth=1.3, linestyle="--", label="||w_est||")
        wind_cursor = ax_wind.axvline(0.0, color="#dd6b20", linewidth=1.2, alpha=0.85)
        ax_wind.legend(loc="lower left", ncol=4, fontsize=7.8, framealpha=0.9)

        soc_line, = ax_batt.plot([], [], color="#2f855a", linewidth=2.1, label="Battery SoC (%)")
        pwr_line, = ax_batt_pwr.plot([], [], color="#e53e3e", linewidth=1.4, alpha=0.85, label="Power (W)")
        batt_cursor = ax_batt.axvline(0.0, color="#dd6b20", linewidth=1.2, alpha=0.85)
        batt_handles = [soc_line, pwr_line]
        ax_batt.legend(batt_handles, [h.get_label() for h in batt_handles], loc="lower left", ncol=2, fontsize=7.8, framealpha=0.9)

        def init():
            exec_line.set_data([], [])
            lookahead_line.set_data([], [])
            ref_marker.set_data([], [])
            drone_marker.set_data([], [])
            hud_text.set_text("")

            vx_line.set_data([], [])
            vy_line.set_data([], [])
            speed_line.set_data([], [])
            ax_line.set_data([], [])
            ay_line.set_data([], [])
            acc_mag_line.set_data([], [])
            wx_line.set_data([], [])
            wy_line.set_data([], [])
            wmag_line.set_data([], [])
            west_line.set_data([], [])
            soc_line.set_data([], [])
            pwr_line.set_data([], [])
            vel_cursor.set_xdata([0.0, 0.0])
            acc_cursor.set_xdata([0.0, 0.0])
            wind_cursor.set_xdata([0.0, 0.0])
            batt_cursor.set_xdata([0.0, 0.0])

            return [
                wind_field_quiver,
                exec_line,
                lookahead_line,
                ref_marker,
                drone_marker,
                vel_quiver,
                local_wind_quiver,
                hud_text,
                vx_line,
                vy_line,
                speed_line,
                vel_cursor,
                ax_line,
                ay_line,
                acc_mag_line,
                acc_cursor,
                wx_line,
                wy_line,
                wmag_line,
                west_line,
                wind_cursor,
                soc_line,
                pwr_line,
                batt_cursor,
                *cp_circles,
            ]

        def update(frame):
            curr = history_states[frame]
            curr_ref = history_ref_pos[frame]
            curr_wind = history_local_wind[frame]
            grid_w = history_wind_grids[frame]
            preview = history_lookahead_trajs[frame]
            wp_idx = history_active_idx[frame]

            # Update background spatial wind shear field
            grid_w_mag = np.linalg.norm(grid_w, axis=-1)
            wind_field_quiver.set_UVC(grid_w[..., 0], grid_w[..., 1], grid_w_mag)

            # Update executed trajectory, drone position, reference carrot, velocity & wind vectors
            exec_line.set_data(history_states[: frame + 1, 0], history_states[: frame + 1, 1])
            lookahead_line.set_data(preview[:, 0], preview[:, 1])
            ref_marker.set_data([curr_ref[0]], [curr_ref[1]])
            drone_marker.set_data([curr[0]], [curr[1]])
            vel_quiver.set_offsets([[curr[0], curr[1]]])
            vel_quiver.set_UVC(curr[2], curr[3])
            local_wind_quiver.set_offsets([[curr[0], curr[1]]])
            local_wind_quiver.set_UVC(curr_wind[0], curr_wind[1])

            # Update checkpoint colors
            for i, c_patch in enumerate(cp_circles):
                if i < wp_idx:
                    c_patch.set_facecolor("#48bb78")
                    c_patch.set_edgecolor("#22543d")
                elif i == wp_idx:
                    c_patch.set_facecolor("#ed8936")
                    c_patch.set_edgecolor("#9c4221")
                else:
                    c_patch.set_facecolor("#ecc94b")
                    c_patch.set_edgecolor("#b7791f")

            # Update telemetry curves
            t_slice = time_axis[: frame + 1]
            vx_line.set_data(t_slice, vel_history[: frame + 1, 0])
            vy_line.set_data(t_slice, vel_history[: frame + 1, 1])
            speed_line.set_data(t_slice, speed_history[: frame + 1])
            vel_cursor.set_xdata([time_axis[frame], time_axis[frame]])

            ax_line.set_data(t_slice, history_accs[: frame + 1, 0])
            ay_line.set_data(t_slice, history_accs[: frame + 1, 1])
            acc_mag_line.set_data(t_slice, acc_mag_history[: frame + 1])
            acc_cursor.set_xdata([time_axis[frame], time_axis[frame]])

            wx_line.set_data(t_slice, history_local_wind[: frame + 1, 0])
            wy_line.set_data(t_slice, history_local_wind[: frame + 1, 1])
            wmag_line.set_data(t_slice, wind_mag_history[: frame + 1])
            west_line.set_data(t_slice, np.linalg.norm(history_est_wind[: frame + 1], axis=1))
            wind_cursor.set_xdata([time_axis[frame], time_axis[frame]])

            soc_line.set_data(t_slice, history_soc[: frame + 1])
            pwr_line.set_data(t_slice, history_power[: frame + 1])
            batt_cursor.set_xdata([time_axis[frame], time_axis[frame]])

            speed = speed_history[frame]
            acc_mag = acc_mag_history[frame]
            wind_mag = wind_mag_history[frame]
            curr_soc = history_soc[frame]
            curr_pwr = history_power[frame]
            curr_volt = history_voltage[frame]
            curr_clear = history_min_clearance[frame]
            track_err = float(np.linalg.norm(curr[:2] - curr_ref))
            target_label = f"CP {wp_idx + 1}" if wp_idx < len(checkpoints) else "GOAL"
            hud_text.set_text(
                f"Time:      {frame * dt:5.2f} s (Track Err: {track_err:4.2f} m)\n"
                f"Speed:     {speed:4.2f} m/s\n"
                f"Accel:     {acc_mag:4.2f} m/s²\n"
                f"Wind:      {wind_mag:4.2f} m/s ({curr_wind[0]:+4.1f}, {curr_wind[1]:+4.1f})\n"
                f"Battery:   {curr_soc:5.1f}% ({curr_volt:4.2f}V | {curr_pwr:5.1f}W)\n"
                f"Clearance: {curr_clear:4.2f} m (CVXPY CBF-QP)\n"
                f"Target:    {target_label} ({min(wp_idx, len(checkpoints))}/{len(checkpoints)} CPs)"
            )

            return [
                wind_field_quiver,
                exec_line,
                lookahead_line,
                ref_marker,
                drone_marker,
                vel_quiver,
                local_wind_quiver,
                hud_text,
                vx_line,
                vy_line,
                speed_line,
                vel_cursor,
                ax_line,
                ay_line,
                acc_mag_line,
                acc_cursor,
                wx_line,
                wy_line,
                wmag_line,
                west_line,
                wind_cursor,
                soc_line,
                pwr_line,
                batt_cursor,
                *cp_circles,
            ]

        ani = animation.FuncAnimation(
            fig,
            update,
            frames=num_frames,
            init_func=init,
            interval=35,
            blit=True,
            repeat=False,
        )

        plt.show()
        return ani

    except Exception as exc:
        print(f"Simulation encountered an error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    run_simulation()