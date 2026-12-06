"""
2D Drone Racing Simulation using acados Model Predictive Contouring Control (MPCC)
==================================================================================
Features:
  1. Exact 2D racing course with 4 sequential checkpoints (CP1 -> CP4 -> Goal),
     convex polygonal and circular obstacles, and a 12 m x 12 m arena.
  2. Drone2D dynamics with linear + quadratic aerodynamic drag, strict actuator
     acceleration bounds (a_max = 7.2 m/s^2), and speed limits (v_max = 4.8 m/s).
  3. Spatially varying StochasticWindShearField (seed=42) with Ornstein-Uhlenbeck
     gusts and an online aerodynamic wind disturbance observer.
  4. Physics-based 3S LiPo BatteryModel tracking hover + maneuvering + wind-fighting
     rotor power, avionics load, terminal voltage sag, and State of Charge (SoC).
  5. acados-Powered Model Predictive Contouring Control (AcadosMPCCController):
       - Constructs a smooth C^2 arc-length parameterized reference centerline
         p_d(theta) passing cleanly around all convex obstacles and directly
         through all 4 sequential checkpoints to the Goal.
       - Formulates the continuous-time ODE and nonlinear MPCC cost/constraints
         symbolically in CasADi (`AcadosModel`, `AcadosOcp`) and compiles a fast
         C SQP-RTI solver (`AcadosOcpSolver` with HPIPM + Gauss-Newton Hessian).
       - Augments the drone state with virtual progress d(theta)/dt = v_theta
         and jointly optimizes physical thrust u = [ax, ay] and virtual progress
         rate v_theta in [0, v_max] subject to box/norm actuator limits, obstacle
         signed-distance constraints, and gate-phase progress bounds.
  6. Synchronized 2D arena animation (showing the MPCC centerline, virtual progress
     point p_d(theta), and receding-horizon trajectory) and 4-panel live telemetry.
"""

import os
import shutil
import time
import heapq
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation

try:
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
except ImportError as exc:
    raise ImportError(
        "This simulation requires `acados_template` and `casadi`. "
        "Please install acados and its Python interface before running."
    ) from exc


# ==============================================================================
# 1. CONVEX OBSTACLE GEOMETRY (EXACT EUCLIDEAN SIGNED DISTANCE & NORMALS)
# ==============================================================================

class ConvexPolygonObstacle:
    """2D convex polygon obstacle with counter-clockwise vertices."""

    def __init__(self, vertices: np.ndarray, name: str = "Polygon"):
        self.vertices = np.asarray(vertices, dtype=float)
        self.name = name
        self.centroid = np.mean(self.vertices, axis=0)
        n = len(self.vertices)
        self.edges_a = self.vertices
        self.edges_b = np.roll(self.vertices, -1, axis=0)
        edge_vecs = self.edges_b - self.edges_a
        edge_lens = np.linalg.norm(edge_vecs, axis=1, keepdims=True)
        self.edge_dirs = edge_vecs / np.maximum(edge_lens, 1e-12)
        self.edge_lens = edge_lens[:, 0]
        self.outward_normals = np.column_stack([self.edge_dirs[:, 1], -self.edge_dirs[:, 0]])
        for i in range(n):
            if np.dot(self.outward_normals[i], self.edges_a[i] - self.centroid) < 0:
                self.outward_normals[i] *= -1.0

    def closest_point_and_normal(self, pos: np.ndarray):
        """Returns (signed_distance, outward_unit_normal) from pos to polygon boundary."""
        p = np.asarray(pos, dtype=float)
        rel_a = p[None, :] - self.edges_a
        signed_planes = np.sum(rel_a * self.outward_normals, axis=1)

        if np.all(signed_planes <= 0.0):
            idx = int(np.argmax(signed_planes))
            return float(signed_planes[idx]), self.outward_normals[idx].copy()

        best_dist_sq = np.inf
        best_closest = None
        for i in range(len(self.vertices)):
            t = np.clip(np.dot(p - self.edges_a[i], self.edge_dirs[i]), 0.0, self.edge_lens[i])
            cand = self.edges_a[i] + t * self.edge_dirs[i]
            d_sq = float(np.sum((p - cand) ** 2))
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                best_closest = cand

        dist = float(np.sqrt(best_dist_sq))
        diff = p - best_closest
        norm = np.linalg.norm(diff)
        if norm > 1e-9:
            normal = diff / norm
        else:
            idx = int(np.argmax(signed_planes))
            normal = self.outward_normals[idx].copy()
        return dist, normal

    def signed_distance(self, pos: np.ndarray) -> float:
        d, _ = self.closest_point_and_normal(pos)
        return d

    def segment_intersects(self, p0: np.ndarray, p1: np.ndarray, margin: float = 0.0) -> bool:
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            pt = (1.0 - alpha) * p0 + alpha * p1
            if self.signed_distance(pt) <= margin:
                return True
        return False

    def inflated_vertices(self, offset: float) -> np.ndarray:
        dirs = self.vertices - self.centroid[None, :]
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        return self.vertices + offset * (dirs / np.maximum(norms, 1e-6))

    def casadi_signed_distance(self, p_sym: ca.SX) -> ca.SX:
        """
        Smooth CasADi signed-distance approximation to the convex polygon:
          - Inside: max half-space signed distance (<= 0)
          - Outside: exact Euclidean distance to polygon edges/vertices (> 0)
        """
        halfspaces = []
        edge_dists = []
        for i in range(len(self.vertices)):
            a = ca.DM(self.edges_a[i])
            d_dir = ca.DM(self.edge_dirs[i])
            n_out = ca.DM(self.outward_normals[i])
            L = float(self.edge_lens[i])

            hs = ca.dot(p_sym - a, n_out)
            halfspaces.append(hs)

            t_proj = ca.fmin(ca.fmax(ca.dot(p_sym - a, d_dir), 0.0), L)
            closest = a + t_proj * d_dir
            diff = p_sym - closest
            edge_dists.append(ca.sqrt(ca.dot(diff, diff) + 1e-10))

        # Numerically stable shifted log-sum-exp upper bound for interior max halfspace
        h_max = halfspaces[0]
        for h in halfspaces[1:]:
            h_max = ca.fmax(h_max, h)
        alpha_hs = 20.0
        max_hs = h_max + (1.0 / alpha_hs) * ca.log(
            sum(ca.exp(alpha_hs * (h - h_max)) for h in halfspaces)
        )

        # Numerically stable shifted log-sum-exp lower bound for exterior min edge distance
        d_min = edge_dists[0]
        for d in edge_dists[1:]:
            d_min = ca.fmin(d_min, d)
        alpha_ed = 25.0
        ext_dist = d_min - (1.0 / alpha_ed) * ca.log(
            sum(ca.exp(-alpha_ed * (d - d_min)) for d in edge_dists)
        )

        # Smooth blend between interior (max_hs <= 0) and exterior (ext_dist > 0)
        inside_weight = 0.5 * (1.0 - ca.tanh(20.0 * max_hs))
        return inside_weight * max_hs + (1.0 - inside_weight) * ext_dist


class CircleObstacle:
    """2D circular obstacle."""

    def __init__(self, center, radius: float, name: str = "Circle"):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.name = name

    def closest_point_and_normal(self, pos: np.ndarray):
        p = np.asarray(pos, dtype=float)
        diff = p - self.center
        dist_center = float(np.linalg.norm(diff))
        if dist_center > 1e-9:
            normal = diff / dist_center
        else:
            normal = np.array([1.0, 0.0])
        return dist_center - self.radius, normal

    def signed_distance(self, pos: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(pos, dtype=float) - self.center)) - self.radius

    def segment_intersects(self, p0: np.ndarray, p1: np.ndarray, margin: float = 0.0) -> bool:
        seg = p1 - p0
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq < 1e-12:
            return self.signed_distance(p0) <= margin
        t = np.clip(np.dot(self.center - p0, seg) / seg_len_sq, 0.0, 1.0)
        closest = p0 + t * seg
        return self.signed_distance(closest) <= margin

    def inflated_vertices(self, offset: float, num_pts: int = 8) -> np.ndarray:
        angles = np.linspace(0.0, 2.0 * np.pi, num_pts, endpoint=False)
        r = (self.radius + offset) / np.cos(np.pi / num_pts)
        return self.center[None, :] + r * np.column_stack([np.cos(angles), np.sin(angles)])

    def casadi_signed_distance(self, p_sym: ca.SX) -> ca.SX:
        """Exact smooth CasADi signed distance to the circular boundary."""
        diff = p_sym - ca.DM(self.center)
        return ca.sqrt(ca.dot(diff, diff) + 1e-10) - self.radius


def build_race_course():
    """Constructs the standard 12m x 12m drone racing arena, gates, and obstacles."""
    start_pos = np.array([1.0, 1.0], dtype=float)
    checkpoints = [
        np.array([3.2, 6.8], dtype=float),   # CP 1
        np.array([6.5, 9.2], dtype=float),   # CP 2
        np.array([8.5, 5.2], dtype=float),   # CP 3
        np.array([10.5, 7.8], dtype=float),  # CP 4
    ]
    goal_pos = np.array([10.8, 10.5], dtype=float)

    obstacles = [
        ConvexPolygonObstacle(
            np.array([[1.8, 3.2], [3.3, 3.0], [3.6, 4.7], [2.1, 4.9]]),
            name="Gate1 Blocker",
        ),
        CircleObstacle(center=[4.8, 8.2], radius=0.82, name="Upper Vortex"),
        ConvexPolygonObstacle(
            np.array([[6.6, 5.6], [8.1, 5.5], [8.3, 7.1], [6.7, 7.2]]),
            name="Central Core",
        ),
        CircleObstacle(center=[6.2, 3.0], radius=0.85, name="South Pillar"),
        ConvexPolygonObstacle(
            np.array([[8.7, 8.0], [9.9, 8.1], [9.3, 9.4]]),
            name="Goal Guard",
        ),
    ]
    return start_pos, checkpoints, goal_pos, obstacles


# ==============================================================================
# 2. STOCHASTIC WIND SHEAR FIELD & 3S LIPO BATTERY MODEL
# ==============================================================================

class StochasticWindShearField:
    """
    2D spatially varying wind shear field with vertical shear layers,
    cross-wind bands, Ornstein-Uhlenbeck gusts, and turbulence.
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.gust_state = np.zeros(2, dtype=float)
        self.theta_ou = 0.85
        self.sigma_ou = 0.55

    def _spatial_base(self, pos: np.ndarray, t: float) -> np.ndarray:
        x, y = float(pos[0]), float(pos[1])
        wx_shear = 1.45 * np.tanh((y - 5.8) / 2.2) + 0.45 * np.sin(0.65 * y + 0.35 * t)
        wy_shear = 0.95 * np.sin(0.55 * x - 0.8) * np.cos(0.45 * y) + 0.35 * np.cos(0.4 * t)
        return np.array([wx_shear, wy_shear], dtype=float)

    def step_gust(self, dt: float):
        dw = self.rng.normal(0.0, np.sqrt(dt), size=2)
        self.gust_state += -self.theta_ou * self.gust_state * dt + self.sigma_ou * dw
        self.gust_state = np.clip(self.gust_state, -1.6, 1.6)

    def sample(self, pos: np.ndarray, t: float, include_turbulence: bool = True) -> np.ndarray:
        base = self._spatial_base(pos, t)
        turb = self.rng.normal(0.0, 0.14, size=2) if include_turbulence else np.zeros(2)
        return base + self.gust_state + turb

    def sample_grid(self, X: np.ndarray, Y: np.ndarray, t: float):
        wx = 1.45 * np.tanh((Y - 5.8) / 2.2) + 0.45 * np.sin(0.65 * Y + 0.35 * t) + self.gust_state[0]
        wy = 0.95 * np.sin(0.55 * X - 0.8) * np.cos(0.45 * Y) + 0.35 * np.cos(0.4 * t) + self.gust_state[1]
        return wx, wy


class BatteryModel:
    """Physics-based 3S LiPo battery model (450 mAh, 11.1 V nominal)."""

    def __init__(
        self,
        capacity_mah: float = 450.0,
        nominal_voltage: float = 11.1,
        r_internal: float = 0.085,
        drone_mass: float = 0.42,
        avionics_power_w: float = 2.8,
    ):
        self.capacity_coulombs = (capacity_mah / 1000.0) * 3600.0
        self.v_nom = nominal_voltage
        self.r_int = r_internal
        self.mass = drone_mass
        self.g = 9.81
        self.p_avionics = avionics_power_w

        t_hover = self.mass * self.g
        self.k_thrust = 36.0 / (t_hover ** 1.5)

        self.soc = 1.0
        self.voltage = self.open_circuit_voltage(1.0)
        self.current = 0.0
        self.power_w = 0.0
        self.energy_wh = 0.0

    def open_circuit_voltage(self, soc: float) -> float:
        s = float(np.clip(soc, 0.0, 1.0))
        return 9.9 + 1.55 * s + 1.15 * (s ** 3)

    def step(self, accel_cmd: np.ndarray, vel: np.ndarray, dt: float):
        a_horiz = float(np.linalg.norm(accel_cmd))
        total_thrust = self.mass * float(np.hypot(self.g, a_horiz))
        induced_power = self.k_thrust * (total_thrust ** 1.5)
        parasitic_power = 0.25 * float(np.sum(vel ** 2))
        total_power = induced_power + parasitic_power + self.p_avionics

        v_oc = self.open_circuit_voltage(self.soc)
        disc = max(v_oc ** 2 - 4.0 * self.r_int * total_power, 0.25)
        current = (v_oc - np.sqrt(disc)) / (2.0 * self.r_int)
        v_term = max(v_oc - current * self.r_int, 9.0)

        self.current = float(current)
        self.voltage = float(v_term)
        self.power_w = float(v_term * current)
        self.soc = float(np.clip(self.soc - (current * dt) / self.capacity_coulombs, 0.0, 1.0))
        self.energy_wh += (self.power_w * dt) / 3600.0


# ==============================================================================
# 3. 2D QUADCOPTER DYNAMICS WITH VELOCITY & ACCELERATION LIMITS
# ==============================================================================

class Drone2D:
    """2D quadrotor point-mass dynamics with linear + quadratic drag, a_max, and v_max."""

    def __init__(
        self,
        pos: np.ndarray,
        vel: np.ndarray = None,
        v_max: float = 4.8,
        a_max: float = 7.2,
        c_drag_lin: float = 0.28,
        c_drag_quad: float = 0.045,
        radius: float = 0.18,
    ):
        self.pos = np.asarray(pos, dtype=float).copy()
        self.vel = np.zeros(2, dtype=float) if vel is None else np.asarray(vel, dtype=float).copy()
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.c_drag_lin = float(c_drag_lin)
        self.c_drag_quad = float(c_drag_quad)
        self.radius = float(radius)

    def saturate_accel(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        norm = float(np.linalg.norm(u))
        if norm > self.a_max:
            return u * (self.a_max / norm)
        return u.copy()

    def step_single(self, u_cmd: np.ndarray, wind_vec: np.ndarray, dt: float) -> np.ndarray:
        u = self.saturate_accel(u_cmd)
        v_rel = self.vel - wind_vec
        rel_speed = float(np.linalg.norm(v_rel))
        a_drag = -(self.c_drag_lin + self.c_drag_quad * rel_speed) * v_rel
        a_total = u + a_drag

        new_vel = self.vel + dt * a_total
        speed = float(np.linalg.norm(new_vel))
        if speed > self.v_max:
            new_vel = new_vel * (self.v_max / speed)

        realized_accel = (new_vel - self.vel) / dt
        self.vel = new_vel
        self.pos = self.pos + dt * self.vel
        return realized_accel


# ==============================================================================
# 4. ARC-LENGTH PARAMETERIZED C^2 RACING CENTERLINE SPLINE
# ==============================================================================

class ArcLengthCenterlineSpline:
    """
    Constructs a smooth, collision-free C^2 reference centerline p_d(theta)
    parameterized by cumulative arc length theta in [0, L], and provides both
    NumPy evaluation and symbolic CasADi natural cubic B-spline interpolation
    for acados code generation.
    """

    def __init__(
        self,
        start_pos: np.ndarray,
        checkpoints: list,
        goal_pos: np.ndarray,
        obstacles: list,
        drone_radius: float = 0.18,
    ):
        self.start_pos = np.asarray(start_pos, dtype=float)
        self.checkpoints = [np.asarray(cp, dtype=float) for cp in checkpoints]
        self.goal_pos = np.asarray(goal_pos, dtype=float)
        self.obstacles = obstacles
        self.drone_radius = float(drone_radius)

        self._vis_nodes = self._build_visibility_nodes(inflation=self.drone_radius + 0.36)
        self._vis_adj = self._build_visibility_edges(self._vis_nodes, clearance=self.drone_radius + 0.24)

        self.control_pts, self.gate_theta = self._build_smooth_control_points()
        self.theta_grid, self.pos_grid, self.tan_grid, self.norm_grid = self._reparameterize_by_arc_length(num_samples=800)
        self.total_length = float(self.theta_grid[-1])

        # Precompute natural cubic spline coefficients over a knot grid for CasADi
        self._casadi_knots, self._casadi_coeffs_x, self._casadi_coeffs_y = self._fit_natural_cubic_spline(num_knots=65)

    def _segment_clear(self, p0: np.ndarray, p1: np.ndarray, clearance: float) -> bool:
        if (
            min(p0[0], p1[0]) < clearance
            or max(p0[0], p1[0]) > 12.0 - clearance
            or min(p0[1], p1[1]) < clearance
            or max(p0[1], p1[1]) > 12.0 - clearance
        ):
            return False
        for obs in self.obstacles:
            if obs.segment_intersects(p0, p1, margin=clearance):
                return False
        return True

    def _build_visibility_nodes(self, inflation: float) -> np.ndarray:
        nodes = []
        for obs in self.obstacles:
            for v in obs.inflated_vertices(inflation):
                if 0.35 <= v[0] <= 11.65 and 0.35 <= v[1] <= 11.65:
                    if all(o.signed_distance(v) >= self.drone_radius + 0.20 for o in self.obstacles):
                        nodes.append(v)
        return np.array(nodes, dtype=float) if nodes else np.zeros((0, 2), dtype=float)

    def _build_visibility_edges(self, nodes: np.ndarray, clearance: float):
        m = len(nodes)
        adj = {i: [] for i in range(m)}
        for i in range(m):
            for j in range(i + 1, m):
                if self._segment_clear(nodes[i], nodes[j], clearance):
                    d = float(np.linalg.norm(nodes[i] - nodes[j]))
                    adj[i].append((j, d))
                    adj[j].append((i, d))
        return adj

    def _shortest_path_between(self, p_start: np.ndarray, p_end: np.ndarray) -> list:
        clearance = self.drone_radius + 0.22
        if self._segment_clear(p_start, p_end, clearance):
            return [p_start.copy(), p_end.copy()]

        m = len(self._vis_nodes)
        start_id, goal_id = m, m + 1
        adj = {i: list(self._vis_adj[i]) for i in range(m)}
        adj[start_id] = []
        adj[goal_id] = []

        for i in range(m):
            if self._segment_clear(p_start, self._vis_nodes[i], clearance):
                adj[start_id].append((i, float(np.linalg.norm(p_start - self._vis_nodes[i]))))
            if self._segment_clear(self._vis_nodes[i], p_end, clearance):
                adj[i].append((goal_id, float(np.linalg.norm(self._vis_nodes[i] - p_end))))

        dist = {i: np.inf for i in range(m + 2)}
        parent = {i: None for i in range(m + 2)}
        dist[start_id] = 0.0
        pq = [(0.0, start_id)]

        while pq:
            d_curr, u = heapq.heappop(pq)
            if u == goal_id:
                break
            if d_curr > dist[u]:
                continue
            for v, w in adj[u]:
                nd = d_curr + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if parent[goal_id] is None:
            return [p_start.copy(), p_end.copy()]

        path = []
        curr = goal_id
        while curr is not None:
            if curr == start_id:
                path.append(p_start.copy())
            elif curr == goal_id:
                path.append(p_end.copy())
            else:
                path.append(self._vis_nodes[curr].copy())
            curr = parent[curr]
        path.reverse()
        return path

    def _build_smooth_control_points(self):
        """Builds collision-free polyline through all gates and tracks gate indices."""
        waypoints = [self.start_pos] + self.checkpoints + [self.goal_pos]
        poly = [waypoints[0].copy()]
        gate_indices = []

        for leg in range(len(waypoints) - 1):
            seg = self._shortest_path_between(waypoints[leg], waypoints[leg + 1])
            for pt in seg[1:]:
                if float(np.linalg.norm(pt - poly[-1])) > 1e-4:
                    poly.append(pt)
            gate_indices.append(len(poly) - 1)

        return np.array(poly, dtype=float), gate_indices

    def _reparameterize_by_arc_length(self, num_samples: int = 800):
        """
        Fits a smooth centripetal Hermite spline through control_pts and resamples
        it uniformly in true Euclidean arc length theta in [0, L].
        """
        pts = self.control_pts
        K = len(pts)

        tangents = np.zeros_like(pts)
        for i in range(K):
            if i == 0:
                tangents[i] = pts[1] - pts[0]
            elif i == K - 1:
                tangents[i] = pts[-1] - pts[-2]
            else:
                v_in = pts[i] - pts[i - 1]
                v_out = pts[i + 1] - pts[i]
                d_in = v_in / max(np.linalg.norm(v_in), 1e-6)
                d_out = v_out / max(np.linalg.norm(v_out), 1e-6)
                scale = 0.55 * min(np.linalg.norm(v_in), np.linalg.norm(v_out))
                avg_dir = d_in + d_out
                if np.linalg.norm(avg_dir) > 1e-5:
                    avg_dir /= np.linalg.norm(avg_dir)
                else:
                    avg_dir = d_out
                tangents[i] = scale * avg_dir

        dense_pts = []
        gate_dense_idx = []
        sub_steps = 90
        for seg_i in range(K - 1):
            p0, p1 = pts[seg_i], pts[seg_i + 1]
            m0, m1 = tangents[seg_i], tangents[seg_i + 1]
            s_vals = np.linspace(0.0, 1.0, sub_steps, endpoint=(seg_i == K - 2))
            for s in s_vals:
                h00 = 2 * s**3 - 3 * s**2 + 1
                h10 = s**3 - 2 * s**2 + s
                h01 = -2 * s**3 + 3 * s**2
                h11 = s**3 - s**2
                pt = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
                dense_pts.append(pt)
            if (seg_i + 1) in self.gate_theta:
                gate_dense_idx.append(len(dense_pts) - 1)

        dense_pts = np.array(dense_pts, dtype=float)
        seg_dists = np.linalg.norm(np.diff(dense_pts, axis=0), axis=1)
        cum_arc = np.concatenate([[0.0], np.cumsum(seg_dists)])
        total_L = float(cum_arc[-1])

        self.gate_arc_lengths = [float(cum_arc[idx]) for idx in gate_dense_idx]

        theta_grid = np.linspace(0.0, total_L, num_samples)
        px = np.interp(theta_grid, cum_arc, dense_pts[:, 0])
        py = np.interp(theta_grid, cum_arc, dense_pts[:, 1])
        pos_grid = np.column_stack([px, py])

        dpos = np.gradient(pos_grid, theta_grid, axis=0)
        norms = np.linalg.norm(dpos, axis=1, keepdims=True)
        tan_grid = dpos / np.maximum(norms, 1e-8)
        norm_grid = np.column_stack([-tan_grid[:, 1], tan_grid[:, 0]])

        return theta_grid, pos_grid, tan_grid, norm_grid

    def _fit_natural_cubic_spline(self, num_knots: int = 160):
        """
        Computes C^2 natural cubic spline polynomial coefficients on uniform knots
        so CasADi / acados can evaluate smooth derivatives dp_d/dtheta and
        d^2 p_d / dtheta^2 analytically during SQP-RTI linearization.
        """
        knots = np.linspace(0.0, self.total_length, num_knots)
        h = knots[1] - knots[0]
        yx = np.interp(knots, self.theta_grid, self.pos_grid[:, 0])
        yy = np.interp(knots, self.theta_grid, self.pos_grid[:, 1])

        def solve_1d_coeffs(y):
            n = len(y) - 1
            A = np.zeros((n + 1, n + 1), dtype=float)
            rhs = np.zeros(n + 1, dtype=float)
            A[0, 0] = 1.0
            A[n, n] = 1.0
            for i in range(1, n):
                A[i, i - 1] = h
                A[i, i] = 4.0 * h
                A[i, i + 1] = h
                rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h - (y[i] - y[i - 1]) / h)
            c = np.linalg.solve(A, rhs)
            b = np.zeros(n, dtype=float)
            d = np.zeros(n, dtype=float)
            for i in range(n):
                b[i] = (y[i + 1] - y[i]) / h - (h / 3.0) * (2.0 * c[i] + c[i + 1])
                d[i] = (c[i + 1] - c[i]) / (3.0 * h)
            # Each row i stores [a_i, b_i, c_i, d_i] for s = theta - knots[i]
            return np.column_stack([y[:-1], b, c[:-1], d])

        return knots, solve_1d_coeffs(yx), solve_1d_coeffs(yy)

    def eval_casadi_point_tangent_normal(self, theta_sym: ca.SX):
        """
        Constructs an exact C^2-differentiable CasADi symbolic expression for
        (p_d(theta), t(theta), n(theta)) using a balanced binary tree over the
        natural cubic spline segments (which already match in C^0, C^1, and C^2
        across every knot). This keeps the generated C code compact and fast.
        """
        knots = self._casadi_knots
        cx = self._casadi_coeffs_x
        cy = self._casadi_coeffs_y
        n_seg = len(knots) - 1

        th_clamped = ca.fmin(ca.fmax(theta_sym, 0.0), float(self.total_length))

        def eval_segment(i: int) -> ca.SX:
            t0 = float(knots[i])
            s = th_clamped - t0
            ax, bx, cx_i, dx = cx[i]
            ay, by, cy_i, dy = cy[i]
            px_i = ax + s * (bx + s * (cx_i + s * dx))
            py_i = ay + s * (by + s * (cy_i + s * dy))
            dpx_i = bx + s * (2.0 * cx_i + s * (3.0 * dx))
            dpy_i = by + s * (2.0 * cy_i + s * (3.0 * dy))
            return ca.vertcat(px_i, py_i, dpx_i, dpy_i)

        def build_tree(lo: int, hi: int) -> ca.SX:
            if lo == hi:
                return eval_segment(lo)
            mid = (lo + hi) // 2
            return ca.if_else(
                th_clamped < float(knots[mid + 1]),
                build_tree(lo, mid),
                build_tree(mid + 1, hi),
            )

        vals = build_tree(0, n_seg - 1)
        px_val, py_val, dpx_val, dpy_val = vals[0], vals[1], vals[2], vals[3]

        t_norm = ca.sqrt(dpx_val ** 2 + dpy_val ** 2 + 1e-8)
        tx = dpx_val / t_norm
        ty = dpy_val / t_norm
        nx = -ty
        ny = tx

        p_d = ca.vertcat(px_val, py_val)
        t_vec = ca.vertcat(tx, ty)
        n_vec = ca.vertcat(nx, ny)
        return p_d, t_vec, n_vec

    def eval_point_tangent_normal(self, theta: float):
        """Evaluates (p_d(theta), t(theta), n(theta)) at arc-length theta in NumPy."""
        th = float(np.clip(theta, 0.0, self.total_length))
        px = float(np.interp(th, self.theta_grid, self.pos_grid[:, 0]))
        py = float(np.interp(th, self.theta_grid, self.pos_grid[:, 1]))
        tx = float(np.interp(th, self.theta_grid, self.tan_grid[:, 0]))
        ty = float(np.interp(th, self.theta_grid, self.tan_grid[:, 1]))
        t_vec = np.array([tx, ty], dtype=float)
        t_norm = float(np.linalg.norm(t_vec))
        if t_norm > 1e-8:
            t_vec /= t_norm
        n_vec = np.array([-t_vec[1], t_vec[0]], dtype=float)
        return np.array([px, py], dtype=float), t_vec, n_vec

    def project_onto_centerline(self, pos: np.ndarray, theta_hint: float, window: float = 2.5) -> float:
        """Finds the nearest arc-length theta on the centerline near theta_hint."""
        lo = max(0.0, theta_hint - 0.8)
        hi = min(self.total_length, theta_hint + window)
        mask = (self.theta_grid >= lo) & (self.theta_grid <= hi)
        if not np.any(mask):
            return float(np.clip(theta_hint, 0.0, self.total_length))
        cand_thetas = self.theta_grid[mask]
        cand_pts = self.pos_grid[mask]
        dists_sq = np.sum((cand_pts - pos[None, :]) ** 2, axis=1)
        return float(cand_thetas[int(np.argmin(dists_sq))])


# ==============================================================================
# 5. ACADOS MODEL PREDICTIVE CONTOURING CONTROL (MPCC) SOLVER + CBF FILTER
# ==============================================================================

class AcadosMPCCController:
    """
    Real-Time Nonlinear Model Predictive Contouring Control (MPCC) powered by `acados`.

    Architecture:
      - Symbolic Continuous-Time Model (`AcadosModel` in CasADi):
          State   x = [px, py, vx, vy, theta]^T  in R^5
          Control u = [ax, ay, v_theta]^T        in R^3
          Params  p = [wx_est, wy_est, theta_cap, goal_x, goal_y, is_final_leg]^T in R^6
          ODE:
            d(px)/dt    = vx
            d(py)/dt    = vy
            d(vx)/dt    = ax - (c1 + c2 * ||v - w_est||) * (vx - wx_est)
            d(vy)/dt    = ay - (c1 + c2 * ||v - w_est||) * (vy - wy_est)
            d(theta)/dt = v_theta

      - Nonlinear Least-Squares Cost (`NONLINEAR_LS` with Gauss-Newton Hessian):
          Stage residual y(x, u, p):
            [ e_c(p, theta),
              e_l(p, theta),
              v_theta - v_theta_ref,
              ax,
              ay,
              max(0, theta - theta_cap) ]
          Terminal residual y_e(x, p):
            [ e_c(p, theta),
              e_l(p, theta),
              theta - total_length,
              max(0, theta - theta_cap),
              is_final_leg * vx,
              is_final_leg * vy ]

      - Nonlinear Path & Actuator Constraints (`h(x, u)`):
          1. Actuator thrust norm bound: ||[ax, ay]||^2 <= a_max^2
          2. Speed limit bound:          ||[vx, vy]||^2 <= v_max^2
          3. Arena wall clearance:       margin <= px <= 12 - margin, margin <= py <= 12 - margin
          4. Convex obstacle signed-distance barriers (softened with L2/L1 slack variables
             for guaranteed SQP-RTI recursive feasibility under wind gusts).

      - Solver Configuration (`AcadosOcp`):
          - Integrator: `ERK` (4-stage RK4) over dt = 0.05 s, horizon N = 24
          - NLP Solver: `SQP_RTI` (Real-Time Iteration) with `PARTIAL_CONDENSING_HPIPM`
    """

    def __init__(
        self,
        centerline: ArcLengthCenterlineSpline,
        obstacles: list,
        checkpoints: list,
        goal_pos: np.ndarray,
        dt: float = 0.05,
        horizon: int = 24,
        rti_iters: int = 2,
        v_max: float = 4.8,
        a_max: float = 7.2,
        c_drag_lin: float = 0.28,
        c_drag_quad: float = 0.045,
        drone_radius: float = 0.18,
    ):
        self.path = centerline
        self.obstacles = obstacles
        self.checkpoints = [np.asarray(cp, dtype=float) for cp in checkpoints]
        self.goal_pos = np.asarray(goal_pos, dtype=float)
        self.dt = float(dt)
        self.N = int(horizon)
        self.rti_iters = int(rti_iters)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.c_drag_lin = float(c_drag_lin)
        self.c_drag_quad = float(c_drag_quad)
        self.drone_radius = float(drone_radius)

        # MPCC tuning parameters
        self.q_c = 18.0
        self.q_l = 42.0
        self.q_c_term = 36.0
        self.q_l_term = 65.0
        self.v_theta_ref = 5.4     # Reference progress speed for NONLINEAR_LS progress drive
        self.w_vtheta = 2.6        # Tracks high virtual progress rate v_theta -> v_theta_ref
        self.w_theta_term = 3.2    # Terminal progress pull toward total track length L
        self.r_accel = 0.045
        self.obs_margin = self.drone_radius + 0.30

        # Build & compile the C acados OCP solver in an isolated temporary directory
        self._build_dir = tempfile.mkdtemp(prefix="acados_drone_mpcc_")
        self.ocp_solver = self._build_acados_solver()

        # Virtual progress state theta_0 and warm-start trajectory buffers
        self.theta_curr = 0.0
        self.U_aug = np.zeros((self.N, 3), dtype=float)
        self.U_aug[:, 2] = 3.2
        self.X_nom = np.zeros((self.N + 1, 5), dtype=float)

        # Telemetry diagnostics
        self.last_ec = 0.0
        self.last_el = 0.0
        self.last_vtheta = 0.0
        self.last_status = 0

    def _build_acados_solver(self) -> AcadosOcpSolver:
        """Defines the CasADi model and compiles the acados SQP-RTI OCP solver."""
        model = AcadosModel()
        model.name = "drone_2d_mpcc"

        # 1. Symbolic States (5-D) & Controls (3-D)
        px = ca.SX.sym("px")
        py = ca.SX.sym("py")
        vx = ca.SX.sym("vx")
        vy = ca.SX.sym("vy")
        theta = ca.SX.sym("theta")
        x = ca.vertcat(px, py, vx, vy, theta)

        ax = ca.SX.sym("ax")
        ay = ca.SX.sym("ay")
        v_theta = ca.SX.sym("v_theta")
        u = ca.vertcat(ax, ay, v_theta)

        xdot = ca.SX.sym("xdot", 5)

        # 2. Online Runtime Parameters (6-D):
        #    [wx_est, wy_est, theta_cap, goal_x, goal_y, is_final_leg]
        wx_est = ca.SX.sym("wx_est")
        wy_est = ca.SX.sym("wy_est")
        theta_cap = ca.SX.sym("theta_cap")
        goal_x = ca.SX.sym("goal_x")
        goal_y = ca.SX.sym("goal_y")
        is_final_leg = ca.SX.sym("is_final_leg")
        p_param = ca.vertcat(wx_est, wy_est, theta_cap, goal_x, goal_y, is_final_leg)

        # 3. Continuous-Time Drag-Coupled Drone + Virtual Progress ODE
        v_rel_x = vx - wx_est
        v_rel_y = vy - wy_est
        rel_speed = ca.sqrt(v_rel_x ** 2 + v_rel_y ** 2 + 1e-8)
        drag_coeff = self.c_drag_lin + self.c_drag_quad * rel_speed

        f_expl = ca.vertcat(
            vx,
            vy,
            ax - drag_coeff * v_rel_x,
            ay - drag_coeff * v_rel_y,
            v_theta,
        )
        model.f_expl_expr = f_expl
        model.f_impl_expr = xdot - f_expl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.p = p_param

        # 4. Symbolic MPCC Contouring & Lag Error Residuals
        p_pos = ca.vertcat(px, py)
        p_d, t_vec, n_vec = self.path.eval_casadi_point_tangent_normal(theta)
        err = p_pos - p_d
        e_c = ca.dot(n_vec, err)
        e_l = -ca.dot(t_vec, err)

        # Smooth gate-phase ceiling residual (prevents virtual theta skipping uncaptured gates)
        theta_over = ca.fmax(theta - theta_cap, 0.0)

        # Stage residual y (6-D): [e_c, e_l, v_theta, ax, ay, theta_over]
        model.cost_y_expr = ca.vertcat(e_c, e_l, v_theta, ax, ay, theta_over)

        # Terminal residual y_e (6-D): [e_c, e_l, theta, theta_over, is_final_leg*vx, is_final_leg*vy]
        model.cost_y_expr_e = ca.vertcat(
            e_c,
            e_l,
            theta,
            theta_over,
            is_final_leg * vx,
            is_final_leg * vy,
        )

        # 5. Nonlinear Constraints h(x, u):
        #    - Thrust circle:    ax^2 + ay^2 <= a_max^2
        #    - Velocity circle:  vx^2 + vy^2 <= v_max^2
        #    - Obstacle SDFs:    signed_dist(p) >= obs_margin (softened via slack)
        obs_sdfs = [obs.casadi_signed_distance(p_pos) for obs in self.obstacles]
        h_expr = ca.vertcat(
            ax ** 2 + ay ** 2,
            vx ** 2 + vy ** 2,
            *obs_sdfs,
        )
        model.con_h_expr = h_expr

        # Terminal obstacle SDF constraints h_e(x)
        model.con_h_expr_e = ca.vertcat(*obs_sdfs)

        # 6. Configure Optimal Control Problem (AcadosOcp)
        ocp = AcadosOcp()
        ocp.model = model
        ocp.code_export_directory = os.path.join(self._build_dir, "c_generated_code")

        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.N * self.dt

        # Cost setup: NONLINEAR_LS with Gauss-Newton Hessian
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"

        ocp.cost.W = np.diag([
            self.q_c,
            self.q_l,
            self.w_vtheta,
            self.r_accel,
            self.r_accel,
            260.0,
        ])
        ocp.cost.W_e = np.diag([
            self.q_c_term,
            self.q_l_term,
            self.w_theta_term,
            260.0,
            2.2,
            2.2,
        ])

        ocp.cost.yref = np.array([0.0, 0.0, self.v_theta_ref, 0.0, 0.0, 0.0], dtype=float)
        ocp.cost.yref_e = np.array([0.0, 0.0, self.path.total_length, 0.0, 0.0, 0.0], dtype=float)

        # Default parameter values
        ocp.parameter_values = np.array(
            [0.0, 0.0, self.path.total_length, self.goal_pos[0], self.goal_pos[1], 0.0],
            dtype=float,
        )

        # Box constraints on controls u = [ax, ay, v_theta]
        ocp.constraints.lbu = np.array([-self.a_max, -self.a_max, 0.0], dtype=float)
        ocp.constraints.ubu = np.array([self.a_max, self.a_max, self.v_max], dtype=float)
        ocp.constraints.idxbu = np.array([0, 1, 2], dtype=int)

        # Box constraints on states x = [px, py, vx, vy, theta] (arena walls + arc-length domain)
        wall_margin = self.drone_radius + 0.16
        ocp.constraints.lbx = np.array(
            [wall_margin, wall_margin, -self.v_max, -self.v_max, 0.0], dtype=float
        )
        ocp.constraints.ubx = np.array(
            [12.0 - wall_margin, 12.0 - wall_margin, self.v_max, self.v_max, self.path.total_length],
            dtype=float,
        )
        ocp.constraints.idxbx = np.array([0, 1, 2, 3, 4], dtype=int)

        # Terminal state box constraints
        ocp.constraints.lbx_e = ocp.constraints.lbx.copy()
        ocp.constraints.ubx_e = ocp.constraints.ubx.copy()
        ocp.constraints.idxbx_e = ocp.constraints.idxbx.copy()

        # Nonlinear path constraints h(x, u) bounds
        n_obs = len(self.obstacles)
        ocp.constraints.lh = np.array(
            [-1e6, -1e6] + [self.obs_margin] * n_obs, dtype=float
        )
        ocp.constraints.uh = np.array(
            [self.a_max ** 2, self.v_max ** 2] + [1e6] * n_obs, dtype=float
        )

        # Terminal nonlinear obstacle bounds
        ocp.constraints.lh_e = np.array([self.obs_margin] * n_obs, dtype=float)
        ocp.constraints.uh_e = np.array([1e6] * n_obs, dtype=float)

        # Soften velocity-circle and obstacle SDF constraints with L1/L2 slacks
        # Indices in h(x, u): 1 (speed bound), 2..(2+n_obs-1) (obstacle clearances)
        soft_idx = np.arange(1, 2 + n_obs, dtype=int)
        ocp.constraints.idxsh = soft_idx
        ocp.cost.zl = np.array([80.0] + [420.0] * n_obs, dtype=float)
        ocp.cost.zu = np.array([80.0] + [420.0] * n_obs, dtype=float)
        ocp.cost.Zl = np.array([150.0] + [950.0] * n_obs, dtype=float)
        ocp.cost.Zu = np.array([150.0] + [950.0] * n_obs, dtype=float)

        # Soften terminal obstacle constraints
        ocp.constraints.idxsh_e = np.arange(0, n_obs, dtype=int)
        ocp.cost.zl_e = np.full(n_obs, 420.0, dtype=float)
        ocp.cost.zu_e = np.full(n_obs, 420.0, dtype=float)
        ocp.cost.Zl_e = np.full(n_obs, 950.0, dtype=float)
        ocp.cost.Zu_e = np.full(n_obs, 950.0, dtype=float)

        # Initial condition placeholder (updated every control cycle)
        ocp.constraints.x0 = np.array(
            [self.path.start_pos[0], self.path.start_pos[1], 0.0, 0.0, 0.0], dtype=float
        )

        # Solver options: ERK integrator + SQP_RTI + PARTIAL_CONDENSING_HPIPM
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.sim_method_num_stages = 4
        ocp.solver_options.sim_method_num_steps = 1
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.qp_solver_cond_N = max(4, self.N // 3)
        ocp.solver_options.qp_solver_iter_max = 40
        ocp.solver_options.nlp_solver_max_iter = 1
        ocp.solver_options.print_level = 0

        solver = AcadosOcpSolver(ocp, json_file="acados_ocp_drone_mpcc.json", verbose=False)
        return solver

    def cleanup(self):
        """Removes temporary compiled C code directory when simulation exits."""
        if hasattr(self, "_build_dir") and os.path.isdir(self._build_dir):
            shutil.rmtree(self._build_dir, ignore_errors=True)

    def _clamp_u_aug(self, u_aug: np.ndarray) -> np.ndarray:
        u_out = u_aug.copy()
        a_norm = float(np.linalg.norm(u_out[:2]))
        if a_norm > self.a_max:
            u_out[:2] *= (self.a_max / a_norm)
        u_out[2] = float(np.clip(u_out[2], 0.0, self.v_max))
        return u_out

    def _dynamics_step_np(self, x: np.ndarray, u: np.ndarray, w_hat: np.ndarray) -> np.ndarray:
        """Fallback/warm-start NumPy integration step matching Drone2D."""
        p = x[:2]
        v = x[2:4]
        theta = x[4]
        u_sat = self._clamp_u_aug(u)
        v_rel = v - w_hat
        rel_spd = float(np.linalg.norm(v_rel))
        a_drag = -(self.c_drag_lin + self.c_drag_quad * rel_spd) * v_rel
        v_next = v + self.dt * (u_sat[:2] + a_drag)
        spd = float(np.linalg.norm(v_next))
        if spd > self.v_max:
            v_next = v_next * (self.v_max / spd)
        p_next = p + self.dt * v_next
        theta_next = float(np.clip(theta + self.dt * u_sat[2], 0.0, self.path.total_length))
        return np.array([p_next[0], p_next[1], v_next[0], v_next[1], theta_next], dtype=float)

    def compute_control(self, pos: np.ndarray, vel: np.ndarray, cp_idx: int, w_hat: np.ndarray):
        """
        Updates acados initial state, runtime parameters, and warm-start guesses,
        executes SQP-RTI iterations, and returns:
          (u_safe_accel, virtual_ref_point, contouring_err, lag_err)
        """
        # 1. Synchronize virtual arc-length theta_0 with projected physical progress
        proj_theta = self.path.project_onto_centerline(pos, self.theta_curr, window=2.2)
        self.theta_curr = 0.65 * proj_theta + 0.35 * max(self.theta_curr, proj_theta)

        # 2. Gate-phase cap prevents virtual progress theta from racing past an uncaptured gate
        is_final_leg = 0.0
        if cp_idx < len(self.path.gate_arc_lengths):
            theta_cap = self.path.gate_arc_lengths[cp_idx] + 0.25
        else:
            theta_cap = self.path.total_length
            is_final_leg = 1.0

        x0 = np.array([pos[0], pos[1], vel[0], vel[1], self.theta_curr], dtype=float)

        # 3. Shift previous horizon solution to warm-start acados SQP-RTI
        U_guess = np.vstack([self.U_aug[1:], self.U_aug[-1:]])
        X_guess = np.zeros((self.N + 1, 5), dtype=float)
        X_guess[0] = x0
        for k in range(self.N):
            X_guess[k + 1] = self._dynamics_step_np(X_guess[k], U_guess[k], w_hat)

        # 4. Set initial state bounds (stage 0), warm starts, and runtime parameters
        self.ocp_solver.set(0, "lbx", x0)
        self.ocp_solver.set(0, "ubx", x0)

        p_vec = np.array(
            [w_hat[0], w_hat[1], theta_cap, self.goal_pos[0], self.goal_pos[1], is_final_leg],
            dtype=float,
        )

        for k in range(self.N):
            self.ocp_solver.set(k, "x", X_guess[k])
            self.ocp_solver.set(k, "u", U_guess[k])
            self.ocp_solver.set(k, "p", p_vec)
        self.ocp_solver.set(self.N, "x", X_guess[self.N])
        self.ocp_solver.set(self.N, "p", p_vec)

        # 5. Execute acados SQP-RTI iterations
        status = 0
        for _ in range(self.rti_iters):
            status = self.ocp_solver.solve()

        self.last_status = int(status)

        # 6. Extract optimal predicted trajectory and first control u_0^*
        X_opt = np.zeros((self.N + 1, 5), dtype=float)
        U_opt = np.zeros((self.N, 3), dtype=float)
        for k in range(self.N):
            X_opt[k] = self.ocp_solver.get(k, "x")
            U_opt[k] = self._clamp_u_aug(self.ocp_solver.get(k, "u"))
        X_opt[self.N] = self.ocp_solver.get(self.N, "x")

        # Fallback if QP subproblem reported an unexpected numerical issue
        if status not in (0, 2):
            U_opt = U_guess
            X_opt = X_guess

        self.U_aug = U_opt
        self.X_nom = X_opt
        self.last_vtheta = float(U_opt[0, 2])
        self.theta_curr = float(
            np.clip(self.theta_curr + self.dt * U_opt[0, 2], 0.0, self.path.total_length)
        )

        # 7. Compute instantaneous contouring & lag error metrics for telemetry
        p_d0, t0, n0 = self.path.eval_point_tangent_normal(x0[4])
        err0 = pos - p_d0
        self.last_ec = float(np.dot(n0, err0))
        self.last_el = -float(np.dot(t0, err0))

        u_safe = self.apply_cbf_safety_filter(pos, vel, U_opt[0, :2], w_hat)
        return u_safe, p_d0, self.last_ec, self.last_el

    def apply_cbf_safety_filter(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        u_nom: np.ndarray,
        w_hat: np.ndarray,
        k1: float = 7.5,
        k2: float = 9.5,
    ) -> np.ndarray:
        """High-order exponential Control Barrier Function (CBF) safety projection."""
        u_safe = u_nom.copy()
        v_rel = vel - w_hat
        a_drag = -(self.c_drag_lin + self.c_drag_quad * np.linalg.norm(v_rel)) * v_rel

        constraints = []
        for obs in self.obstacles:
            s_dist, normal = obs.closest_point_and_normal(pos)
            h = s_dist - self.drone_radius
            if h <= 0.52:
                constraints.append((h, normal))

        wall_list = [
            (pos[0] - self.drone_radius, np.array([1.0, 0.0])),
            (12.0 - pos[0] - self.drone_radius, np.array([-1.0, 0.0])),
            (pos[1] - self.drone_radius, np.array([0.0, 1.0])),
            (12.0 - pos[1] - self.drone_radius, np.array([0.0, -1.0])),
        ]
        for h_w, n_w in wall_list:
            if h_w <= 0.45:
                constraints.append((h_w, n_w))

        for _ in range(3):
            for h, n in constraints:
                h_dot = float(np.dot(n, vel))
                rhs = -float(np.dot(n, a_drag)) - (k1 + k2) * h_dot - (k1 * k2) * h
                lhs = float(np.dot(n, u_safe))
                if lhs < rhs:
                    u_safe = u_safe + (rhs - lhs) * n

        norm = float(np.linalg.norm(u_safe))
        if norm > self.a_max:
            u_safe = u_safe * (self.a_max / norm)
        return u_safe


# ==============================================================================
# 6. GEOMETRY HELPERS & SIMULATION EXECUTION WITH 4-PANEL LIVE TELEMETRY
# ==============================================================================

def segment_point_distance(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> float:
    seg = p1 - p0
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-12:
        return float(np.linalg.norm(target - p0))
    t = np.clip(np.dot(target - p0, seg) / seg_len_sq, 0.0, 1.0)
    proj = p0 + t * seg
    return float(np.linalg.norm(target - proj))


def run_simulation():
    dt = 0.05
    max_steps = 500  # 25.0 s race budget
    checkpoint_radius = 0.48
    goal_radius = 0.50

    start_pos, checkpoints, goal_pos, obstacles = build_race_course()
    drone = Drone2D(pos=start_pos, v_max=4.8, a_max=7.2, radius=0.18)
    wind_field = StochasticWindShearField(seed=42)
    battery = BatteryModel(capacity_mah=450.0, nominal_voltage=11.1, drone_mass=0.42)

    centerline = ArcLengthCenterlineSpline(
        start_pos=start_pos,
        checkpoints=checkpoints,
        goal_pos=goal_pos,
        obstacles=obstacles,
        drone_radius=drone.radius,
    )

    print("Compiling acados SQP-RTI solver for 2D Drone MPCC...")
    t_compile0 = time.perf_counter()
    controller = AcadosMPCCController(
        centerline=centerline,
        obstacles=obstacles,
        checkpoints=checkpoints,
        goal_pos=goal_pos,
        dt=dt,
        horizon=24,
        rti_iters=2,
        v_max=drone.v_max,
        a_max=drone.a_max,
        c_drag_lin=drone.c_drag_lin,
        c_drag_quad=drone.c_drag_quad,
        drone_radius=drone.radius,
    )
    print(f"acados solver compiled in {(time.perf_counter() - t_compile0):.2f} s.")

    # ------------------------------------------------------------------
    # Matplotlib Figure Layout: 2D Arena (Left) + 4 Telemetry Panels (Right)
    # ------------------------------------------------------------------
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15.5, 9.0), dpi=100)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.28, 1.0], hspace=0.38, wspace=0.22)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_vel = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, 1], sharex=ax_vel)
    ax_wind = fig.add_subplot(gs[2, 1], sharex=ax_vel)
    ax_bat = fig.add_subplot(gs[3, 1], sharex=ax_vel)

    ax_map.set_xlim(0.0, 12.0)
    ax_map.set_ylim(0.0, 12.0)
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("X Position (m)", fontsize=10, fontweight="bold")
    ax_map.set_ylabel("Y Position (m)", fontsize=10, fontweight="bold")
    ax_map.set_title("2D Drone Racing — acados MPCC (SQP-RTI)", fontsize=11.4, fontweight="bold")

    # Wind shear quiver background
    gx = np.linspace(0.6, 11.4, 15)
    gy = np.linspace(0.6, 11.4, 15)
    GX, GY = np.meshgrid(gx, gy)
    WX0, WY0 = wind_field.sample_grid(GX, GY, 0.0)
    WMAG0 = np.hypot(WX0, WY0)
    quiver = ax_map.quiver(
        GX, GY, WX0, WY0, WMAG0,
        cmap="cool", alpha=0.45, scale=28.0, width=0.0035, clim=(0.0, 3.5), zorder=1
    )
    cbar = fig.colorbar(quiver, ax=ax_map, fraction=0.036, pad=0.02)
    cbar.set_label("Local Wind Speed (m/s)", fontsize=8.5)

    # Obstacles & safety margins
    for idx_o, obs in enumerate(obstacles):
        lbl = "Convex Obstacles" if idx_o == 0 else None
        if isinstance(obs, ConvexPolygonObstacle):
            ax_map.add_patch(
                patches.Polygon(
                    obs.vertices, closed=True, facecolor="#3b4252", edgecolor="#1e222a",
                    linewidth=1.6, alpha=0.90, label=lbl, zorder=4
                )
            )
            ax_map.add_patch(
                patches.Polygon(
                    obs.inflated_vertices(drone.radius + 0.14),
                    closed=True, fill=False, edgecolor="#bf616a", linestyle=":", linewidth=1.0, alpha=0.65, zorder=3
                )
            )
        elif isinstance(obs, CircleObstacle):
            ax_map.add_patch(
                patches.Circle(
                    obs.center, obs.radius, facecolor="#3b4252", edgecolor="#1e222a",
                    linewidth=1.6, alpha=0.90, label=lbl, zorder=4
                )
            )
            ax_map.add_patch(
                patches.Circle(
                    obs.center, obs.radius + drone.radius + 0.14,
                    fill=False, edgecolor="#bf616a", linestyle=":", linewidth=1.0, alpha=0.65, zorder=3
                )
            )

    # Start, Checkpoints, Goal
    ax_map.plot(start_pos[0], start_pos[1], "o", color="#2e7d32", markersize=10, label="Start", zorder=6)
    cp_circles = []
    for i, cp in enumerate(checkpoints):
        c_patch = patches.Circle(
            cp, checkpoint_radius, facecolor="#ffd54f", edgecolor="#f57f17", linewidth=1.8, alpha=0.42, zorder=5
        )
        ax_map.add_patch(c_patch)
        cp_circles.append(c_patch)
        ax_map.text(cp[0], cp[1] + 0.56, f"CP {i + 1}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#e65100", zorder=7)

    goal_patch = patches.Circle(goal_pos, goal_radius, facecolor="#81c784", edgecolor="#1b5e20", linewidth=2.2, alpha=0.55, zorder=5)
    ax_map.add_patch(goal_patch)
    ax_map.plot(goal_pos[0], goal_pos[1], "*", color="#1b5e20", markersize=14, label="Goal", zorder=7)

    # Plot C^2 Arc-Length Reference Centerline p_d(theta)
    ax_map.plot(
        centerline.pos_grid[:, 0], centerline.pos_grid[:, 1], ":", color="#546e7a",
        linewidth=1.6, alpha=0.80, label="MPCC Centerline p_d(θ)", zorder=6
    )

    # Animated Artists
    trail_line, = ax_map.plot([], [], "-", color="#1565c0", linewidth=2.3, label="Executed Path", zorder=8)
    mpcc_plan_line, = ax_map.plot([], [], "--", color="#d81b60", linewidth=2.0, label="acados MPCC Horizon", zorder=9)
    virt_proj_line, = ax_map.plot([], [], "-", color="#ff6f00", linewidth=1.3, alpha=0.85, zorder=9)
    virt_marker, = ax_map.plot([], [], "s", color="#ff6f00", markersize=5.5, label="Virtual Progress p_d(θ)", zorder=10)
    drone_circle = patches.Circle(start_pos, drone.radius, facecolor="#1e88e5", edgecolor="#0d47a1", linewidth=1.8, zorder=10)
    ax_map.add_patch(drone_circle)

    vel_arrow = ax_map.annotate(
        "", xy=start_pos, xytext=start_pos,
        arrowprops=dict(arrowstyle="->", color="#00897b", lw=2.0), zorder=11
    )
    wind_arrow = ax_map.annotate(
        "", xy=start_pos, xytext=start_pos,
        arrowprops=dict(arrowstyle="->", color="#00acc1", lw=1.8, ls="--"), zorder=11
    )

    hud_text = ax_map.text(
        0.02, 0.98, "", transform=ax_map.transAxes, va="top", ha="left",
        fontsize=8.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cfd8dc", alpha=0.92),
        zorder=15,
    )
    ax_map.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # ------------------------------------------------------------------
    # Configure 4 Right-Hand Telemetry Panels
    # ------------------------------------------------------------------
    t_window = max_steps * dt

    ax_vel.set_ylabel("Velocity (m/s)", fontsize=8.5, fontweight="bold")
    ax_vel.set_ylim(-5.5, 5.8)
    ax_vel.axhline(drone.v_max, color="#c62828", linestyle=":", linewidth=1.1, label="v_max")
    line_vx, = ax_vel.plot([], [], color="#1e88e5", lw=1.2, label="vx")
    line_vy, = ax_vel.plot([], [], color="#43a047", lw=1.2, label="vy")
    line_vmag, = ax_vel.plot([], [], color="#111111", lw=1.7, label="||v||")
    line_vth, = ax_vel.plot([], [], "--", color="#d81b60", lw=1.2, label="v_θ")
    ax_vel.legend(loc="upper right", ncol=5, fontsize=7.0)

    ax_acc.set_ylabel("Accel (m/s²)", fontsize=8.5, fontweight="bold")
    ax_acc.set_ylim(-8.5, 8.5)
    ax_acc.axhline(drone.a_max, color="#c62828", linestyle=":", linewidth=1.0, label="±a_max")
    ax_acc.axhline(-drone.a_max, color="#c62828", linestyle=":", linewidth=1.0)
    line_ax, = ax_acc.plot([], [], color="#1e88e5", lw=1.1, label="ax")
    line_ay, = ax_acc.plot([], [], color="#43a047", lw=1.1, label="ay")
    line_amag, = ax_acc.plot([], [], color="#6a1b9a", lw=1.6, label="||a||")
    ax_acc.legend(loc="upper right", ncol=4, fontsize=7.2)

    ax_wind.set_ylabel("Wind (m/s)", fontsize=8.5, fontweight="bold")
    ax_wind.set_ylim(-3.5, 3.8)
    line_wx, = ax_wind.plot([], [], color="#0288d1", lw=1.1, label="wx")
    line_wy, = ax_wind.plot([], [], color="#00897b", lw=1.1, label="wy")
    line_wmag, = ax_wind.plot([], [], color="#006064", lw=1.6, label="||w||")
    line_west, = ax_wind.plot([], [], "--", color="#ef6c00", lw=1.4, label="||w_est||")
    ax_wind.legend(loc="upper right", ncol=4, fontsize=7.2)

    ax_bat.set_ylabel("SoC (%)", fontsize=8.5, fontweight="bold", color="#2e7d32")
    ax_bat.set_xlabel("Race Time (s)", fontsize=9.5, fontweight="bold")
    ax_bat.set_ylim(45.0, 102.0)
    ax_bat.set_xlim(0.0, t_window)
    ax_bat_pwr = ax_bat.twinx()
    ax_bat_pwr.set_ylabel("Power (W)", fontsize=8.5, fontweight="bold", color="#d84315")
    ax_bat_pwr.set_ylim(0.0, 145.0)
    ax_bat_pwr.grid(False)

    line_soc, = ax_bat.plot([], [], color="#2e7d32", lw=1.8, label="SoC (%)")
    line_pwr, = ax_bat_pwr.plot([], [], color="#d84315", lw=1.3, alpha=0.85, label="Power (W)")
    lines_bat = [line_soc, line_pwr]
    ax_bat.legend(lines_bat, [l.get_label() for l in lines_bat], loc="lower left", ncol=2, fontsize=7.2)

    # ------------------------------------------------------------------
    # Simulation State Buffers
    # ------------------------------------------------------------------
    sim = {
        "step": 0,
        "cp_idx": 0,
        "w_est": np.zeros(2, dtype=float),
        "min_clearance": np.inf,
        "race_finished": False,
        "finish_time": None,
        "solve_ms_list": [],
        "ec_list": [],
        "t": [],
        "pos": [start_pos.copy()],
        "vx": [],
        "vy": [],
        "vmag": [],
        "vth": [],
        "ax": [],
        "ay": [],
        "amag": [],
        "wx": [],
        "wy": [],
        "wmag": [],
        "west_mag": [],
        "soc": [],
        "pwr": [],
    }

    def compute_min_clearance(p: np.ndarray) -> float:
        d_min = min(p[0], 12.0 - p[0], p[1], 12.0 - p[1]) - drone.radius
        for obs in obstacles:
            d_min = min(d_min, obs.signed_distance(p) - drone.radius)
        return float(d_min)

    def update(_frame):
        if sim["race_finished"] or sim["step"] >= max_steps:
            return []

        step_idx = sim["step"]
        sim_time = step_idx * dt

        # 1. Advance stochastic wind gust & sample local wind
        wind_field.step_gust(dt)
        true_wind = wind_field.sample(drone.pos, sim_time, include_turbulence=True)

        # 2. Compute optimal control via acados MPCC + CBF
        t0 = time.perf_counter()
        u_cmd, p_d0, e_c, e_l = controller.compute_control(drone.pos, drone.vel, sim["cp_idx"], sim["w_est"])
        solve_ms = (time.perf_counter() - t0) * 1000.0
        sim["solve_ms_list"].append(solve_ms)
        sim["ec_list"].append(abs(e_c))

        # 3. Step drone physics & LiPo battery
        prev_pos = drone.pos.copy()
        prev_vel = drone.vel.copy()
        realized_accel = drone.step_single(u_cmd, true_wind, dt)
        battery.step(u_cmd, drone.vel, dt)

        # 4. Update online aerodynamic wind disturbance observer
        eff_drag = drone.c_drag_lin + drone.c_drag_quad * float(np.linalg.norm(prev_vel - sim["w_est"]))
        w_meas = prev_vel + (realized_accel - u_cmd) / max(eff_drag, 1e-3)
        sim["w_est"] = 0.82 * sim["w_est"] + 0.18 * np.clip(w_meas, -4.5, 4.5)

        # 5. Swept-segment checkpoint & goal capture detection
        if sim["cp_idx"] < len(checkpoints):
            cp_target = checkpoints[sim["cp_idx"]]
            if segment_point_distance(prev_pos, drone.pos, cp_target) <= checkpoint_radius:
                cp_circles[sim["cp_idx"]].set_facecolor("#a5d6a7")
                cp_circles[sim["cp_idx"]].set_edgecolor("#2e7d32")
                for ax_sub in (ax_vel, ax_acc, ax_wind, ax_bat):
                    ax_sub.axvline(sim_time + dt, color="#f57f17", linestyle="--", linewidth=0.9, alpha=0.65)
                sim["cp_idx"] += 1
        else:
            if segment_point_distance(prev_pos, drone.pos, goal_pos) <= goal_radius:
                sim["race_finished"] = True
                sim["finish_time"] = sim_time + dt
                goal_patch.set_facecolor("#4caf50")
                for ax_sub in (ax_vel, ax_acc, ax_wind, ax_bat):
                    ax_sub.axvline(sim["finish_time"], color="#1b5e20", linestyle="-", linewidth=1.2, alpha=0.85)

        # 6. Record telemetry
        curr_time = sim_time + dt
        clear_now = compute_min_clearance(drone.pos)
        sim["min_clearance"] = min(sim["min_clearance"], clear_now)

        sim["t"].append(curr_time)
        sim["pos"].append(drone.pos.copy())
        sim["vx"].append(drone.vel[0])
        sim["vy"].append(drone.vel[1])
        sim["vmag"].append(float(np.linalg.norm(drone.vel)))
        sim["vth"].append(controller.last_vtheta)
        sim["ax"].append(realized_accel[0])
        sim["ay"].append(realized_accel[1])
        sim["amag"].append(float(np.linalg.norm(realized_accel)))
        sim["wx"].append(true_wind[0])
        sim["wy"].append(true_wind[1])
        sim["wmag"].append(float(np.linalg.norm(true_wind)))
        sim["west_mag"].append(float(np.linalg.norm(sim["w_est"])))
        sim["soc"].append(100.0 * battery.soc)
        sim["pwr"].append(battery.power_w)
        sim["step"] += 1

        if sim["step"] >= max_steps and not sim["race_finished"]:
            sim["race_finished"] = True

        # 7. Update 2D Arena Visuals
        pos_arr = np.array(sim["pos"])
        trail_line.set_data(pos_arr[:, 0], pos_arr[:, 1])
        mpcc_plan_line.set_data(controller.X_nom[:, 0], controller.X_nom[:, 1])
        virt_marker.set_data([p_d0[0]], [p_d0[1]])
        virt_proj_line.set_data([drone.pos[0], p_d0[0]], [drone.pos[1], p_d0[1]])

        drone_circle.center = (drone.pos[0], drone.pos[1])
        vel_arrow.set_position((drone.pos[0], drone.pos[1]))
        vel_arrow.xy = (drone.pos[0] + 0.35 * drone.vel[0], drone.pos[1] + 0.35 * drone.vel[1])
        wind_arrow.set_position((drone.pos[0], drone.pos[1]))
        wind_arrow.xy = (drone.pos[0] + 0.45 * true_wind[0], drone.pos[1] + 0.45 * true_wind[1])

        if step_idx % 4 == 0:
            WX, WY = wind_field.sample_grid(GX, GY, curr_time)
            WMAG = np.hypot(WX, WY)
            quiver.set_UVC(WX, WY, WMAG)

        status_str = (
            f"GOAL REACHED in {sim['finish_time']:.2f}s!"
            if sim["finish_time"] is not None
            else ("TIME LIMIT REACHED" if sim["step"] >= max_steps else "RACING (acados MPCC + CBF)")
        )
        hud_text.set_text(
            f"Status   : {status_str}\n"
            f"Time     : {curr_time:5.2f} s  | Gate: {sim['cp_idx']}/{len(checkpoints)}\n"
            f"Contour  : e_c={e_c:+.2f}m | e_l={e_l:+.2f}m | θ={controller.theta_curr:4.1f}/{centerline.total_length:4.1f}m\n"
            f"Speed    : {sim['vmag'][-1]:4.2f} m/s | v_θ: {controller.last_vtheta:4.2f} m/s\n"
            f"Wind     : {sim['wmag'][-1]:4.2f} m/s | Est: {sim['west_mag'][-1]:4.2f} m/s\n"
            f"Battery  : {sim['soc'][-1]:5.1f}% ({battery.voltage:4.2f}V, {battery.power_w:4.1f}W)\n"
            f"MinClear : {sim['min_clearance']:4.2f} m  | acados: st={controller.last_status} ({solve_ms:4.2f}ms)"
        )

        # 8. Update 4 Telemetry Time-Series Curves
        t_arr = sim["t"]
        line_vx.set_data(t_arr, sim["vx"])
        line_vy.set_data(t_arr, sim["vy"])
        line_vmag.set_data(t_arr, sim["vmag"])
        line_vth.set_data(t_arr, sim["vth"])

        line_ax.set_data(t_arr, sim["ax"])
        line_ay.set_data(t_arr, sim["ay"])
        line_amag.set_data(t_arr, sim["amag"])

        line_wx.set_data(t_arr, sim["wx"])
        line_wy.set_data(t_arr, sim["wy"])
        line_wmag.set_data(t_arr, sim["wmag"])
        line_west.set_data(t_arr, sim["west_mag"])

        line_soc.set_data(t_arr, sim["soc"])
        line_pwr.set_data(t_arr, sim["pwr"])

        if sim["race_finished"]:
            avg_ms = float(np.mean(sim["solve_ms_list"])) if sim["solve_ms_list"] else 0.0
            mean_ec = float(np.mean(sim["ec_list"])) if sim["ec_list"] else 0.0
            print(
                f"\n[acados MPCC Race Summary] Status: {status_str} | "
                f"Checkpoints: {sim['cp_idx']}/{len(checkpoints)} | "
                f"Mean |e_c|: {mean_ec:.3f} m | "
                f"Min Obstacle Clearance: {sim['min_clearance']:.3f} m | "
                f"Final SoC: {sim['soc'][-1]:.2f}% ({battery.energy_wh:.3f} Wh) | "
                f"Avg acados Solve: {avg_ms:.2f} ms/step"
            )
            ani.event_source.stop()

        return []

    try:
        ani = animation.FuncAnimation(
            fig,
            update,
            frames=max_steps,
            interval=30,
            blit=False,
            repeat=False,
        )
        plt.show()
    finally:
        controller.cleanup()


if __name__ == "__main__":
    run_simulation()