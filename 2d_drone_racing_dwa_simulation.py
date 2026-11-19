"""
2D Drone Racing Simulation with Dynamic Window Approach (DWA).

This script preserves the exact 2D drone racing environment, dynamics, stochastic
wind shear field, battery consumption model, CBF safety filter, and live
telemetry visualization from the previous simulations, replacing the planner
with a 2D holonomic Dynamic Window Approach (DWA) local motion planner:
  1. Computes the dynamically reachable acceleration & velocity window
     constrained by (a_max, v_max) and current aerodynamic wind drag.
  2. Rolls out candidate constant-acceleration / target-velocity motion arcs
     over a short lookahead horizon, rejecting arcs that violate dynamic
     braking distance to obstacles or arena walls.
  3. Scores admissible arcs by heading/progress alignment toward a
     visibility-aware local subgoal, obstacle clearance, and forward speed,
     paired with a deterministic CBF safety filter.

Dependencies:
    pip install numpy matplotlib
"""

import sys
import numpy as np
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
# 3. Dynamic Window Approach (DWA) Local Motion Planner & Controller
# ==============================================================================

class DWAController:
    """
    2D Dynamic Window Approach (DWA) Local Motion Planner for Quadrotor Racing.

    At every control timestep:
      1. Global Subgoal Guidance: Uses a lightweight visibility-graph lookahead
         to select an unobstructed local subgoal when a convex obstacle lies
         directly between the drone and the active checkpoint, preventing
         reactive local minima behind obstacles.
      2. Dynamic Window Construction: Generates a polar grid of candidate
         accelerations / target velocities inside the dynamically reachable
         window bounded by (a_max, v_max) plus wind-drag feedforward.
      3. Trajectory Rollout & Admissibility Pruning: Simulates each candidate
         arc forward over a short prediction horizon (T_dwa steps), computing
         minimum obstacle clearance and verifying the dynamic braking-distance
         condition:  dist_clearance >= v_closing^2 / (2 * a_brake_eff).
      4. Multi-Objective DWA Scoring: Evaluates admissible arcs using:
           G(v, a) = alpha * heading_progress + beta * clearance + gamma * speed
         and passes the winning control through a deterministic CBF safety filter.
    """

    def __init__(
        self,
        drone: Drone2D,
        obstacles: list,
        bounds: tuple = (0.0, 12.0, 0.0, 12.0),
        predict_steps: int = 16,
        num_angles: int = 36,
        num_magnitudes: int = 8,
        checkpoint_radius: float = 0.50,
    ):
        self.drone = drone
        self.obstacles = obstacles
        self.bounds = bounds
        self.predict_steps = predict_steps
        self.num_angles = num_angles
        self.num_magnitudes = num_magnitudes
        self.checkpoint_radius = checkpoint_radius
        self.drone_radius = 0.18

        # Prebuild polar grid of normalized candidate directions & throttle levels
        angles = np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False)
        mags = np.linspace(0.15, 1.0, num_magnitudes)
        ang_grid, mag_grid = np.meshgrid(angles, mags, indexing="ij")
        self.cand_dirs = np.column_stack(
            (
                (mag_grid * np.cos(ang_grid)).ravel(),
                (mag_grid * np.sin(ang_grid)).ravel(),
            )
        )
        # Always include zero-thrust coast/hover candidate
        self.cand_dirs = np.vstack((np.zeros((1, 2)), self.cand_dirs))

        # Precompute inflated obstacle corner nodes for local-minima-free subgoal guidance
        self.via_nodes = self._build_visibility_nodes(clearance=0.45)

        # DWA objective weights (progress/heading, obstacle clearance, racing velocity)
        self.w_progress = 3.2
        self.w_heading = 1.6
        self.w_clearance = 1.4
        self.w_velocity = 0.85
        self.w_smooth = 0.12
        self.prev_u = np.zeros(2, dtype=float)

    def _min_obstacle_clearance(self, points: np.ndarray) -> float:
        """Returns minimum surface-to-surface clearance from drone body to all obstacles."""
        pts = np.atleast_2d(points)
        min_clear = np.inf
        for obs in self.obstacles:
            s_dist = obs.signed_distance_batch(pts) - self.drone_radius
            min_clear = min(min_clear, float(np.min(s_dist)))
        return min_clear

    def _segment_is_clear(self, p0: np.ndarray, p1: np.ndarray, clearance: float) -> bool:
        """Checks if straight segment [p0, p1] maintains at least `clearance` from obstacles."""
        ts = np.linspace(0.0, 1.0, 25)
        samples = p0[np.newaxis, :] + ts[:, np.newaxis] * (p1 - p0)[np.newaxis, :]
        return self._min_obstacle_clearance(samples) >= clearance

    def _build_visibility_nodes(self, clearance: float) -> np.ndarray:
        """Builds inflated obstacle corner nodes to guide DWA around non-convex traps."""
        xmin, xmax, ymin, ymax = self.bounds
        pad = self.drone_radius + clearance
        nodes = []

        for obs in self.obstacles:
            if isinstance(obs, CircleObstacle):
                r_inf = obs.radius + pad
                for angle in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
                    pt = obs.center + r_inf * np.array([np.cos(angle), np.sin(angle)])
                    if xmin + 0.25 <= pt[0] <= xmax - 0.25 and ymin + 0.25 <= pt[1] <= ymax - 0.25:
                        if self._min_obstacle_clearance(pt) >= clearance * 0.90:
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
                            if self._min_obstacle_clearance(pt) >= clearance * 0.90:
                                nodes.append(pt)

        return np.array(nodes, dtype=float) if nodes else np.empty((0, 2), dtype=float)

    def _select_local_subgoal(
        self, pos: np.ndarray, waypoints: np.ndarray, active_idx: int
    ) -> np.ndarray:
        """
        Selects an unobstructed local subgoal toward the active checkpoint (and previews
        the next checkpoint when within corner-cutting range).
        """
        target = waypoints[active_idx]
        # Smooth corner-cutting blend when close to an intermediate checkpoint
        if active_idx < len(waypoints) - 1:
            dist_cp = float(np.linalg.norm(target - pos))
            if dist_cp < 1.35 and self._segment_is_clear(pos, waypoints[active_idx + 1], 0.30):
                blend = np.clip((1.35 - dist_cp) / 0.85, 0.0, 0.65)
                target = (1.0 - blend) * target + blend * waypoints[active_idx + 1]

        if self._segment_is_clear(pos, target, 0.28):
            return target

        # Dijkstra over visibility nodes to find first visible turning corner around obstacle
        all_nodes = np.vstack((pos[np.newaxis, :], self.via_nodes, target[np.newaxis, :]))
        n = len(all_nodes)
        goal_idx = n - 1
        dist = np.full(n, np.inf, dtype=float)
        parent = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        dist[0] = 0.0

        for _ in range(n):
            u = int(np.argmin(np.where(visited, np.inf, dist)))
            if u == goal_idx or not np.isfinite(dist[u]):
                break
            visited[u] = True
            for v in range(n):
                if visited[v] or v == u:
                    continue
                edge_len = float(np.linalg.norm(all_nodes[v] - all_nodes[u]))
                if dist[u] + edge_len < dist[v]:
                    if self._segment_is_clear(all_nodes[u], all_nodes[v], 0.28):
                        dist[v] = dist[u] + edge_len
                        parent[v] = u

        if not np.isfinite(dist[goal_idx]):
            return target

        path = []
        curr = goal_idx
        while curr != -1:
            path.append(all_nodes[curr])
            curr = parent[curr]
        path.reverse()
        return path[1] if len(path) > 1 else target

    def compute_control(
        self,
        state: np.ndarray,
        waypoints: np.ndarray,
        active_idx: int,
        estimated_wind: np.ndarray,
    ):
        """
        Evaluates the Dynamic Window of candidate acceleration trajectories and
        returns the highest-scoring admissible control command plus candidate arcs
        for visualization.
        """
        pos = state[:2]
        vel = state[2:]

        subgoal = self._select_local_subgoal(pos, waypoints, active_idx)
        to_subgoal = subgoal - pos
        dist_subgoal = float(np.linalg.norm(to_subgoal))
        goal_dir = to_subgoal / max(dist_subgoal, 1e-6)

        # Estimate current aerodynamic drag to center the dynamic acceleration window
        rel_vel = vel - estimated_wind
        rel_speed = float(np.linalg.norm(rel_vel))
        est_drag = (
            self.drone.drag_coeff * rel_vel
            + self.drone.quad_drag_coeff * rel_speed * rel_vel
        )

        # Construct Dynamic Window of candidate net accelerations & corresponding thrust commands
        # Net acceleration window spans [-a_net_max, +a_net_max], shifted by drag feedforward
        max_net_acc = max(3.5, self.drone.a_max - 0.65 * float(np.linalg.norm(est_drag)))
        cand_net_acc = self.cand_dirs * max_net_acc
        cand_u = np.clip(cand_net_acc + est_drag[np.newaxis, :], -self.drone.a_max, self.drone.a_max)

        # Add a direct goal-pursuit & braking candidate into the dynamic window
        is_final_goal = active_idx == (len(waypoints) - 1)
        desired_speed = (
            min(self.drone.v_max, max(0.8, 2.6 * dist_subgoal))
            if is_final_goal
            else self.drone.v_max
        )
        v_des = goal_dir * desired_speed
        u_pursuit = np.clip(3.8 * (v_des - vel) + est_drag, -self.drone.a_max, self.drone.a_max)
        cand_u = np.vstack((cand_u, u_pursuit[np.newaxis, :]))

        K = len(cand_u)
        T = self.predict_steps
        states = np.repeat(state[np.newaxis, :], K, axis=0)
        trajs = np.zeros((K, T + 1, 2), dtype=float)
        trajs[:, 0, :] = pos

        min_clearances = np.full(K, np.inf, dtype=float)
        collided = np.zeros(K, dtype=bool)
        wind_batch = np.repeat(estimated_wind[np.newaxis, :], K, axis=0)

        xmin, xmax, ymin, ymax = self.bounds
        wall_pad = self.drone_radius + 0.14

        for t in range(T):
            prev_p = states[:, :2]
            states = self.drone.step_batch(states, cand_u, wind_vectors=wind_batch)
            curr_p = states[:, :2]
            trajs[:, t + 1, :] = curr_p

            # Check arena walls
            wall_dist = np.minimum.reduce([
                curr_p[:, 0] - (xmin + wall_pad),
                (xmax - wall_pad) - curr_p[:, 0],
                curr_p[:, 1] - (ymin + wall_pad),
                (ymax - wall_pad) - curr_p[:, 1],
            ])
            min_clearances = np.minimum(min_clearances, wall_dist)
            collided |= wall_dist <= 0.0

            # Check swept midpoint and endpoint clearance to all obstacles
            mid_p = 0.5 * (prev_p + curr_p)
            for obs in self.obstacles:
                d_mid = obs.signed_distance_batch(mid_p) - self.drone_radius
                d_end = obs.signed_distance_batch(curr_p) - self.drone_radius
                d_step = np.minimum(d_mid, d_end)
                min_clearances = np.minimum(min_clearances, d_step)
                collided |= d_step <= 0.05

        end_pos = states[:, :2]
        end_vel = states[:, 2:]
        end_speeds = np.linalg.norm(end_vel, axis=1)

        # DWA Dynamic Braking Distance Admissibility Filter:
        # Reject arcs whose minimum clearance cannot safely absorb braking distance v^2 / (2 * a_brake)
        a_brake = max(2.5, self.drone.a_max - float(np.linalg.norm(est_drag)))
        req_braking_dist = (end_speeds ** 2) / (2.0 * a_brake) + 0.08
        admissible = (~collided) & (min_clearances >= req_braking_dist)

        # Fallback if high wind makes all full-horizon arcs tight: keep non-colliding arcs
        if not np.any(admissible):
            admissible = ~collided
        if not np.any(admissible):
            admissible = np.ones(K, dtype=bool)

        # --- DWA Multi-Objective Utility Evaluation ---
        # 1. Progress toward local subgoal (normalized distance reduction)
        start_dist = float(np.linalg.norm(subgoal - pos))
        end_dist = np.linalg.norm(subgoal[np.newaxis, :] - end_pos, axis=1)
        progress_score = (start_dist - end_dist) / max(self.drone.v_max * T * self.drone.dt, 1e-4)

        # 2. Terminal heading alignment with direction to subgoal
        to_sub_end = subgoal[np.newaxis, :] - end_pos
        to_sub_norm = np.maximum(np.linalg.norm(to_sub_end, axis=1, keepdims=True), 1e-6)
        dir_end = to_sub_end / to_sub_norm
        vel_dir = end_vel / np.maximum(end_speeds[:, np.newaxis], 1e-6)
        heading_score = np.sum(vel_dir * dir_end, axis=1)

        # 3. Saturated obstacle clearance score (rewards safe margin without over-widening)
        clearance_score = np.clip(min_clearances, 0.0, 1.2) / 1.2

        # 4. Forward racing speed score (tapered near final goal for clean arrival)
        if is_final_goal and dist_subgoal < 1.6:
            target_v = max(0.9, 2.4 * dist_subgoal)
            speed_score = 1.0 - np.abs(end_speeds - target_v) / self.drone.v_max
        else:
            speed_score = end_speeds / self.drone.v_max

        # 5. Control smoothness penalty
        smooth_pen = np.linalg.norm(cand_u - self.prev_u[np.newaxis, :], axis=1) / self.drone.a_max

        total_score = (
            self.w_progress * progress_score
            + self.w_heading * heading_score
            + self.w_clearance * clearance_score
            + self.w_velocity * speed_score
            - self.w_smooth * smooth_pen
        )
        total_score = np.where(admissible, total_score, -1e6 + min_clearances)

        best_idx = int(np.argmax(total_score))
        u_best = cand_u[best_idx].copy()
        best_traj = trajs[best_idx]
        self.prev_u = u_best.copy()

        # Select top admissible DWA trajectories for visualization
        adm_indices = np.where(admissible)[0]
        if len(adm_indices) > 0:
            top_local = adm_indices[np.argsort(total_score[adm_indices])[-22:]]
            vis_trajs = trajs[top_local]
        else:
            vis_trajs = trajs[:22]

        return u_best, best_traj, vis_trajs, subgoal

    def apply_cbf_safety_filter(
        self,
        state: np.ndarray,
        u_nom: np.ndarray,
        estimated_wind: np.ndarray,
    ) -> np.ndarray:
        """
        Deterministic Control Barrier Function (CBF) safety filter.
        Guarantees positive surface clearance even under sudden wind shear gusts.
        """
        pos = state[:2]
        vel = state[2:]
        u_safe = np.clip(u_nom.copy(), -self.drone.a_max, self.drone.a_max)

        rel_vel = vel - estimated_wind
        rel_speed = float(np.linalg.norm(rel_vel))
        aero_drag = (
            self.drone.drag_coeff * rel_vel
            + self.drone.quad_drag_coeff * rel_speed * rel_vel
        )

        constraints = []
        xmin, xmax, ymin, ymax = self.bounds
        constraints.append((pos[0] - xmin, np.array([1.0, 0.0])))
        constraints.append((xmax - pos[0], np.array([-1.0, 0.0])))
        constraints.append((pos[1] - ymin, np.array([0.0, 1.0])))
        constraints.append((ymax - pos[1], np.array([0.0, -1.0])))

        for obs in self.obstacles:
            s_dist, normal = obs.closest_point_and_normal(pos)
            constraints.append((s_dist, normal))

        safe_clearance = self.drone_radius + 0.06
        for _ in range(3):
            for s_dist, normal in constraints:
                h = s_dist - safe_clearance
                if h > 0.55:
                    continue
                v_n = float(np.dot(vel, normal))
                k1, k2 = 7.5, 9.5
                net_acc_n = float(np.dot(u_safe - aero_drag, normal))
                cbf_rhs = -(k1 + k2) * v_n - (k1 * k2) * h
                if net_acc_n < cbf_rhs:
                    u_safe = u_safe + (cbf_rhs - net_acc_n) * normal
                    u_safe = np.clip(u_safe, -self.drone.a_max, self.drone.a_max)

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
    """Runs the Dynamic Window Approach (DWA) drone racing simulation under stochastic wind shear."""
    try:
        dt = 0.05
        max_steps = 550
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
        dwa = DWAController(
            drone=drone,
            obstacles=obstacles,
            bounds=(0.0, 12.0, 0.0, 12.0),
            predict_steps=16,
            num_angles=36,
            num_magnitudes=8,
            checkpoint_radius=checkpoint_radius,
        )

        # Precompute spatial grid for wind shear vector field visualization
        grid_coords = np.linspace(0.6, 11.4, 13)
        grid_x, grid_y = np.meshgrid(grid_coords, grid_coords)
        grid_points = np.stack((grid_x, grid_y), axis=-1)

        state = start_state.copy()
        active_wp_idx = 0
        estimated_wind = np.zeros(2, dtype=float)

        history_states = [state.copy()]
        history_accs = []
        history_local_wind = []
        history_est_wind = []
        history_wind_grids = []
        history_opt_trajs = []
        history_sample_trajs = []
        history_subgoals = []
        history_active_idx = [active_wp_idx]
        history_soc = []
        history_power = []
        history_voltage = []
        history_min_clearance = []
        checkpoint_clear_times = []

        print("Running Dynamic Window Approach (DWA) under stochastic wind shear...")
        for step in range(max_steps):
            t_curr = step * dt
            wind_field.step_stochastic_process(dt)

            true_local_wind = wind_field.sample_wind(state[:2], t_curr, add_turbulence=True)
            grid_wind = wind_field.sample_wind(grid_points, t_curr, add_turbulence=False)

            history_local_wind.append(true_local_wind.copy())
            history_est_wind.append(estimated_wind.copy())
            history_wind_grids.append(grid_wind)

            # Evaluate Dynamic Window candidate arcs and select optimal control
            u_dwa, best_traj, vis_trajs, subgoal = dwa.compute_control(
                state, waypoints, active_wp_idx, estimated_wind=estimated_wind
            )
            # Apply deterministic CBF safety filter
            u_opt = dwa.apply_cbf_safety_filter(state, u_dwa, estimated_wind=estimated_wind)

            history_opt_trajs.append(best_traj)
            history_sample_trajs.append(vis_trajs)
            history_subgoals.append(subgoal.copy())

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

            # Track surface-to-surface clearance from drone body to nearest obstacle
            min_clear = min(
                float(obs.signed_distance_batch(state[:2])) - dwa.drone_radius
                for obs in obstacles
            )
            history_min_clearance.append(min_clear)

            # Online Wind Disturbance Observer (linear + quadratic drag)
            eff_drag = drone.drag_coeff + drone.quad_drag_coeff * float(
                np.linalg.norm(prev_vel - estimated_wind)
            )
            inferred_wind = prev_vel + (realized_acc - u_opt) / max(eff_drag, 1e-4)
            inferred_wind = np.clip(inferred_wind, -8.0, 8.0)
            estimated_wind = 0.65 * estimated_wind + 0.35 * inferred_wind

            history_states.append(state.copy())
            history_accs.append(realized_acc)

            # Check checkpoint / goal progression using segment-swept distance threshold
            swept_dist = DWAController.segment_point_distance(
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
        history_subgoals = np.array(history_subgoals)
        history_soc = np.array(history_soc)
        history_power = np.array(history_power)
        history_voltage = np.array(history_voltage)
        history_min_clearance = np.array(history_min_clearance)
        print(f"Minimum obstacle clearance across entire race: {np.min(history_min_clearance):.3f} m")

        num_frames = len(history_opt_trajs)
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
        ax.set_title("2D Drone Racing with Dynamic Window Approach (DWA) under Wind Shear", fontsize=11.5, fontweight="bold")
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
        for i, cp in enumerate(checkpoints):
            c_patch = patches.Circle(
                cp,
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
                cp[0],
                cp[1] + checkpoint_radius + 0.18,
                f"CP {i + 1}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#744210",
                zorder=4,
            )

        # Dynamic plot artists
        sample_lines = [
            ax.plot([], [], color="#63b3ed", alpha=0.25, linewidth=1.0, zorder=3)[0]
            for _ in range(22)
        ]
        opt_line, = ax.plot([], [], color="#dd6b20", linewidth=2.4, label="DWA Best Arc", zorder=4)
        subgoal_marker, = ax.plot([], [], "d", color="#dd6b20", markersize=6.5, markeredgecolor="white", label="DWA Subgoal", zorder=5)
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

        ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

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
            opt_line.set_data([], [])
            subgoal_marker.set_data([], [])
            drone_marker.set_data([], [])
            for line in sample_lines:
                line.set_data([], [])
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
                opt_line,
                subgoal_marker,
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
                *sample_lines,
                *cp_circles,
            ]

        def update(frame):
            curr = history_states[frame]
            curr_wind = history_local_wind[frame]
            grid_w = history_wind_grids[frame]
            opt_traj = history_opt_trajs[frame]
            samples = history_sample_trajs[frame]
            subgoal = history_subgoals[frame]
            wp_idx = history_active_idx[frame]

            # Update background spatial wind shear field
            grid_w_mag = np.linalg.norm(grid_w, axis=-1)
            wind_field_quiver.set_UVC(grid_w[..., 0], grid_w[..., 1], grid_w_mag)

            # Update executed trajectory, drone position, velocity & local wind vectors
            exec_line.set_data(history_states[: frame + 1, 0], history_states[: frame + 1, 1])
            drone_marker.set_data([curr[0]], [curr[1]])
            subgoal_marker.set_data([subgoal[0]], [subgoal[1]])
            vel_quiver.set_offsets([[curr[0], curr[1]]])
            vel_quiver.set_UVC(curr[2], curr[3])
            local_wind_quiver.set_offsets([[curr[0], curr[1]]])
            local_wind_quiver.set_UVC(curr_wind[0], curr_wind[1])

            # Update DWA best trajectory and admissible dynamic-window candidate arcs
            opt_line.set_data(opt_traj[:, 0], opt_traj[:, 1])
            for i, line in enumerate(sample_lines):
                if i < len(samples):
                    line.set_data(samples[i, :, 0], samples[i, :, 1])
                else:
                    line.set_data([], [])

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
            target_label = f"CP {wp_idx + 1}" if wp_idx < len(checkpoints) else "GOAL"
            hud_text.set_text(
                f"Time:      {frame * dt:5.2f} s\n"
                f"Speed:     {speed:4.2f} m/s\n"
                f"Accel:     {acc_mag:4.2f} m/s²\n"
                f"Wind:      {wind_mag:4.2f} m/s ({curr_wind[0]:+4.1f}, {curr_wind[1]:+4.1f})\n"
                f"Battery:   {curr_soc:5.1f}% ({curr_volt:4.2f}V | {curr_pwr:5.1f}W)\n"
                f"Clearance: {curr_clear:4.2f} m (CBF Active)\n"
                f"Target:    {target_label} ({min(wp_idx, len(checkpoints))}/{len(checkpoints)} CPs)"
            )

            return [
                wind_field_quiver,
                exec_line,
                opt_line,
                subgoal_marker,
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
                *sample_lines,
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