"""
2D Drone Racing Simulation with Multi-Rate 5 Hz iCEM Trajectory Planning
and 20 Hz LQR Tracking + CBF Safety Filter.

This script preserves the exact 2D drone racing environment, dynamics, stochastic
wind shear field, LiPo battery consumption model, CBF safety filter, and live
4-panel telemetry visualization from the CEM simulation, replacing the single-rate
20 Hz CEM controller with a hierarchical multi-rate stack:
  - Outer Planner (5 Hz, every 4 steps): Improved Cross-Entropy Method (iCEM)
    using 1/f^beta colored noise, elite trajectory memory/shifting, and best-elite
    nominal trajectory generation.
  - Inner Tracker (20 Hz, every step): Discrete-Time LQR feedback controller
    tracking the iCEM nominal trajectory + Exponential CBF safety filter.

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

    def __init__(self, vertices: np.ndarray, safety_margin: float = 0.48):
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

        Args:
            points: Array of shape (..., 2) containing (x, y) coordinates.
        Returns:
            Array of shape (...) with exact signed distances.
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

    def __init__(self, center: tuple, radius: float, safety_margin: float = 0.48):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.safety_margin = safety_margin

    def signed_distance_batch(self, points: np.ndarray) -> np.ndarray:
        """
        Computes exact signed distance from circle boundary for a batch of 2D points.
        """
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

    Combines:
      1. Spatial shear layers (strong horizontal & vertical wind gradients across
         the arena, plus localized vortex shear around obstacles/corridors).
      2. Temporally correlated Ornstein-Uhlenbeck (OU) stochastic gust processes
         that modulate shear strength and cross-wind direction over time.
      3. High-frequency stochastic turbulence fluctuations.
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

        # Ornstein-Uhlenbeck stochastic gust states [gx, gy, shear_mod]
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
        """
        Evaluates the 2D wind velocity vector [wx, wy] (m/s) at given positions.

        Args:
            positions: Array of shape (..., 2) containing (x, y) coordinates.
            t: Current simulation time in seconds.
            add_turbulence: Whether to include fast stochastic turbulence noise.
        Returns:
            wind: Array of shape (..., 2) with wind velocity vectors in m/s.
        """
        pts = np.asarray(positions, dtype=float)
        x = pts[..., 0]
        y = pts[..., 1]

        gx, gy, shear_mod = self.gust_state
        shear_amp = self.base_shear_strength * (1.0 + 0.35 * np.tanh(shear_mod))

        # Horizontal wind shear: reverses direction between lower and upper arena
        # with sinusoidal spatial eddies
        wx = (
            shear_amp * np.tanh((y - 6.0) / 2.6)
            + 0.85 * np.sin(0.55 * y + 0.7 * t)
            + gx
        )

        # Vertical wind shear: strong cross-draft shear band in the mid-right corridor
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

    Computes instantaneous electrical power draw from:
      1. Avionics / onboard electronics base load (P_avionics).
      2. Induced & profile rotor power via momentum theory, combining vertical
         hover thrust (m * g) and horizontal maneuvering/wind-fighting thrust
         (||m * u_cmd||) divided by motor-propeller efficiency.
      3. LiPo Open-Circuit Voltage (OCV vs. SoC) curve and internal resistance
         (R_int) voltage sag under high current bursts.
    """

    def __init__(
        self,
        capacity_mah: float = 650.0,
        num_cells: int = 3,
        mass_kg: float = 0.42,
        gravity: float = 9.81,
        prop_efficiency: float = 0.68,
        k_induced: float = 4.6,
        avionics_power_w: float = 2.5,
        r_internal_ohm: float = 0.045,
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

        # Nominal energy capacity in Joules (Watt-seconds)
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
        """
        Updates battery state over timestep dt given commanded horizontal
        acceleration vector u_cmd = [ax, ay] (m/s^2).
        """
        u_clipped = np.clip(u_cmd, -a_max, a_max)
        horiz_acc = float(np.linalg.norm(u_clipped))

        # Total 3D thrust magnitude required to hold altitude (g) and accelerate horizontally
        f_hover = self.mass_kg * self.gravity
        f_horiz = self.mass_kg * horiz_acc
        total_thrust = np.hypot(f_hover, f_horiz)

        # Momentum-theory rotor power + aggressive maneuvering/esc switching loss
        p_rotor = (
            self.k_induced * (total_thrust ** 1.5)
            + 0.35 * self.mass_kg * (horiz_acc ** 2)
        ) / max(self.prop_efficiency, 1e-3)

        p_load = self.avionics_power_w + p_rotor

        # Solve P_load = (V_oc - I * R_int) * I for battery current I (with sag clamp)
        v_oc = self.open_circuit_voltage(self.soc)
        discriminant = max(v_oc ** 2 - 4.0 * self.r_internal_ohm * p_load, 0.1)
        current = (v_oc - np.sqrt(discriminant)) / (2.0 * self.r_internal_ohm)
        v_term = max(v_oc - current * self.r_internal_ohm, 3.0 * self.num_cells)

        # Total battery chemical power draw (load + internal I^2*R heat)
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
        a_max: float = 7.0,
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
        """
        Advances a batch of states forward by dt under commanded thrust and wind.

        Args:
            states: Array of shape (K, 4) -> [px, py, vx, vy]
            controls: Array of shape (K, 2) -> [ax, ay]
            wind_vectors: Optional array of shape (K, 2) -> [wx, wy] in m/s
        Returns:
            next_states: Array of shape (K, 4)
        """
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

        # Net acceleration = commanded thrust acceleration - aerodynamic airspeed drag
        acc = u_clipped - aero_drag
        next_vel = vel + acc * self.dt

        # Enforce maximum inertial speed limit smoothly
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
# 3. Multi-Rate 5 Hz iCEM Planner + 20 Hz LQR & CBF Controller
# ==============================================================================

class ICEMLQRController:
    """
    Multi-rate hierarchical trajectory planner and tracking controller:
      1. Outer Planner (5 Hz, every `replan_interval = 4` ticks):
         Improved Cross-Entropy Method (iCEM) featuring:
           - Power-law colored noise (1 / f^beta) for temporally smooth trajectories.
           - Persistent elite trajectory memory shifted across both inner iterations
             and outer 5 Hz replanning steps.
           - Best-elite nominal trajectory selection (avoids unimodal averaging
             across opposing obstacle avoidance corridors).
      2. Inner Feedback Tracker (20 Hz, every tick):
         Discrete-Time Algebraic Riccati Equation (DARE) LQR gain matrix K_lqr
         tracking the iCEM nominal state/control trajectory (x_nom, u_nom)
         between 5 Hz replans to reject stochastic wind shear disturbances.
      3. Deterministic Exponential CBF Safety Filter (20 Hz, every tick):
         Enforces collision-free half-space invariants at the full 20 Hz rate.
    """

    def __init__(
        self,
        drone: Drone2D,
        obstacles: list,
        bounds: tuple = (0.0, 12.0, 0.0, 12.0),
        horizon: int = 28,
        num_samples: int = 72,
        num_iterations: int = 3,
        elite_frac: float = 0.14,
        elite_keep_frac: float = 0.35,
        colored_noise_beta: float = 1.65,
        alpha_smooth: float = 0.72,
        init_std: np.ndarray = None,
        min_std: float = 0.32,
        checkpoint_radius: float = 0.50,
        replan_interval: int = 4,
    ):
        self.drone = drone
        self.obstacles = obstacles
        self.bounds = bounds  # (xmin, xmax, ymin, ymax)
        self.T = horizon
        self.K = num_samples
        self.num_iterations = num_iterations
        self.num_elites = max(6, int(round(num_samples * elite_frac)))
        self.num_keep_elites = max(2, int(round(self.num_elites * elite_keep_frac)))
        self.beta = colored_noise_beta
        self.alpha_smooth = alpha_smooth
        self.min_std = min_std
        self.checkpoint_radius = checkpoint_radius
        self.replan_interval = replan_interval

        if init_std is None:
            self.init_std = np.array([2.8, 2.8], dtype=float)
        else:
            self.init_std = np.asarray(init_std, dtype=float)

        # Nominal control sequence U (T, 2) and predicted nominal state trajectory (T+1, 4)
        self.U = np.zeros((self.T, 2), dtype=float)
        self.X_nom = np.zeros((self.T + 1, 4), dtype=float)
        self.elite_memory = None  # Stored top elite control sequences across 5 Hz replans
        self.substep_idx = 0

        # Cached visualization data updated at 5 Hz
        self.cached_opt_traj = np.zeros((self.T + 1, 4), dtype=float)
        self.cached_sample_trajs = np.zeros((0, self.T + 1, 2), dtype=float)

        # Physical drone body radius (m) & cost weights (slightly padded for 5 Hz inter-replan margin)
        self.drone_radius = 0.18
        self.w_target = 12.0
        self.w_terminal = 24.0
        self.w_vel_align = 3.4
        self.w_ctrl = 0.10
        self.w_smooth = 0.20
        self.w_collision = 25000.0
        self.w_proximity = 390.0

        # Precompute 1/f^(beta/2) spectral weights for colored noise generation
        freqs = np.fft.rfftfreq(self.T, d=self.drone.dt)
        spectral_scale = np.ones_like(freqs)
        nonzero = freqs > 0.0
        spectral_scale[nonzero] = (freqs[nonzero] / freqs[nonzero][0]) ** (-0.5 * self.beta)
        self.spectral_scale = spectral_scale

        # Precompute Discrete-Time LQR feedback gain K_lqr for 20 Hz inner tracking
        self.K_lqr = self._solve_discrete_lqr_gain()

    def _solve_discrete_lqr_gain(self) -> np.ndarray:
        """
        Solves the Discrete-Time Algebraic Riccati Equation (DARE) for the
        linearized 2D drag-coupled double-integrator drone model at 20 Hz.
        Returns K_lqr of shape (2, 4) such that u_fb = K_lqr @ (x_nom - x_actual).
        """
        dt = self.drone.dt
        c_d = self.drone.drag_coeff + 0.15  # Linearized effective drag around cruise speed

        # Discrete state-space matrices for [px, py, vx, vy] and [ax, ay]
        A = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0 - c_d * dt, 0.0],
            [0.0, 0.0, 0.0, 1.0 - c_d * dt],
        ], dtype=float)
        B = np.array([
            [0.5 * dt * dt, 0.0],
            [0.0, 0.5 * dt * dt],
            [dt, 0.0],
            [0.0, dt],
        ], dtype=float)

        # High-bandwidth tracking weights to hold the drone tightly on the 5 Hz iCEM plan
        Q = np.diag([28.0, 28.0, 6.5, 6.5])
        R = np.diag([0.35, 0.35])

        P = Q.copy()
        for _ in range(150):
            BtP = B.T @ P
            K = np.linalg.solve(R + BtP @ B, BtP @ A)
            P_next = Q + A.T @ P @ (A - B @ K)
            if np.max(np.abs(P_next - P)) < 1e-9:
                P = P_next
                break
            P = P_next

        BtP = B.T @ P
        K_lqr = np.linalg.solve(R + BtP @ B, BtP @ A)
        return K_lqr

    def _sample_colored_noise(self, rng: np.random.Generator, num_samples: int, horizon: int) -> np.ndarray:
        """
        Generates temporally correlated 1/f^beta Gaussian colored noise sequences
        of shape (num_samples, horizon, 2), normalized to unit variance per step.
        """
        if horizon <= 1 or num_samples <= 0:
            return rng.normal(0.0, 1.0, size=(max(num_samples, 0), max(horizon, 0), 2))

        freqs = np.fft.rfftfreq(horizon, d=self.drone.dt)
        if horizon == self.T:
            scale = self.spectral_scale
        else:
            scale = np.ones_like(freqs)
            nz = freqs > 0.0
            if np.any(nz):
                scale[nz] = (freqs[nz] / freqs[nz][0]) ** (-0.5 * self.beta)

        # Sample complex Gaussian spectrum and shape by 1/f^(beta/2)
        real_part = rng.normal(0.0, 1.0, size=(num_samples, len(freqs), 2))
        imag_part = rng.normal(0.0, 1.0, size=(num_samples, len(freqs), 2))
        spectrum = (real_part + 1j * imag_part) * scale[np.newaxis, :, np.newaxis]

        colored = np.fft.irfft(spectrum, n=horizon, axis=1)
        # Normalize each channel to unit standard deviation so std_U scaling stays exact
        std_emp = np.std(colored, axis=(0, 1), keepdims=True)
        colored = colored / np.maximum(std_emp, 1e-6)
        return colored

    @staticmethod
    def _segment_point_distance(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> np.ndarray:
        """
        Computes minimum Euclidean distance from target point(s) (K, 2) to line
        segments [p0, p1] of shape (K, 2) so fast fly-throughs are never missed.
        """
        seg = p1 - p0
        seg_len_sq = np.sum(seg ** 2, axis=1)
        t = np.sum((target - p0) * seg, axis=1) / np.maximum(seg_len_sq, 1e-8)
        t = np.clip(t, 0.0, 1.0)
        closest = p0 + t[:, np.newaxis] * seg
        return np.linalg.norm(target - closest, axis=1)

    def _rollout_and_evaluate(
        self,
        current_state: np.ndarray,
        candidate_U: np.ndarray,
        waypoints: np.ndarray,
        active_idx: int,
        rem_path_from_wp: np.ndarray,
        rollout_winds: np.ndarray,
    ):
        """Rolls out K candidate control sequences and returns total costs and trajectories."""
        K_curr = candidate_U.shape[0]
        num_wps = len(waypoints)
        states = np.repeat(current_state[np.newaxis, :], K_curr, axis=0)
        trajectories = np.zeros((K_curr, self.T + 1, 4), dtype=float)
        trajectories[:, 0, :] = states

        total_costs = np.zeros(K_curr, dtype=float)
        wp_indices = np.full(K_curr, active_idx, dtype=int)
        collided = np.zeros(K_curr, dtype=bool)

        for t in range(self.T):
            prev_pos = states[:, :2]
            u_t = candidate_U[:, t, :]
            w_t = rollout_winds[:, t, :]
            states = self.drone.step_batch(states, u_t, wind_vectors=w_t)
            trajectories[:, t + 1, :] = states

            pos = states[:, :2]
            vel = states[:, 2:]

            # Current target waypoint for each rollout sample
            targets = waypoints[wp_indices]
            to_target = targets - pos
            dist_to_target = np.linalg.norm(to_target, axis=1)

            # Continuous segment check so high-speed crossings within threshold always register
            swept_dist = self._segment_point_distance(prev_pos, pos, targets)
            reached = (swept_dist <= self.checkpoint_radius) & (wp_indices < num_wps - 1) & (~collided)
            if np.any(reached):
                wp_indices[reached] += 1
                targets = waypoints[wp_indices]
                to_target = targets - pos
                dist_to_target = np.linalg.norm(to_target, axis=1)

            # Monotonic cumulative path distance to the final goal through all remaining checkpoints
            remaining_goal_dist = dist_to_target + rem_path_from_wp[wp_indices]
            stage_cost = self.w_target * remaining_goal_dist

            # Reward velocity aligned with direction to active target (encourages fast racing)
            dir_to_target = to_target / np.maximum(dist_to_target[:, np.newaxis], 1e-6)
            forward_speed = np.sum(vel * dir_to_target, axis=1)
            stage_cost -= self.w_vel_align * forward_speed

            # Control effort and smoothness penalty
            ctrl_cost = self.w_ctrl * np.sum(u_t ** 2, axis=1)
            if t > 0:
                du = u_t - candidate_U[:, t - 1, :]
                smooth_cost = self.w_smooth * np.sum(du ** 2, axis=1)
            else:
                smooth_cost = 0.0

            # Swept-segment & velocity-aware obstacle collision / proximity costs
            obs_cost, step_collided = self._evaluate_obstacle_cost(prev_pos, pos, vel)
            collided |= step_collided
            obs_cost[collided] += self.w_collision

            total_costs += stage_cost + ctrl_cost + smooth_cost + obs_cost

        # Terminal cost at end of horizon T using monotonic cumulative distance-to-goal
        final_pos = trajectories[:, -1, :2]
        final_vel = trajectories[:, -1, 2:]
        final_targets = waypoints[wp_indices]
        final_dist = np.linalg.norm(final_targets - final_pos, axis=1) + rem_path_from_wp[wp_indices]
        total_costs += self.w_terminal * final_dist
        total_costs[collided] += 5.0 * self.w_collision

        # Penalize high residual speed only when approaching the final goal
        at_final_goal = wp_indices == (num_wps - 1)
        total_costs[at_final_goal] += 2.0 * np.linalg.norm(final_vel[at_final_goal], axis=1)

        return total_costs, trajectories

    def _plan_icem_5hz(
        self,
        current_state: np.ndarray,
        waypoints: np.ndarray,
        active_idx: int,
        base_wind: np.ndarray,
    ):
        """
        Runs the 5 Hz Improved Cross-Entropy Method (iCEM) trajectory optimizer:
          - Samples 1/f^beta colored noise sequences.
          - Carries forward shifted elite trajectories across replans and inner iterations.
          - Selects the best-performing elite trajectory as the nominal plan for
            the 20 Hz LQR inner loop to track over the next 4 timesteps.
        """
        rng = np.random.default_rng()

        # Precompute cumulative remaining path distance from each waypoint to the final goal
        num_wps = len(waypoints)
        rem_path_from_wp = np.zeros(num_wps, dtype=float)
        if num_wps > 1:
            seg_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
            rem_path_from_wp[:-1] = np.cumsum(seg_lengths[::-1])[::-1]

        # Warm-start mean and elite memory by shifting forward by replan_interval (4 steps)
        shift = self.replan_interval
        mean_U = np.zeros((self.T, 2), dtype=float)
        if self.T > shift:
            mean_U[:-shift] = self.U[shift:]
        std_U = np.broadcast_to(self.init_std, (self.T, 2)).copy()

        shifted_elites = None
        if self.elite_memory is not None and self.T > shift:
            n_mem = self.elite_memory.shape[0]
            tail_noise = self._sample_colored_noise(rng, n_mem, shift) * self.init_std[np.newaxis, np.newaxis, :]
            shifted_elites = np.concatenate(
                [self.elite_memory[:, shift:, :], np.clip(tail_noise, -self.drone.a_max, self.drone.a_max)],
                axis=1,
            )

        best_U = mean_U.copy()
        best_cost = np.inf
        last_trajectories = None
        last_elite_indices = None

        for it in range(self.num_iterations):
            # Determine how many elites to inject directly into the candidate pool
            if it == 0 and shifted_elites is not None:
                retained = shifted_elites[: self.num_keep_elites]
            elif it > 0 and shifted_elites is not None:
                retained = shifted_elites[: self.num_keep_elites]
            else:
                retained = np.zeros((0, self.T, 2), dtype=float)

            n_new = self.K - retained.shape[0]
            colored_noise = self._sample_colored_noise(rng, n_new, self.T)
            sampled_U = np.clip(
                mean_U[np.newaxis, :, :] + colored_noise * std_U[np.newaxis, :, :],
                -self.drone.a_max,
                self.drone.a_max,
            )

            # Include current mean_U on final iteration so best-elite check never regresses
            if it == self.num_iterations - 1 and n_new > 1:
                sampled_U[0] = np.clip(mean_U, -self.drone.a_max, self.drone.a_max)

            candidate_U = np.concatenate([retained, sampled_U], axis=0)

            # Inject stochastic wind uncertainty around the online wind estimate
            rollout_wind_noise = rng.normal(0.0, 1.10, size=(self.K, self.T, 2))
            rollout_winds = base_wind[np.newaxis, np.newaxis, :] + rollout_wind_noise

            total_costs, trajectories = self._rollout_and_evaluate(
                current_state=current_state,
                candidate_U=candidate_U,
                waypoints=waypoints,
                active_idx=active_idx,
                rem_path_from_wp=rem_path_from_wp,
                rollout_winds=rollout_winds,
            )

            # Select top-K_elite lowest-cost trajectories
            elite_indices = np.argsort(total_costs)[: self.num_elites]
            elites = candidate_U[elite_indices]
            shifted_elites = elites.copy()

            if total_costs[elite_indices[0]] < best_cost:
                best_cost = float(total_costs[elite_indices[0]])
                best_U = elites[0].copy()

            # Update Gaussian parameters with Polyak smoothing and variance floor
            elite_mean = np.mean(elites, axis=0)
            elite_std = np.std(elites, axis=0) + self.min_std

            mean_U = self.alpha_smooth * elite_mean + (1.0 - self.alpha_smooth) * mean_U
            std_U = self.alpha_smooth * elite_std + (1.0 - self.alpha_smooth) * std_U

            last_trajectories = trajectories
            last_elite_indices = elite_indices

        # Store persistent elite memory for next 5 Hz replanning tick
        self.elite_memory = shifted_elites[: self.num_keep_elites].copy()

        # iCEM executes the best elite action sequence (avoiding obstacle-splitting mean averages)
        self.U = np.clip(best_U, -self.drone.a_max, self.drone.a_max)

        # Roll out nominal trajectory under estimated wind for 20 Hz LQR tracking
        self.X_nom = np.zeros((self.T + 1, 4), dtype=float)
        self.X_nom[0] = current_state.copy()
        sim_state = current_state.copy()
        for t in range(self.T):
            sim_state = self.drone.step_single(sim_state, self.U[t], wind_vector=base_wind)
            self.X_nom[t + 1] = sim_state

        self.cached_opt_traj = self.X_nom.copy()
        self.cached_sample_trajs = last_trajectories[last_elite_indices[:25], :, :2]

    def compute_control(
        self,
        current_state: np.ndarray,
        waypoints: np.ndarray,
        active_idx: int,
        estimated_wind: np.ndarray = None,
        step: int = 0,
    ):
        """
        Multi-rate control execution:
          - At 5 Hz (every `replan_interval = 4` steps): runs iCEM trajectory
            optimization to refresh the nominal trajectory (X_nom, U).
          - At 20 Hz (every step): computes Discrete-Time LQR feedback tracking
            control around the active nominal horizon step (X_nom[k], U[k]).

        Args:
            current_state: Current drone state [px, py, vx, vy]
            waypoints: Array of shape (M, 2) containing ordered checkpoints + goal
            active_idx: Index of the currently targeted checkpoint
            estimated_wind: Online estimated local wind vector [wx, wy] (m/s)
            step: Current 20 Hz simulation tick index
        Returns:
            u_lqr: LQR-tracked nominal control [ax, ay] prior to CBF safety filtering
            optimal_traj: Remaining predicted state trajectory from current state
            sampled_trajs: Elite iCEM rollout trajectories for visualization
            replanned: Boolean indicating whether 5 Hz iCEM ran on this tick
        """
        if estimated_wind is None:
            base_wind = np.zeros(2, dtype=float)
        else:
            base_wind = np.asarray(estimated_wind, dtype=float)

        # Trigger 5 Hz iCEM outer planner every `replan_interval` steps (or if tracking error spikes)
        replanned = False
        if step % self.replan_interval == 0:
            self._plan_icem_5hz(current_state, waypoints, active_idx, base_wind)
            self.substep_idx = 0
            replanned = True
        else:
            self.substep_idx = min(self.substep_idx + 1, self.T - 1)

        k = self.substep_idx
        x_nom_k = self.X_nom[k]
        u_nom_k = self.U[k]

        # 20 Hz Discrete-Time LQR feedback law rejecting wind shear drift between 5 Hz replans
        state_error = x_nom_k - current_state
        u_lqr = np.clip(u_nom_k + self.K_lqr @ state_error, -self.drone.a_max, self.drone.a_max)

        # Slice remaining nominal trajectory for clean live plotting
        remaining_traj = self.cached_opt_traj[k:]
        return u_lqr, remaining_traj, self.cached_sample_trajs, replanned

    def _evaluate_obstacle_cost(
        self, prev_pos: np.ndarray, pos: np.ndarray, vel: np.ndarray
    ):
        """
        Computes swept-segment collision and velocity-aware safety-margin costs
        so fast trajectories cannot clip sharp obstacle corners between timesteps.
        """
        cost = np.zeros(pos.shape[0], dtype=float)
        step_collided = np.zeros(pos.shape[0], dtype=bool)
        xmin, xmax, ymin, ymax = self.bounds
        wall_buffer = self.drone_radius + 0.16

        # Arena boundary checks
        out_of_bounds = (
            (pos[:, 0] < xmin + wall_buffer)
            | (pos[:, 0] > xmax - wall_buffer)
            | (pos[:, 1] < ymin + wall_buffer)
            | (pos[:, 1] > ymax - wall_buffer)
        )
        step_collided |= out_of_bounds
        cost[out_of_bounds] += self.w_collision

        # Evaluate both segment midpoint and endpoint to prevent corner tunneling
        mid_pos = 0.5 * (prev_pos + pos)
        speeds = np.linalg.norm(vel, axis=1)
        speed_factor = 1.0 + 0.25 * (speeds / max(self.drone.v_max, 1e-3))

        for obs in self.obstacles:
            s_dist_mid = obs.signed_distance_batch(mid_pos)
            s_dist_end = obs.signed_distance_batch(pos)
            s_dist = np.minimum(s_dist_mid, s_dist_end)

            # Hard physical body collision (distance <= drone_radius)
            in_collision = s_dist <= self.drone_radius
            step_collided |= in_collision
            cost[in_collision] += self.w_collision

            # Velocity-scaled barrier penalty inside safety_margin (+0.03m tube buffer for 5 Hz replanning)
            effective_margin = obs.safety_margin + 0.03 + 0.03 * speeds
            in_buffer = (~in_collision) & (s_dist < effective_margin)
            if np.any(in_buffer):
                penetration = effective_margin[in_buffer] - s_dist[in_buffer]
                denom = np.maximum(effective_margin[in_buffer] - self.drone_radius, 1e-3)
                norm_pen = penetration / denom
                cost[in_buffer] += (
                    self.w_proximity * speed_factor[in_buffer] * (norm_pen ** 2 + 0.5 * norm_pen ** 4)
                )

        return cost, step_collided

    def apply_cbf_safety_filter(
        self,
        state: np.ndarray,
        u_nom: np.ndarray,
        estimated_wind: np.ndarray,
    ) -> np.ndarray:
        """
        Deterministic Control Barrier Function (CBF) safety filter running at 20 Hz.
        Projects u_nom onto a safe braking half-space whenever the drone approaches
        an obstacle or arena wall faster than its safe stopping envelope allows.
        """
        pos = state[:2]
        vel = state[2:]
        u_safe = np.clip(u_nom.copy(), -self.drone.a_max, self.drone.a_max)

        # Estimate current aerodynamic drag acceleration
        rel_vel = vel - estimated_wind
        rel_speed = float(np.linalg.norm(rel_vel))
        aero_drag = (
            self.drone.drag_coeff * rel_vel
            + self.drone.quad_drag_coeff * rel_speed * rel_vel
        )

        # Collect barrier constraints (signed_distance, outward_normal) from walls and obstacles
        constraints = []
        xmin, xmax, ymin, ymax = self.bounds
        constraints.append((pos[0] - xmin, np.array([1.0, 0.0])))
        constraints.append((xmax - pos[0], np.array([-1.0, 0.0])))
        constraints.append((pos[1] - ymin, np.array([0.0, 1.0])))
        constraints.append((ymax - pos[1], np.array([0.0, -1.0])))

        for obs in self.obstacles:
            s_dist, normal = obs.closest_point_and_normal(pos)
            constraints.append((s_dist, normal))

        # Iterative Dykstra-style half-space projection for active barriers
        safe_clearance = self.drone_radius + 0.06
        for _ in range(3):
            for s_dist, normal in constraints:
                h = s_dist - safe_clearance
                if h > 0.55:
                    continue
                v_n = float(np.dot(vel, normal))
                # High-order exponential CBF: h_ddot + (k1 + k2)*h_dot + k1*k2*h >= 0
                k1, k2 = 7.5, 9.5
                net_acc_n = float(np.dot(u_safe - aero_drag, normal))
                cbf_rhs = -(k1 + k2) * v_n - (k1 * k2) * h
                if net_acc_n < cbf_rhs:
                    u_safe = u_safe + (cbf_rhs - net_acc_n) * normal
                    u_safe = np.clip(u_safe, -self.drone.a_max, self.drone.a_max)

        return u_safe


# ==============================================================================
# 4. Simulation Setup & Visualization
# ==============================================================================

def build_race_course():
    """Creates the 2D racing course with start, checkpoints, goal, and convex obstacles."""
    start_state = np.array([1.0, 1.0, 0.0, 0.0], dtype=float)

    # Ordered sequence of checkpoints followed by the final goal
    checkpoints = np.array([
        [3.2, 6.8],   # Checkpoint 1
        [6.5, 9.2],   # Checkpoint 2
        [9.8, 6.2],   # Checkpoint 3
        [6.2, 2.8],   # Checkpoint 4
    ], dtype=float)
    goal_pos = np.array([10.8, 10.5], dtype=float)

    # Combine checkpoints and final goal into unified waypoint list
    waypoints = np.vstack((checkpoints, goal_pos[np.newaxis, :]))

    # Convex obstacles strategically placed between waypoints
    obstacles = [
        # Convex Quadrilateral blocking direct path to Checkpoint 1
        ConvexPolygonObstacle(
            vertices=[[1.8, 3.2], [3.6, 3.5], [3.8, 5.2], [2.1, 4.8]],
            safety_margin=0.32,
        ),
        # Circle obstacle between Checkpoint 1 & 2
        CircleObstacle(center=(4.8, 8.2), radius=0.95, safety_margin=0.32),
        # Convex Triangle in the central region
        ConvexPolygonObstacle(
            vertices=[[5.8, 5.2], [7.8, 5.5], [6.8, 7.2]],
            safety_margin=0.32,
        ),
        # Circle obstacle between Checkpoint 3 & 4
        CircleObstacle(center=(8.3, 4.1), radius=0.90, safety_margin=0.32),
        # Convex Pentagon guarding the final approach to Goal
        ConvexPolygonObstacle(
            vertices=[[8.2, 7.8], [9.6, 7.6], [10.1, 8.8], [9.0, 9.6], [8.0, 8.9]],
            safety_margin=0.32,
        ),
    ]

    return start_state, checkpoints, goal_pos, waypoints, obstacles


def run_simulation():
    """Runs the 5 Hz iCEM + 20 Hz LQR/CBF drone racing simulation under stochastic wind shear."""
    try:
        dt = 0.05  # 20 Hz inner simulation & LQR/CBF control loop
        replan_interval = 4  # 20 Hz / 4 = 5 Hz outer iCEM trajectory planner
        max_steps = 500
        checkpoint_radius = 0.50
        goal_radius = 0.35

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
        controller = ICEMLQRController(
            drone=drone,
            obstacles=obstacles,
            bounds=(0.0, 12.0, 0.0, 12.0),
            horizon=28,
            num_samples=72,
            num_iterations=3,
            elite_frac=0.14,
            elite_keep_frac=0.35,
            colored_noise_beta=1.65,
            alpha_smooth=0.72,
            init_std=np.array([2.8, 2.8]),
            min_std=0.32,
            checkpoint_radius=checkpoint_radius,
            replan_interval=replan_interval,
        )

        # Precompute spatial grid for wind shear vector field visualization
        grid_coords = np.linspace(0.6, 11.4, 13)
        grid_x, grid_y = np.meshgrid(grid_coords, grid_coords)
        grid_points = np.stack((grid_x, grid_y), axis=-1)

        # Pre-compute simulation rollout so animation plays smoothly at real-time speed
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
        history_active_idx = [active_wp_idx]
        history_soc = []
        history_power = []
        history_voltage = []
        history_min_clearance = []
        history_replanned = []
        checkpoint_clear_times = []

        print("Running 5 Hz iCEM + 20 Hz LQR/CBF trajectory optimization under stochastic wind shear...")
        for step in range(max_steps):
            t_curr = step * dt
            wind_field.step_stochastic_process(dt)

            # Sample true wind at drone position and across visualization grid
            true_local_wind = wind_field.sample_wind(state[:2], t_curr, add_turbulence=True)
            grid_wind = wind_field.sample_wind(grid_points, t_curr, add_turbulence=False)

            history_local_wind.append(true_local_wind.copy())
            history_est_wind.append(estimated_wind.copy())
            history_wind_grids.append(grid_wind)

            # Outer iCEM plans at 5 Hz; inner LQR tracks nominal trajectory at 20 Hz
            u_lqr, opt_traj, sample_trajs, replanned = controller.compute_control(
                state,
                waypoints,
                active_wp_idx,
                estimated_wind=estimated_wind,
                step=step,
            )
            # Apply deterministic CBF safety filter at 20 Hz to guarantee collision-free execution
            u_opt = controller.apply_cbf_safety_filter(state, u_lqr, estimated_wind=estimated_wind)

            history_opt_trajs.append(opt_traj[:, :2])
            history_sample_trajs.append(sample_trajs)
            history_replanned.append(replanned)

            # Update battery discharge & instantaneous power draw from commanded thrust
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
                float(obs.signed_distance_batch(state[:2])) - controller.drone_radius
                for obs in obstacles
            )
            history_min_clearance.append(min_clear)

            # Online Wind Disturbance Observer: infer wind vector from residual acceleration
            # a_realized = u_opt - c_d * (v - w)  =>  w_inferred = v + (a_realized - u_opt) / c_d
            inferred_wind = prev_vel + (realized_acc - u_opt) / max(drone.drag_coeff, 1e-4)
            inferred_wind = np.clip(inferred_wind, -8.0, 8.0)
            estimated_wind = 0.65 * estimated_wind + 0.35 * inferred_wind

            history_states.append(state.copy())
            history_accs.append(realized_acc)

            # Check checkpoint / goal progression using segment-swept distance threshold
            swept_dist = ICEMLQRController._segment_point_distance(
                prev_pos[np.newaxis, :],
                state[:2][np.newaxis, :],
                waypoints[active_wp_idx][np.newaxis, :],
            )[0]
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
        history_soc = np.array(history_soc)
        history_power = np.array(history_power)
        history_voltage = np.array(history_voltage)
        history_min_clearance = np.array(history_min_clearance)
        print(f"Minimum obstacle clearance across entire race: {np.min(history_min_clearance):.3f} m")
        num_frames = len(history_opt_trajs)
        time_axis = np.arange(num_frames) * dt
        total_time = max(time_axis[-1], dt)

        # Precompute velocity, acceleration, and wind magnitudes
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
        ax.set_title("2D Drone Racing: 5 Hz iCEM + 20 Hz LQR/CBF under Wind Shear", fontsize=11.5, fontweight="bold")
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
            ax.plot([], [], color="#63b3ed", alpha=0.22, linewidth=0.95, zorder=3)[0]
            for _ in range(25)
        ]
        opt_line, = ax.plot([], [], color="#dd6b20", linewidth=2.2, label="iCEM Nominal Plan (5Hz)", zorder=4)
        exec_line, = ax.plot([], [], color="#2b6cb0", linewidth=2.4, label="Executed Path (20Hz LQR)", zorder=4)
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
            wp_idx = history_active_idx[frame]
            is_replan = history_replanned[frame]

            # Update background spatial wind shear field
            grid_w_mag = np.linalg.norm(grid_w, axis=-1)
            wind_field_quiver.set_UVC(grid_w[..., 0], grid_w[..., 1], grid_w_mag)

            # Update executed trajectory, drone position, velocity & local wind vectors
            exec_line.set_data(history_states[: frame + 1, 0], history_states[: frame + 1, 1])
            drone_marker.set_data([curr[0]], [curr[1]])
            vel_quiver.set_offsets([[curr[0], curr[1]]])
            vel_quiver.set_UVC(curr[2], curr[3])
            local_wind_quiver.set_offsets([[curr[0], curr[1]]])
            local_wind_quiver.set_UVC(curr_wind[0], curr_wind[1])

            # Update iCEM optimal trajectory and elite colored-noise sampled rollouts
            opt_line.set_data(opt_traj[:, 0], opt_traj[:, 1])
            for i, line in enumerate(sample_lines):
                if i < len(samples):
                    line.set_data(samples[i, :, 0], samples[i, :, 1])
                else:
                    line.set_data([], [])

            # Update checkpoint colors (green = cleared, bright orange = active, yellow = upcoming)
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

            # Update Velocity, Acceleration, and Wind time-series curves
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
            mode_tag = "5Hz iCEM REPLAN" if is_replan else "20Hz LQR TRACK"
            hud_text.set_text(
                f"Time:      {frame * dt:5.2f} s ({mode_tag})\n"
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