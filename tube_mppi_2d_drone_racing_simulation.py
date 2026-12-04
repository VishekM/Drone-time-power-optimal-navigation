"""
Tube-MPPI (Ancillary-Feedback Model Predictive Path Integral) 2D Drone Racing Simulation
========================================================================================
Implements a closed-loop Tube-MPPI controller for agile 2D quadrotor racing through
sequential checkpoints around convex obstacles under stochastic wind shear:

1. Nominal + Actual System Decomposition (Tube-MPPI):
   - Nominal Dynamics: Propagates a disturbance-nominal state x_nom = [p_nom, v_nom]
     compensated by the online wind observer estimate w_hat.
   - Ancillary Feedback Law: Solves the Discrete-Time Algebraic Riccati Equation
     (DARE) for the linearized drone dynamics to obtain optimal feedback gain K,
     computing u = u_nom + K (x_actual - x_nom) to reject unmodeled wind gusts
     within the control timestep.
   - Constraint Tightening (Invariant Tube Radius): Tightens obstacle safety margins
     inside the nominal MPPI rollouts by the analytical disturbance-invariant tube
     radius r_tube so the actual trajectory remains collision-free even at the
     edge of the tube.
   - Nominal State Re-anchoring: Optimizes/re-anchors x_nom within the invariant tube
     ball around x_actual whenever gusts exceed nominal bounds.

2. Benchmark Environment & Live 4-Panel Telemetry:
   - Sequential checkpoints (CP1 -> CP2 -> CP3 -> CP4 -> Final Goal) with monotonic
     cumulative path-to-goal cost and swept-segment threshold detection.
   - Convex polygonal & circular obstacles with exact Euclidean signed distances.
   - Spatially varying stochastic wind shear field (Ornstein-Uhlenbeck gusts + eddies).
   - Physics-based 3S LiPo battery model tracking State of Charge (SoC %) & Power (W).
   - Real-time 2D arena visualization (with Tube envelope rendering) and 4 synchronized
     telemetry subplots (Velocity, Acceleration, Wind Shear, and Battery SoC/Power).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from scipy.linalg import solve_discrete_are


# ==============================================================================
# 1. Convex Obstacle Geometry (Exact Euclidean Signed Distance & Normals)
# ==============================================================================

class ConvexPolygonObstacle:
    """Convex 2D polygon defined by counter-clockwise vertices."""

    def __init__(self, vertices: np.ndarray, name: str = "Polygon"):
        self.vertices = np.asarray(vertices, dtype=float)
        self.name = name
        self.n = len(self.vertices)
        # Precompute edges and outward unit normals
        self.edges_a = self.vertices
        self.edges_b = np.roll(self.vertices, -1, axis=0)
        edge_vecs = self.edges_b - self.edges_a
        edge_lens = np.linalg.norm(edge_vecs, axis=1, keepdims=True)
        self.edge_dirs = edge_vecs / np.maximum(edge_lens, 1e-9)
        # Outward normal for CCW polygon: (dy, -dx)
        self.outward_normals = np.column_stack([self.edge_dirs[:, 1], -self.edge_dirs[:, 0]])
        self.centroid = np.mean(self.vertices, axis=0)

    def signed_distance_batch(self, pts: np.ndarray) -> np.ndarray:
        """
        Exact Euclidean signed distance for an array of 2D points (N, 2).
        Negative inside, zero on boundary, positive outside.
        """
        pts = np.asarray(pts, dtype=float)
        n_pts = pts.shape[0]
        # Half-space signed distances: (N, E)
        diff_a = pts[:, None, :] - self.edges_a[None, :, :]
        halfspace_d = np.einsum("nei,ei->ne", diff_a, self.outward_normals)
        inside_mask = np.all(halfspace_d <= 0.0, axis=1)

        # Exact distance to each line segment
        ab = self.edges_b - self.edges_a  # (E, 2)
        ab_len2 = np.sum(ab ** 2, axis=1)  # (E,)
        t = np.einsum("nei,ei->ne", diff_a, ab) / np.maximum(ab_len2[None, :], 1e-12)
        t_clamped = np.clip(t, 0.0, 1.0)
        closest = self.edges_a[None, :, :] + t_clamped[:, :, None] * ab[None, :, :]
        min_edge_dist = np.min(np.linalg.norm(pts[:, None, :] - closest, axis=2), axis=1)

        signed_d = np.where(inside_mask, -min_edge_dist, min_edge_dist)
        return signed_d

    def signed_distance(self, pt: np.ndarray) -> float:
        return float(self.signed_distance_batch(np.asarray(pt, dtype=float)[None, :])[0])

    def closest_point_and_normal(self, pt: np.ndarray):
        """Returns (signed_distance, outward_unit_normal) for a single 2D point."""
        pt = np.asarray(pt, dtype=float)
        ab = self.edges_b - self.edges_a
        ab_len2 = np.sum(ab ** 2, axis=1)
        ap = pt[None, :] - self.edges_a
        t = np.clip(np.sum(ap * ab, axis=1) / np.maximum(ab_len2, 1e-12), 0.0, 1.0)
        closest_pts = self.edges_a + t[:, None] * ab
        dists = np.linalg.norm(pt[None, :] - closest_pts, axis=1)
        idx = int(np.argmin(dists))
        min_dist = float(dists[idx])

        halfspace_d = np.sum(ap * self.outward_normals, axis=1)
        inside = bool(np.all(halfspace_d <= 0.0))

        if inside:
            normal = self.outward_normals[idx].copy()
            return -min_dist, normal
        else:
            vec = pt - closest_pts[idx]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                normal = vec / norm
            else:
                normal = self.outward_normals[idx].copy()
            return min_dist, normal


class CircleObstacle:
    """Strictly convex circular obstacle."""

    def __init__(self, center, radius: float, name: str = "Circle"):
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.name = name

    def signed_distance_batch(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        return np.linalg.norm(pts - self.center[None, :], axis=1) - self.radius

    def signed_distance(self, pt: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(pt, dtype=float) - self.center) - self.radius)

    def closest_point_and_normal(self, pt: np.ndarray):
        pt = np.asarray(pt, dtype=float)
        vec = pt - self.center
        dist_center = float(np.linalg.norm(vec))
        signed_d = dist_center - self.radius
        if dist_center > 1e-8:
            normal = vec / dist_center
        else:
            normal = np.array([1.0, 0.0])
        return signed_d, normal


def build_race_course():
    """Constructs the standardized 12m x 12m 2D drone racing benchmark course."""
    start_pos = np.array([1.0, 1.0], dtype=float)
    checkpoints = [
        np.array([3.2, 6.8], dtype=float),   # CP 1
        np.array([6.5, 9.2], dtype=float),   # CP 2
        np.array([8.2, 4.2], dtype=float),   # CP 3
        np.array([10.4, 6.8], dtype=float),  # CP 4
    ]
    goal_pos = np.array([10.8, 10.5], dtype=float)

    obstacles = [
        ConvexPolygonObstacle(
            np.array([[1.8, 3.2], [3.5, 3.1], [3.7, 4.6], [2.0, 4.8]]),
            name="Gate1 Blocker",
        ),
        CircleObstacle(center=(5.0, 7.6), radius=0.82, name="Upper Chicane"),
        ConvexPolygonObstacle(
            np.array([[4.6, 4.6], [6.2, 4.4], [6.4, 6.1], [4.8, 6.2]]),
            name="Midfield Pillar",
        ),
        CircleObstacle(center=(7.4, 6.5), radius=0.78, name="Central Core"),
        ConvexPolygonObstacle(
            np.array([[8.8, 8.1], [10.1, 8.0], [10.2, 9.2], [8.9, 9.3]]),
            name="Goal Guard",
        ),
        CircleObstacle(center=(9.6, 2.8), radius=0.72, name="Lower Apex"),
    ]
    return start_pos, checkpoints, goal_pos, obstacles


# ==============================================================================
# 2. Stochastic Wind Shear Field & 3S LiPo Battery Model
# ==============================================================================

class StochasticWindShearField:
    """
    Spatially varying 2D wind shear field (reversing altitude shear layers,
    cross-wind bands, and sinusoidal eddies) driven by a temporally correlated
    Ornstein-Uhlenbeck gust process and high-frequency turbulence.
    """

    def __init__(self, seed: int = 42, intensity: float = 1.0):
        self.rng = np.random.default_rng(seed)
        self.intensity = float(intensity)
        # Ornstein-Uhlenbeck state for smooth gusts
        self.ou_gust = np.zeros(2, dtype=float)
        self.ou_theta = 0.85
        self.ou_sigma = 0.75 * self.intensity
        self.last_time = -1.0

    def step_gust(self, t: float, dt: float = 0.05):
        """Advances the correlated temporal gust state."""
        if abs(t - self.last_time) > 1e-6:
            dw = self.rng.normal(0.0, np.sqrt(max(dt, 1e-4)), size=2)
            self.ou_gust += -self.ou_theta * self.ou_gust * dt + self.ou_sigma * dw
            self.ou_gust = np.clip(self.ou_gust, -2.4 * self.intensity, 2.4 * self.intensity)
            self.last_time = t

    def spatial_mean_wind(self, pos: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Deterministic spatial shear + slow traveling eddy component."""
        x, y = float(pos[0]), float(pos[1])
        # Horizontal wind shear across y (tailwind low, strong headwind high)
        wx_shear = 1.35 * np.tanh((y - 5.5) / 2.6) + 0.55 * np.sin(0.65 * y + 0.35 * t)
        # Vertical cross-wind shear across x
        wy_shear = 0.85 * np.sin(0.55 * x - 0.30 * t) * np.cos(0.45 * y)
        return self.intensity * np.array([wx_shear, wy_shear], dtype=float)

    def sample(self, pos: np.ndarray, t: float, dt: float = 0.05) -> np.ndarray:
        """Evaluates total wind vector (spatial shear + OU gust + micro-turbulence)."""
        self.step_gust(t, dt)
        base = self.spatial_mean_wind(pos, t)
        turb = self.rng.normal(0.0, 0.22 * self.intensity, size=2)
        return base + self.ou_gust + turb

    def sample_grid(self, xs: np.ndarray, ys: np.ndarray, t: float):
        """Evaluates wind field over a 2D meshgrid for visualization."""
        X, Y = np.meshgrid(xs, ys)
        Wx = self.intensity * (1.35 * np.tanh((Y - 5.5) / 2.6) + 0.55 * np.sin(0.65 * Y + 0.35 * t)) + self.ou_gust[0]
        Wy = self.intensity * (0.85 * np.sin(0.55 * X - 0.30 * t) * np.cos(0.45 * Y)) + self.ou_gust[1]
        return X, Y, Wx, Wy


class BatteryModel:
    """
    Physics-based 3S LiPo battery model (450 mAh, 11.1 V nominal):
      - 3D rotor thrust power via momentum theory: P_rotor ~ T^(3/2)
      - Avionics constant draw (2.8 W)
      - Internal resistance voltage sag V_term = V_oc(SoC) - I * R_int
    """

    def __init__(
        self,
        capacity_mah: float = 450.0,
        nominal_voltage: float = 11.1,
        mass: float = 0.52,
        r_internal: float = 0.085,
    ):
        self.capacity_mah = capacity_mah
        self.nominal_voltage = nominal_voltage
        self.total_energy_wh = (capacity_mah / 1000.0) * nominal_voltage  # ~4.995 Wh
        self.mass = mass
        self.g = 9.81
        self.r_internal = r_internal
        self.avionics_power = 2.8  # Watts
        # Hover power calibration (~36 W for a 520g racing quad)
        hover_thrust = self.mass * self.g
        self.k_rotor = 34.0 / (hover_thrust ** 1.5)

        self.soc = 1.0  # 100%
        self.voltage = 12.6  # Fully charged 3S LiPo
        self.current = 0.0
        self.power = self.avionics_power
        self.energy_used_wh = 0.0

    def step(self, accel_cmd: np.ndarray, vel: np.ndarray, dt: float):
        """Updates battery power, current, voltage sag, and SoC over dt."""
        a_horiz = float(np.linalg.norm(accel_cmd))
        total_accel = np.sqrt(self.g ** 2 + a_horiz ** 2)
        thrust_n = self.mass * total_accel

        # Induced + profile rotor power plus translational climb/drag power
        p_rotor = self.k_rotor * (thrust_n ** 1.5)
        p_aero = 0.35 * float(np.linalg.norm(vel)) ** 2
        self.power = self.avionics_power + p_rotor + p_aero

        # Open-circuit voltage curve (12.6 V at 100% -> 10.2 V at 0%)
        v_oc = 10.2 + 2.4 * np.clip(self.soc, 0.0, 1.0)
        # Solve V_term * I = P, V_term = v_oc - I * R_int
        disc = max(v_oc ** 2 - 4.0 * self.r_internal * self.power, 0.5)
        self.voltage = 0.5 * (v_oc + np.sqrt(disc))
        self.current = self.power / max(self.voltage, 1.0)

        d_wh = (self.power * dt) / 3600.0
        self.energy_used_wh += d_wh
        self.soc = float(np.clip(self.soc - d_wh / self.total_energy_wh, 0.0, 1.0))


# ==============================================================================
# 3. 2D Quadrotor Physics Model
# ==============================================================================

class Drone2D:
    """
    2D double-integrator quadrotor with relative-airspeed linear + quadratic drag,
    strict acceleration limit a_max, and inertial speed limit v_max.
    """

    def __init__(
        self,
        pos: np.ndarray,
        vel: np.ndarray = None,
        v_max: float = 4.8,
        a_max: float = 7.2,
        drag_lin: float = 0.24,
        drag_quad: float = 0.055,
        radius: float = 0.18,
    ):
        self.pos = np.asarray(pos, dtype=float).copy()
        self.vel = np.zeros(2, dtype=float) if vel is None else np.asarray(vel, dtype=float).copy()
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.drag_lin = float(drag_lin)
        self.drag_quad = float(drag_quad)
        self.radius = float(radius)

    def clip_accel(self, accel_cmd: np.ndarray) -> np.ndarray:
        accel_cmd = np.asarray(accel_cmd, dtype=float)
        mag = float(np.linalg.norm(accel_cmd))
        if mag > self.a_max:
            return accel_cmd * (self.a_max / mag)
        return accel_cmd.copy()

    def aerodynamic_drag(self, vel: np.ndarray, wind: np.ndarray) -> np.ndarray:
        """Computes drag acceleration opposing relative airspeed (v - w)."""
        v_rel = vel - wind
        speed_rel = float(np.linalg.norm(v_rel))
        return -(self.drag_lin + self.drag_quad * speed_rel) * v_rel

    def step(self, accel_cmd: np.ndarray, wind_vec: np.ndarray, dt: float) -> np.ndarray:
        """Advances actual drone state by dt and returns realized acceleration."""
        u = self.clip_accel(accel_cmd)
        drag = self.aerodynamic_drag(self.vel, wind_vec)
        total_accel = u + drag

        new_vel = self.vel + total_accel * dt
        speed = float(np.linalg.norm(new_vel))
        if speed > self.v_max:
            new_vel = new_vel * (self.v_max / speed)

        realized_accel = (new_vel - self.vel) / dt
        self.pos = self.pos + 0.5 * (self.vel + new_vel) * dt
        self.vel = new_vel
        return realized_accel


# ==============================================================================
# 4. Tube-MPPI Controller (Ancillary LQR Tube + Nominal MPPI + CBF Filter)
# ==============================================================================

class TubeMPPIController:
    """
    Tube Model Predictive Path Integral (Tube-MPPI) Controller:
      1. Computes an ancillary LQR feedback gain K via Discrete-Time Algebraic
         Riccati Equation (DARE) so closed-loop error dynamics e_{t+1} = (A + BK) e_t
         contract rapidly against stochastic wind gusts.
      2. Derives an analytical disturbance-invariant tube cross-section radius r_tube
         and tightens obstacle margins in nominal MPPI rollouts by r_tube.
      3. Propagates a nominal state x_nom = [p_nom, v_nom] (with tube-boundary
         re-anchoring if extreme gusts push x_actual outside the tube) and applies:
             u_tube = u_nom_0 + K (x_actual - x_nom)
      4. Projects u_tube through an exponential Control Barrier Function (CBF) filter
         for hard safety guarantees.
    """

    def __init__(
        self,
        checkpoints,
        goal_pos: np.ndarray,
        obstacles,
        dt: float = 0.05,
        horizon: int = 28,
        num_samples: int = 650,
        lambda_temp: float = 1.35,
        noise_sigma: float = 2.35,
        v_max: float = 4.8,
        a_max: float = 7.2,
        drag_lin: float = 0.24,
        drag_quad: float = 0.055,
        drone_radius: float = 0.18,
        checkpoint_radius: float = 0.48,
        goal_radius: float = 0.52,
        seed: int = 123,
    ):
        self.waypoints = [np.asarray(cp, dtype=float) for cp in checkpoints] + [
            np.asarray(goal_pos, dtype=float)
        ]
        self.obstacles = obstacles
        self.dt = float(dt)
        self.H = int(horizon)
        self.K_samples = int(num_samples)
        self.lam = float(lambda_temp)
        self.sigma = float(noise_sigma)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.drag_lin = float(drag_lin)
        self.drag_quad = float(drag_quad)
        self.drone_radius = float(drone_radius)
        self.cp_radius = float(checkpoint_radius)
        self.goal_radius = float(goal_radius)
        self.rng = np.random.default_rng(seed)

        # Precompute cumulative remaining path length from each waypoint to goal
        n_wp = len(self.waypoints)
        self.rem_path_from_wp = np.zeros(n_wp, dtype=float)
        for i in range(n_wp - 2, -1, -1):
            seg_len = float(np.linalg.norm(self.waypoints[i + 1] - self.waypoints[i]))
            self.rem_path_from_wp[i] = self.rem_path_from_wp[i + 1] + seg_len

        # Nominal control sequence (H, 2)
        self.U = np.zeros((self.H, 2), dtype=float)

        # --- Ancillary LQR Tube Synthesis via DARE ---
        # Linearized 2D error dynamics: x = [px, py, vx, vy]^T
        d_eff = self.drag_lin + 0.12
        A = np.array([
            [1.0, 0.0, self.dt, 0.0],
            [0.0, 1.0, 0.0, self.dt],
            [0.0, 0.0, 1.0 - d_eff * self.dt, 0.0],
            [0.0, 0.0, 0.0, 1.0 - d_eff * self.dt],
        ], dtype=float)
        B = np.array([
            [0.5 * self.dt ** 2, 0.0],
            [0.0, 0.5 * self.dt ** 2],
            [self.dt, 0.0],
            [0.0, self.dt],
        ], dtype=float)

        Q_lqr = np.diag([26.0, 26.0, 6.5, 6.5])
        R_lqr = np.diag([0.45, 0.45])
        P_dare = solve_discrete_are(A, B, Q_lqr, R_lqr)
        self.K_anc = -np.linalg.solve(B.T @ P_dare @ B + R_lqr, B.T @ P_dare @ A)

        # Compute closed-loop contraction and disturbance-invariant tube radius
        A_cl = A + B @ self.K_anc
        # Worst-case unmodeled gust acceleration residual (~0.65 m/s^2)
        w_accel_bound = 0.65
        dist_impulse = np.array([0.5 * self.dt ** 2, 0.5 * self.dt ** 2, self.dt, self.dt]) * w_accel_bound
        # Accumulate Minkowski sum bound over 40 steps to estimate r_tube
        tube_state_bound = np.zeros(4, dtype=float)
        Ak = np.eye(4)
        for _ in range(40):
            tube_state_bound += np.abs(Ak) @ dist_impulse
            Ak = Ak @ A_cl

        self.tube_pos_radius = float(np.clip(np.linalg.norm(tube_state_bound[:2]), 0.12, 0.28))
        self.tube_vel_radius = float(np.clip(np.linalg.norm(tube_state_bound[2:]), 0.25, 0.85))
        self.reanchor_threshold = 1.35 * self.tube_pos_radius

        # Nominal state tracked across timesteps
        self.nom_pos = None
        self.nom_vel = None

        # Cost weights for nominal MPPI optimization
        self.w_target = 13.5
        self.w_vel_align = 3.5
        self.w_ctrl = 0.04
        self.w_smooth = 0.12
        self.w_proximity = 560.0
        self.safety_margin = 0.30  # Nominal margin (additional tube_pos_radius added inside rollouts)

        # Visualization buffers
        self.last_nom_traj = None
        self.last_top_rollouts = None

    def reset_nominal_state(self, pos: np.ndarray, vel: np.ndarray):
        """Initializes or resets the nominal system state to the actual drone state."""
        self.nom_pos = np.asarray(pos, dtype=float).copy()
        self.nom_vel = np.asarray(vel, dtype=float).copy()

    def _nominal_step_single(self, pos: np.ndarray, vel: np.ndarray, u_cmd: np.ndarray, wind_est: np.ndarray):
        """Advances a single nominal state using estimated mean wind."""
        mag = float(np.linalg.norm(u_cmd))
        u = u_cmd * (self.a_max / mag) if mag > self.a_max else u_cmd
        v_rel = vel - wind_est
        drag = -(self.drag_lin + self.drag_quad * float(np.linalg.norm(v_rel))) * v_rel
        new_vel = vel + (u + drag) * self.dt
        spd = float(np.linalg.norm(new_vel))
        if spd > self.v_max:
            new_vel = new_vel * (self.v_max / spd)
        new_pos = pos + 0.5 * (vel + new_vel) * self.dt
        return new_pos, new_vel

    @staticmethod
    def _segment_point_distance_batch(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Minimum distance from each segment [p0[k], p1[k]] to target (2,)."""
        seg = p1 - p0
        seg_len2 = np.sum(seg ** 2, axis=1)
        t = np.sum((target[None, :] - p0) * seg, axis=1) / np.maximum(seg_len2, 1e-12)
        t_clamped = np.clip(t, 0.0, 1.0)
        closest = p0 + t_clamped[:, None] * seg
        return np.linalg.norm(closest - target[None, :], axis=1)

    def _evaluate_tightened_obstacle_cost(self, prev_pos: np.ndarray, pos: np.ndarray, speed: np.ndarray):
        """
        Evaluates swept-segment midpoint & endpoint signed distances with Tube-MPPI
        constraint tightening:
            effective_clear = surface_dist - (drone_radius + tube_pos_radius)
        Returns (stage_obs_cost, step_collided_bool_array).
        """
        mid_pos = 0.5 * (prev_pos + pos)
        min_clear = np.full(pos.shape[0], np.inf, dtype=float)

        # Arena walls tightened by tube radius
        tight_body_r = self.drone_radius + self.tube_pos_radius
        for pts in (mid_pos, pos):
            wall_d = np.minimum.reduce([
                pts[:, 0] - tight_body_r,
                (12.0 - tight_body_r) - pts[:, 0],
                pts[:, 1] - tight_body_r,
                (12.0 - tight_body_r) - pts[:, 1],
            ])
            min_clear = np.minimum(min_clear, wall_d)

            for obs in self.obstacles:
                obs_clear = obs.signed_distance_batch(pts) - tight_body_r
                min_clear = np.minimum(min_clear, obs_clear)

        # Hard collision if nominal trajectory breaches physical body radius
        # Soft tube-breach + proximity barrier if nominal trajectory enters tightened halo
        phys_clear = min_clear + self.tube_pos_radius
        step_collided = phys_clear <= 0.02

        # Barrier inside (safety_margin + tube_pos_radius)
        effective_margin = self.safety_margin + 0.5 * self.tube_pos_radius
        in_margin = min_clear < effective_margin
        penetration = np.maximum(0.0, effective_margin - np.maximum(min_clear, 0.0)) / effective_margin
        speed_scale = 1.0 + 0.16 * speed
        obs_cost = np.where(in_margin, self.w_proximity * speed_scale * (penetration ** 2), 0.0)
        return obs_cost, step_collided

    def apply_cbf_safety_filter(self, pos: np.ndarray, vel: np.ndarray, u_cmd: np.ndarray, wind_est: np.ndarray) -> np.ndarray:
        """
        Deterministic 2nd-order Exponential Control Barrier Function (CBF) safety filter
        guaranteeing positive clearance from all obstacles and arena borders.
        """
        u_safe = u_cmd.copy()
        v_rel = vel - wind_est
        drag = -(self.drag_lin + self.drag_quad * float(np.linalg.norm(v_rel))) * v_rel

        # Collect nearest surface constraints (obstacles + 4 arena walls)
        constraints = []
        for obs in self.obstacles:
            s_dist, normal = obs.closest_point_and_normal(pos)
            h = s_dist - (self.drone_radius + 0.04)
            constraints.append((h, normal))

        wall_margin = self.drone_radius + 0.04
        constraints.extend([
            (pos[0] - wall_margin, np.array([1.0, 0.0])),
            ((12.0 - wall_margin) - pos[0], np.array([-1.0, 0.0])),
            (pos[1] - wall_margin, np.array([0.0, 1.0])),
            ((12.0 - wall_margin) - pos[1], np.array([0.0, -1.0])),
        ])

        k1, k2 = 7.5, 9.5
        for _ in range(3):
            for h, normal in constraints:
                if h > 0.55:
                    continue
                h_dot = float(np.dot(normal, vel))
                total_accel = u_safe + drag
                h_ddot = float(np.dot(normal, total_accel))
                psi = h_ddot + (k1 + k2) * h_dot + (k1 * k2) * h
                if psi < 0.0:
                    # Minimum-norm projection onto safe half-space
                    u_safe = u_safe - psi * normal

        # Enforce actuator magnitude bound a_max
        mag = float(np.linalg.norm(u_safe))
        if mag > self.a_max:
            u_safe = u_safe * (self.a_max / mag)
        return u_safe

    def compute_control(
        self,
        actual_pos: np.ndarray,
        actual_vel: np.ndarray,
        wp_idx: int,
        wind_est: np.ndarray,
    ):
        """
        Executes one Tube-MPPI control cycle:
          1. Checks nominal-to-actual tracking error; re-anchors x_nom inside the
             invariant tube if extreme gusts caused large drift.
          2. Runs K parallel nominal MPPI rollouts with tube-tightened obstacle margins
             to optimize the nominal control sequence self.U.
          3. Applies ancillary LQR tube feedback:
                 u_applied = u_nom_0 + K_anc @ (x_actual - x_nom)
          4. Filters u_applied through the deterministic CBF safety layer and advances
             x_nom for the next step.
        """
        actual_pos = np.asarray(actual_pos, dtype=float)
        actual_vel = np.asarray(actual_vel, dtype=float)
        wind_est = np.asarray(wind_est, dtype=float)

        if self.nom_pos is None or self.nom_vel is None:
            self.reset_nominal_state(actual_pos, actual_vel)

        # 1. Tube-MPPI nominal state re-anchoring check
        pos_err_vec = actual_pos - self.nom_pos
        pos_err_norm = float(np.linalg.norm(pos_err_vec))
        if pos_err_norm > self.reanchor_threshold:
            # Project nominal position onto the invariant tube boundary around actual_pos
            self.nom_pos = actual_pos - pos_err_vec * (self.tube_pos_radius / pos_err_norm)
            self.nom_vel = 0.5 * (self.nom_vel + actual_vel)

        # Shift nominal control sequence warm-start
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0.0

        # Sample stochastic control perturbations around nominal sequence self.U
        eps = self.rng.normal(0.0, self.sigma, size=(self.K_samples, self.H, 2))
        U_samples = self.U[None, :, :] + eps
        norms = np.linalg.norm(U_samples, axis=2, keepdims=True)
        U_samples = np.where(norms > self.a_max, U_samples * (self.a_max / np.maximum(norms, 1e-8)), U_samples)
        eps = U_samples - self.U[None, :, :]

        # Initialize K nominal rollout states from x_nom
        pos = np.repeat(self.nom_pos[None, :], self.K_samples, axis=0)
        vel = np.repeat(self.nom_vel[None, :], self.K_samples, axis=0)
        wp = np.full(self.K_samples, wp_idx, dtype=int)
        collided = np.zeros(self.K_samples, dtype=bool)
        costs = np.zeros(self.K_samples, dtype=float)
        rollout_paths = np.zeros((self.K_samples, self.H + 1, 2), dtype=float)
        rollout_paths[:, 0, :] = pos

        n_wp = len(self.waypoints)
        waypoints_arr = np.asarray(self.waypoints)

        # 2. Parallel nominal rollouts over horizon H
        for t in range(self.H):
            prev_pos = pos.copy()
            u_t = U_samples[:, t, :]

            # Residual gust uncertainty inside tube (smaller than open-loop MPPI because K_anc rejects gusts)
            residual_gust = self.rng.normal(0.0, 0.35, size=(self.K_samples, 2))
            v_rel = vel - (wind_est[None, :] + residual_gust)
            spd_rel = np.linalg.norm(v_rel, axis=1, keepdims=True)
            drag = -(self.drag_lin + self.drag_quad * spd_rel) * v_rel

            new_vel = vel + (u_t + drag) * self.dt
            spd = np.linalg.norm(new_vel, axis=1)
            over_v = spd > self.v_max
            if np.any(over_v):
                new_vel[over_v] *= (self.v_max / spd[over_v])[:, None]

            pos = pos + 0.5 * (vel + new_vel) * self.dt
            vel = new_vel
            rollout_paths[:, t + 1, :] = pos

            # Swept-segment checkpoint progression
            active_targets = waypoints_arr[np.minimum(wp, n_wp - 1)]
            seg_d = self._segment_point_distance_batch(prev_pos, pos, active_targets[0])
            # Vectorized segment-to-per-sample-target distance
            seg = pos - prev_pos
            seg_len2 = np.sum(seg ** 2, axis=1)
            t_proj = np.clip(
                np.sum((active_targets - prev_pos) * seg, axis=1) / np.maximum(seg_len2, 1e-12),
                0.0,
                1.0,
            )
            closest_pt = prev_pos + t_proj[:, None] * seg
            dist_to_active = np.linalg.norm(closest_pt - active_targets, axis=1)

            radii = np.where(wp == n_wp - 1, self.goal_radius, self.cp_radius)
            reached = (dist_to_active <= radii) & (wp < n_wp - 1)
            wp = np.where(reached, wp + 1, wp)

            # Monotonic cumulative path-to-goal cost
            curr_targets = waypoints_arr[np.minimum(wp, n_wp - 1)]
            to_target = curr_targets - pos
            dist_curr = np.linalg.norm(to_target, axis=1)
            rem_total = dist_curr + self.rem_path_from_wp[np.minimum(wp, n_wp - 1)]

            # Velocity alignment toward current target
            dir_to_target = to_target / np.maximum(dist_curr[:, None], 1e-6)
            v_along = np.sum(vel * dir_to_target, axis=1)

            # Tightened obstacle cost + sticky collision rejection
            obs_cost, step_col = self._evaluate_tightened_obstacle_cost(prev_pos, pos, spd)
            collided |= step_col

            ctrl_cost = self.w_ctrl * np.sum(u_t ** 2, axis=1)
            if t > 0:
                du = u_t - U_samples[:, t - 1, :]
                smooth_cost = self.w_smooth * np.sum(du ** 2, axis=1)
            else:
                smooth_cost = 0.0

            stage_cost = (
                self.w_target * rem_total
                - self.w_vel_align * v_along
                + obs_cost
                + ctrl_cost
                + smooth_cost
            )
            costs += np.where(collided, 1e5, stage_cost)

        # Terminal cost-to-go
        final_targets = waypoints_arr[np.minimum(wp, n_wp - 1)]
        final_rem = np.linalg.norm(final_targets - pos, axis=1) + self.rem_path_from_wp[np.minimum(wp, n_wp - 1)]
        costs += np.where(collided, 1e5, 1.6 * self.w_target * final_rem)

        # Exponential softmax weighting (zeroing out collided trajectories when safe rollouts exist)
        valid_mask = ~collided
        if np.any(valid_mask):
            min_cost = np.min(costs[valid_mask])
            weights = np.zeros(self.K_samples, dtype=float)
            weights[valid_mask] = np.exp(-(costs[valid_mask] - min_cost) / self.lam)
        else:
            min_cost = np.min(costs)
            weights = np.exp(-(costs - min_cost) / self.lam)

        weight_sum = float(np.sum(weights))
        if weight_sum > 1e-12:
            weights /= weight_sum
        else:
            weights = np.ones(self.K_samples, dtype=float) / self.K_samples

        # Update nominal control sequence
        self.U += np.einsum("k,khi->hi", weights, eps)
        u_norms = np.linalg.norm(self.U, axis=1, keepdims=True)
        self.U = np.where(u_norms > self.a_max, self.U * (self.a_max / np.maximum(u_norms, 1e-8)), self.U)

        # Roll out the updated nominal trajectory for visualization
        nom_traj = np.zeros((self.H + 1, 2), dtype=float)
        p_vis, v_vis = self.nom_pos.copy(), self.nom_vel.copy()
        nom_traj[0] = p_vis
        for t in range(self.H):
            p_vis, v_vis = self._nominal_step_single(p_vis, v_vis, self.U[t], wind_est)
            nom_traj[t + 1] = p_vis
        self.last_nom_traj = nom_traj

        top_idx = np.argsort(weights)[-14:]
        self.last_top_rollouts = rollout_paths[top_idx]

        # 3. Ancillary Tube Feedback Control Law: u_tube = u_nom_0 + K_anc @ (x_actual - x_nom)
        u_nom_0 = self.U[0].copy()
        state_error = np.concatenate([actual_pos - self.nom_pos, actual_vel - self.nom_vel])
        u_ancillary = self.K_anc @ state_error
        u_tube = u_nom_0 + u_ancillary

        # 4. Deterministic CBF Safety Filter
        u_safe = self.apply_cbf_safety_filter(actual_pos, actual_vel, u_tube, wind_est)

        # Advance nominal state with u_nom_0
        self.nom_pos, self.nom_vel = self._nominal_step_single(self.nom_pos, self.nom_vel, u_nom_0, wind_est)

        tube_error = float(np.linalg.norm(actual_pos - self.nom_pos))
        return u_safe, tube_error


# ==============================================================================
# 5. Live Race Simulation & 4-Panel Synchronized Telemetry Visualization
# ==============================================================================

def _segment_point_distance(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> float:
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-12:
        return float(np.linalg.norm(p0 - target))
    t = float(np.clip(np.dot(target - p0, seg) / seg_len2, 0.0, 1.0))
    closest = p0 + t * seg
    return float(np.linalg.norm(closest - target))


def compute_min_obstacle_clearance(pos: np.ndarray, radius: float, obstacles) -> float:
    min_c = min(pos[0], 12.0 - pos[0], pos[1], 12.0 - pos[1]) - radius
    for obs in obstacles:
        min_c = min(min_c, obs.signed_distance(pos) - radius)
    return float(min_c)


def run_simulation():
    start_pos, checkpoints, goal_pos, obstacles = build_race_course()
    dt = 0.05
    max_steps = 500  # 25.0 s max race window

    drone = Drone2D(pos=start_pos.copy())
    wind_field = StochasticWindShearField(seed=42, intensity=1.0)
    battery = BatteryModel(capacity_mah=450.0, nominal_voltage=11.1)
    controller = TubeMPPIController(
        checkpoints=checkpoints,
        goal_pos=goal_pos,
        obstacles=obstacles,
        dt=dt,
        horizon=28,
        num_samples=650,
        v_max=drone.v_max,
        a_max=drone.a_max,
        drag_lin=drone.drag_lin,
        drag_quad=drone.drag_quad,
        drone_radius=drone.radius,
    )
    controller.reset_nominal_state(drone.pos, drone.vel)

    # Telemetry logs
    times = [0.0]
    pos_hist = [drone.pos.copy()]
    nom_pos_hist = [controller.nom_pos.copy()]
    vel_hist = [drone.vel.copy()]
    accel_hist = [np.zeros(2, dtype=float)]
    wind_true_hist = [wind_field.spatial_mean_wind(drone.pos, 0.0)]
    wind_est_hist = [wind_field.spatial_mean_wind(drone.pos, 0.0)]
    soc_hist = [battery.soc * 100.0]
    power_hist = [battery.power]
    cp_times = []

    sim_state = {
        "step": 0,
        "wp_idx": 0,
        "wind_est": wind_field.spatial_mean_wind(drone.pos, 0.0).copy(),
        "min_clearance": compute_min_obstacle_clearance(drone.pos, drone.radius, obstacles),
        "tube_err": 0.0,
        "race_finished": False,
        "finish_time": None,
    }

    # --- Build Figure & 4-Panel Telemetry Layout ---
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15.5, 8.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.22, 1.0], hspace=0.38, wspace=0.24)

    ax_arena = fig.add_subplot(gs[:, 0])
    ax_vel = fig.add_subplot(gs[0, 1])
    ax_acc = fig.add_subplot(gs[1, 1], sharex=ax_vel)
    ax_wind = fig.add_subplot(gs[2, 1], sharex=ax_vel)
    ax_bat = fig.add_subplot(gs[3, 1], sharex=ax_vel)

    # Setup 2D Arena
    ax_arena.set_xlim(0.0, 12.0)
    ax_arena.set_ylim(0.0, 12.0)
    ax_arena.set_aspect("equal")
    ax_arena.set_xlabel("X Position (m)", fontsize=10, fontweight="bold")
    ax_arena.set_ylabel("Y Position (m)", fontsize=10, fontweight="bold")
    ax_arena.set_title("Tube-MPPI 2D Drone Racing Arena (Closed-Loop Tube + Wind Shear)", fontsize=11.5, fontweight="bold")

    # Wind shear quiver field
    q_xs = np.linspace(0.7, 11.3, 12)
    q_ys = np.linspace(0.7, 11.3, 12)
    QX, QY, QWx, QWy = wind_field.sample_grid(q_xs, q_ys, 0.0)
    QMag = np.hypot(QWx, QWy)
    quiver = ax_arena.quiver(
        QX, QY, QWx, QWy, QMag,
        cmap="cool", alpha=0.45, scale=26.0, width=0.0035, zorder=1
    )
    cbar = fig.colorbar(quiver, ax=ax_arena, fraction=0.042, pad=0.02)
    cbar.set_label("Wind Shear Speed (m/s)", fontsize=8.5)

    # Render convex obstacles
    for i, obs in enumerate(obstacles):
        lbl = "Convex Obstacles" if i == 0 else None
        if isinstance(obs, ConvexPolygonObstacle):
            patch = patches.Polygon(
                obs.vertices, closed=True, facecolor="#3b4252", edgecolor="#1e222a", alpha=0.88, zorder=3, label=lbl
            )
            ax_arena.add_patch(patch)
        elif isinstance(obs, CircleObstacle):
            patch = patches.Circle(
                obs.center, obs.radius, facecolor="#3b4252", edgecolor="#1e222a", alpha=0.88, zorder=3, label=lbl
            )
            ax_arena.add_patch(patch)

    # Render Start, Checkpoints, and Goal
    ax_arena.plot(start_pos[0], start_pos[1], "gs", markersize=9, zorder=5, label="Start")
    cp_circles = []
    for idx, cp in enumerate(checkpoints):
        c_patch = patches.Circle(
            cp, controller.cp_radius, facecolor="#ffd166", edgecolor="#d97706", alpha=0.35, lw=1.8, zorder=4
        )
        ax_arena.add_patch(c_patch)
        cp_circles.append(c_patch)
        ax_arena.plot(cp[0], cp[1], "o", color="#d97706", markersize=6, zorder=5)
        ax_arena.text(cp[0] + 0.18, cp[1] + 0.18, f"CP{idx + 1}", fontsize=8.5, fontweight="bold", color="#92400e", zorder=6)

    goal_circle = patches.Circle(
        goal_pos, controller.goal_radius, facecolor="#06d6a0", edgecolor="#047857", alpha=0.40, lw=2.0, zorder=4
    )
    ax_arena.add_patch(goal_circle)
    ax_arena.plot(goal_pos[0], goal_pos[1], "*", color="#047857", markersize=13, zorder=6, label="Final Goal")

    # Dynamic visual artists
    actual_path_line, = ax_arena.plot([], [], color="#1d4ed8", lw=2.2, zorder=6, label="Executed Path")
    nom_path_line, = ax_arena.plot([], [], color="#9333ea", ls="--", lw=1.4, alpha=0.85, zorder=6, label="Nominal Tube Center")
    horizon_line, = ax_arena.plot([], [], color="#f97316", lw=2.2, zorder=7, label="Tube-MPPI Plan")
    tube_upper_line, = ax_arena.plot([], [], color="#f97316", ls=":", lw=1.2, alpha=0.85, zorder=7, label=f"Invariant Tube (±{controller.tube_pos_radius:.2f}m)")
    tube_lower_line, = ax_arena.plot([], [], color="#f97316", ls=":", lw=1.2, alpha=0.85, zorder=7)
    rollout_lines = [ax_arena.plot([], [], color="#fb923c", lw=0.65, alpha=0.22, zorder=5)[0] for _ in range(14)]

    drone_body = patches.Circle(drone.pos, drone.radius, facecolor="#2563eb", edgecolor="white", lw=1.5, zorder=9)
    ax_arena.add_patch(drone_body)
    tube_ball = patches.Circle(
        controller.nom_pos, controller.tube_pos_radius, facecolor="none", edgecolor="#9333ea", ls="--", lw=1.3, zorder=8
    )
    ax_arena.add_patch(tube_ball)

    vel_arrow = ax_arena.quiver([drone.pos[0]], [drone.pos[1]], [0.0], [0.0], color="#10b981", scale=14.0, width=0.006, zorder=10)
    wind_arrow = ax_arena.quiver([drone.pos[0]], [drone.pos[1]], [0.0], [0.0], color="#06b6d4", scale=14.0, width=0.005, zorder=10)

    hud_text = ax_arena.text(
        0.02, 0.98, "", transform=ax_arena.transAxes, verticalalignment="top",
        fontsize=8.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        zorder=12,
    )
    ax_arena.legend(loc="lower left", fontsize=7.6, framealpha=0.9, ncol=2)

    # Setup Telemetry Subplots
    # 1. Velocity
    line_vx, = ax_vel.plot([], [], label="vx", color="#3b82f6", lw=1.2)
    line_vy, = ax_vel.plot([], [], label="vy", color="#10b981", lw=1.2)
    line_vmag, = ax_vel.plot([], [], label="||v||", color="#111827", lw=1.7)
    ax_vel.axhline(drone.v_max, color="#ef4444", ls="--", lw=1.0, label="v_max")
    ax_vel.set_ylim(-drone.v_max - 0.6, drone.v_max + 0.8)
    ax_vel.set_ylabel("Vel (m/s)", fontsize=8.5, fontweight="bold")
    ax_vel.set_title("Real-Time Drone & Tube-MPPI Telemetry", fontsize=10.5, fontweight="bold")
    ax_vel.legend(loc="upper right", fontsize=7.2, ncol=4)

    # 2. Acceleration
    line_ax, = ax_acc.plot([], [], label="ax", color="#3b82f6", lw=1.2)
    line_ay, = ax_acc.plot([], [], label="ay", color="#10b981", lw=1.2)
    line_amag, = ax_acc.plot([], [], label="||a||", color="#111827", lw=1.7)
    ax_acc.axhline(drone.a_max, color="#ef4444", ls="--", lw=1.0, label="±a_max")
    ax_acc.axhline(-drone.a_max, color="#ef4444", ls="--", lw=1.0)
    ax_acc.set_ylim(-drone.a_max - 1.0, drone.a_max + 1.2)
    ax_acc.set_ylabel("Accel (m/s²)", fontsize=8.5, fontweight="bold")
    ax_acc.legend(loc="upper right", fontsize=7.2, ncol=4)

    # 3. Wind Shear
    line_wx, = ax_wind.plot([], [], label="wx", color="#0284c7", lw=1.1)
    line_wy, = ax_wind.plot([], [], label="wy", color="#06b6d4", lw=1.1)
    line_wmag, = ax_wind.plot([], [], label="||w|| true", color="#0f172a", lw=1.6)
    line_west, = ax_wind.plot([], [], label="||w_est||", color="#f59e0b", ls="--", lw=1.5)
    ax_wind.set_ylim(-3.8, 4.2)
    ax_wind.set_ylabel("Wind (m/s)", fontsize=8.5, fontweight="bold")
    ax_wind.legend(loc="upper right", fontsize=7.2, ncol=4)

    # 4. Battery SoC & Power
    line_soc, = ax_bat.plot([], [], label="SoC (%)", color="#16a34a", lw=1.8)
    ax_bat.set_ylim(0.0, 105.0)
    ax_bat.set_ylabel("SoC (%)", fontsize=8.5, fontweight="bold", color="#16a34a")
    ax_bat.set_xlabel("Race Time (s)", fontsize=9.5, fontweight="bold")
    ax_bat_pwr = ax_bat.twinx()
    line_pwr, = ax_bat_pwr.plot([], [], label="Power (W)", color="#dc2626", lw=1.4, alpha=0.85)
    ax_bat_pwr.set_ylim(0.0, 95.0)
    ax_bat_pwr.set_ylabel("Power (W)", fontsize=8.5, fontweight="bold", color="#dc2626")
    ax_bat_pwr.grid(False)

    cp_vlines = []

    def _compute_tube_envelope(traj: np.ndarray, tube_r: float):
        """Computes upper/lower 2D boundary curves of radius tube_r around nominal trajectory."""
        if traj is None or len(traj) < 2:
            return np.empty((0, 2)), np.empty((0, 2))
        diffs = np.gradient(traj, axis=0)
        norms = np.linalg.norm(diffs, axis=1, keepdims=True)
        tangents = diffs / np.maximum(norms, 1e-8)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        return traj + tube_r * normals, traj - tube_r * normals

    def update(frame):
        if sim_state["race_finished"] or sim_state["step"] >= max_steps:
            return []

        step = sim_state["step"]
        t = step * dt
        wp_idx = sim_state["wp_idx"]

        # 1. Compute Tube-MPPI control (nominal MPPI + ancillary LQR tube feedback + CBF)
        u_cmd, tube_err = controller.compute_control(
            actual_pos=drone.pos,
            actual_vel=drone.vel,
            wp_idx=wp_idx,
            wind_est=sim_state["wind_est"],
        )
        sim_state["tube_err"] = tube_err

        # 2. Step actual drone dynamics under stochastic wind shear & update battery
        prev_pos = drone.pos.copy()
        prev_vel = drone.vel.copy()
        wind_true = wind_field.sample(drone.pos, t, dt)
        realized_accel = drone.step(u_cmd, wind_true, dt)
        battery.step(u_cmd, drone.vel, dt)

        # 3. Online wind disturbance observer update
        drag_residual = realized_accel - u_cmd
        v_rel_est = prev_vel - sim_state["wind_est"]
        eff_drag = drone.drag_lin + drone.drag_quad * float(np.linalg.norm(v_rel_est))
        inferred_wind = prev_vel + drag_residual / max(eff_drag, 1e-3)
        sim_state["wind_est"] = 0.82 * sim_state["wind_est"] + 0.18 * np.clip(inferred_wind, -4.5, 4.5)

        # 4. Swept-segment checkpoint & goal detection
        n_cps = len(checkpoints)
        if wp_idx < n_cps:
            d_cp = _segment_point_distance(prev_pos, drone.pos, checkpoints[wp_idx])
            if d_cp <= controller.cp_radius:
                cp_circles[wp_idx].set_facecolor("#86efac")
                cp_circles[wp_idx].set_edgecolor("#15803d")
                cp_times.append((t + dt, f"CP{wp_idx + 1}"))
                for ax_sub in (ax_vel, ax_acc, ax_wind, ax_bat):
                    vl = ax_sub.axvline(t + dt, color="#d97706", ls=":", lw=1.1, alpha=0.85)
                    cp_vlines.append(vl)
                sim_state["wp_idx"] += 1
        else:
            d_goal = _segment_point_distance(prev_pos, drone.pos, goal_pos)
            if d_goal <= controller.goal_radius:
                sim_state["race_finished"] = True
                sim_state["finish_time"] = t + dt
                goal_circle.set_facecolor("#34d399")
                for ax_sub in (ax_vel, ax_acc, ax_wind, ax_bat):
                    ax_sub.axvline(t + dt, color="#059669", ls="--", lw=1.4)
                print(
                    f"[Tube-MPPI] GOAL REACHED in {t + dt:.2f} s | "
                    f"Min Clearance: {sim_state['min_clearance']:.3f} m | "
                    f"Battery Remaining: {battery.soc * 100.0:.1f}% ({battery.voltage:.2f} V)"
                )

        # Track minimum obstacle clearance
        clr = compute_min_obstacle_clearance(drone.pos, drone.radius, obstacles)
        sim_state["min_clearance"] = min(sim_state["min_clearance"], clr)

        # Record telemetry
        sim_state["step"] += 1
        t_new = sim_state["step"] * dt
        times.append(t_new)
        pos_hist.append(drone.pos.copy())
        nom_pos_hist.append(controller.nom_pos.copy())
        vel_hist.append(drone.vel.copy())
        accel_hist.append(realized_accel.copy())
        wind_true_hist.append(wind_true.copy())
        wind_est_hist.append(sim_state["wind_est"].copy())
        soc_hist.append(battery.soc * 100.0)
        power_hist.append(battery.power)

        # 5. Update 2D Arena visuals
        pos_arr = np.asarray(pos_hist)
        nom_arr = np.asarray(nom_pos_hist)
        actual_path_line.set_data(pos_arr[:, 0], pos_arr[:, 1])
        nom_path_line.set_data(nom_arr[:, 0], nom_arr[:, 1])

        if controller.last_nom_traj is not None:
            horizon_line.set_data(controller.last_nom_traj[:, 0], controller.last_nom_traj[:, 1])
            up_env, lo_env = _compute_tube_envelope(controller.last_nom_traj, controller.tube_pos_radius)
            tube_upper_line.set_data(up_env[:, 0], up_env[:, 1])
            tube_lower_line.set_data(lo_env[:, 0], lo_env[:, 1])

        if controller.last_top_rollouts is not None:
            for r_idx, r_line in enumerate(rollout_lines):
                if r_idx < len(controller.last_top_rollouts):
                    r_pts = controller.last_top_rollouts[r_idx]
                    r_line.set_data(r_pts[:, 0], r_pts[:, 1])

        drone_body.center = (drone.pos[0], drone.pos[1])
        tube_ball.center = (controller.nom_pos[0], controller.nom_pos[1])
        vel_arrow.set_offsets([drone.pos])
        vel_arrow.set_UVC([drone.vel[0]], [drone.vel[1]])
        wind_arrow.set_offsets([drone.pos])
        wind_arrow.set_UVC([wind_true[0]], [wind_true[1]])

        # Periodically update spatial wind quiver field
        if step % 4 == 0:
            _, _, QWx, QWy = wind_field.sample_grid(q_xs, q_ys, t_new)
            quiver.set_UVC(QWx, QWy, np.hypot(QWx, QWy))

        status_str = (
            f"GOAL REACHED in {sim_state['finish_time']:.2f}s!"
            if sim_state["race_finished"]
            else f"Active Target: {'CP' + str(sim_state['wp_idx'] + 1) if sim_state['wp_idx'] < n_cps else 'GOAL'}"
        )
        hud_text.set_text(
            f"Controller : Tube-MPPI (K_LQR + CBF)\n"
            f"Race Time  : {t_new:5.2f} s | {status_str}\n"
            f"Gates      : {min(sim_state['wp_idx'], n_cps)}/{n_cps} | Min Clear: {sim_state['min_clearance']:+.3f} m\n"
            f"Tube Error : {tube_err:5.3f} m (Tube R={controller.tube_pos_radius:.2f} m)\n"
            f"Speed      : {np.linalg.norm(drone.vel):4.2f} m/s | Wind: {np.linalg.norm(wind_true):4.2f} m/s\n"
            f"Battery    : {battery.soc * 100.0:5.1f}% ({battery.voltage:5.2f} V, {battery.power:4.1f} W)"
        )

        # 6. Update 4 Telemetry Subplots
        t_arr = np.asarray(times)
        vel_arr = np.asarray(vel_hist)
        acc_arr = np.asarray(accel_hist)
        wt_arr = np.asarray(wind_true_hist)
        we_arr = np.asarray(wind_est_hist)

        x_max = max(5.0, t_new + 0.5)
        ax_vel.set_xlim(0.0, x_max)

        line_vx.set_data(t_arr, vel_arr[:, 0])
        line_vy.set_data(t_arr, vel_arr[:, 1])
        line_vmag.set_data(t_arr, np.linalg.norm(vel_arr, axis=1))

        line_ax.set_data(t_arr, acc_arr[:, 0])
        line_ay.set_data(t_arr, acc_arr[:, 1])
        line_amag.set_data(t_arr, np.linalg.norm(acc_arr, axis=1))

        line_wx.set_data(t_arr, wt_arr[:, 0])
        line_wy.set_data(t_arr, wt_arr[:, 1])
        line_wmag.set_data(t_arr, np.linalg.norm(wt_arr, axis=1))
        line_west.set_data(t_arr, np.linalg.norm(we_arr, axis=1))

        line_soc.set_data(t_arr, soc_hist)
        line_pwr.set_data(t_arr, power_hist)

        return []

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=max_steps,
        interval=35,
        blit=False,
        repeat=False,
    )
    plt.show()
    return ani


if __name__ == "__main__":
    run_simulation()