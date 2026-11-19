"""
2D Drone Racing Simulation with Manual Keyboard Operation.

This script preserves the exact 2D drone racing environment, convex obstacles,
stochastic wind shear field, battery consumption model, speed/acceleration limits,
and live telemetry visualization while allowing real-time manual pilot control
via keyboard (Arrow keys or WASD).

Controls:
    W / Up Arrow    : Accelerate +Y (North)
    S / Down Arrow  : Accelerate -Y (South)
    A / Left Arrow  : Accelerate -X (West)
    D / Right Arrow : Accelerate +X (East)
    Space           : Active velocity braking (damping)
    R               : Reset race from Start

Dependencies:
    pip install numpy matplotlib
"""

import sys
import numpy as np
import matplotlib as mpl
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
    gusts, and fast stochastic turbulence fluctuations.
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
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.gust_state = np.array([0.4, -0.3, 0.0], dtype=float)

    def reset(self) -> None:
        """Resets the stochastic wind generator to its initial state."""
        self.rng = np.random.default_rng(self.seed)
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
        self.initial_soc = float(np.clip(initial_soc, 0.0, 1.0))

        self.nominal_voltage = 3.7 * num_cells
        self.total_energy_j = self.capacity_ah * self.nominal_voltage * 3600.0
        self.reset()

    def reset(self) -> None:
        """Resets battery charge and electrical telemetry."""
        self.soc = self.initial_soc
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
        """Updates battery state over timestep dt given commanded acceleration u_cmd."""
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
# 2. 2D Drone Dynamics Model (Enforcing v_max & a_max Limits)
# ==============================================================================

class Drone2D:
    """
    2D Point-Mass Double-Integrator Drone Dynamics with relative-airspeed
    aerodynamic drag (linear + quadratic) and strict acceleration/velocity limits.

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
        """Advances a batch of states forward by dt under thrust and wind limits."""
        # Enforce component-wise and magnitude acceleration limit a_max
        u_clipped = np.clip(controls, -self.a_max, self.a_max)
        u_norms = np.linalg.norm(u_clipped, axis=1, keepdims=True)
        u_scale = np.minimum(1.0, self.a_max / np.maximum(u_norms, 1e-8))
        u_clipped = u_clipped * u_scale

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

        # Enforce maximum inertial speed limit v_max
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
# 3. Manual Keyboard Pilot Controller
# ==============================================================================

class KeyboardPilotController:
    """
    Translates active keyboard presses (Arrow keys / WASD / Space) into
    commanded horizontal accelerations bounded by the drone's a_max limit.
    """

    def __init__(self, drone: Drone2D):
        self.drone = drone
        self.pressed_keys = set()
        self.drone_radius = 0.18

    @staticmethod
    def _normalize_key(key: str) -> str:
        if key is None:
            return ""
        k = key.lower().strip()
        aliases = {
            "w": "up",
            "up": "up",
            "s": "down",
            "down": "down",
            "a": "left",
            "left": "left",
            "d": "right",
            "right": "right",
            " ": "brake",
            "space": "brake",
        }
        return aliases.get(k, k)

    def on_key_press(self, key: str) -> None:
        norm = self._normalize_key(key)
        if norm:
            self.pressed_keys.add(norm)

    def on_key_release(self, key: str) -> None:
        norm = self._normalize_key(key)
        self.pressed_keys.discard(norm)

    def clear_keys(self) -> None:
        self.pressed_keys.clear()

    def compute_control(self, state: np.ndarray) -> np.ndarray:
        """
        Computes commanded acceleration [ax, ay] in m/s^2 from held keys,
        strictly respecting [-a_max, a_max] and Euclidean norm <= a_max.
        """
        ax = 0.0
        ay = 0.0

        if "left" in self.pressed_keys:
            ax -= 1.0
        if "right" in self.pressed_keys:
            ax += 1.0
        if "down" in self.pressed_keys:
            ay -= 1.0
        if "up" in self.pressed_keys:
            ay += 1.0

        dir_vec = np.array([ax, ay], dtype=float)
        norm = float(np.linalg.norm(dir_vec))

        if norm > 1e-8:
            # Normalize diagonal thrust so total thrust acceleration never exceeds a_max
            u_cmd = (dir_vec / norm) * self.drone.a_max
        elif "brake" in self.pressed_keys:
            # Active velocity damping capped at a_max
            vel = state[2:]
            speed = float(np.linalg.norm(vel))
            if speed > 1e-4:
                brake_acc = -4.5 * vel
                b_norm = float(np.linalg.norm(brake_acc))
                if b_norm > self.drone.a_max:
                    brake_acc = brake_acc * (self.drone.a_max / b_norm)
                u_cmd = brake_acc
            else:
                u_cmd = np.zeros(2, dtype=float)
        else:
            u_cmd = np.zeros(2, dtype=float)

        return np.clip(u_cmd, -self.drone.a_max, self.drone.a_max)

    def active_keys_label(self) -> str:
        """Returns a human-readable string of active directional commands."""
        labels = []
        if "up" in self.pressed_keys:
            labels.append("UP(+Y)")
        if "down" in self.pressed_keys:
            labels.append("DOWN(-Y)")
        if "left" in self.pressed_keys:
            labels.append("LEFT(-X)")
        if "right" in self.pressed_keys:
            labels.append("RIGHT(+X)")
        if "brake" in self.pressed_keys:
            labels.append("BRAKE")
        return ", ".join(labels) if labels else "IDLE (Drift/Hover)"

    @staticmethod
    def segment_point_distance(p0: np.ndarray, p1: np.ndarray, target: np.ndarray) -> float:
        """Computes minimum Euclidean distance from target point to segment [p0, p1]."""
        seg = p1 - p0
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq < 1e-12:
            return float(np.linalg.norm(target - p0))
        t = float(np.clip(np.dot(target - p0, seg) / seg_len_sq, 0.0, 1.0))
        closest = p0 + t * seg
        return float(np.linalg.norm(target - closest))


# ==============================================================================
# 4. Simulation Setup & Live Interactive Visualization
# ==============================================================================

def _disable_conflicting_mpl_shortcuts():
    """Prevents Matplotlib default hotkeys (s, f, w, arrows, etc.) from hijacking flight controls."""
    keymap_keys = [
        "keymap.save",
        "keymap.fullscreen",
        "keymap.home",
        "keymap.back",
        "keymap.forward",
        "keymap.pan",
        "keymap.zoom",
        "keymap.grid",
        "keymap.grid_minor",
        "keymap.xscale",
        "keymap.yscale",
        "keymap.quit",
    ]
    for km in keymap_keys:
        if km in mpl.rcParams:
            mpl.rcParams[km] = []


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
    """Runs the live interactive keyboard-controlled drone racing simulation."""
    try:
        _disable_conflicting_mpl_shortcuts()

        dt = 0.05
        bounds = (0.0, 12.0, 0.0, 12.0)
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
        pilot = KeyboardPilotController(drone=drone)

        # Precompute spatial grid for wind shear vector field visualization
        grid_coords = np.linspace(0.6, 11.4, 13)
        grid_x, grid_y = np.meshgrid(grid_coords, grid_coords)
        grid_points = np.stack((grid_x, grid_y), axis=-1)

        # Mutable live simulation state dictionary
        sim = {
            "step": 0,
            "state": start_state.copy(),
            "active_wp_idx": 0,
            "estimated_wind": np.zeros(2, dtype=float),
            "race_finished": False,
            "collision_count": 0,
            "in_collision_prev": False,
            "times": [],
            "pos_x": [],
            "pos_y": [],
            "vx": [],
            "vy": [],
            "speed": [],
            "ax": [],
            "ay": [],
            "acc_mag": [],
            "wx": [],
            "wy": [],
            "w_mag": [],
            "w_est_mag": [],
            "soc": [],
            "power": [],
            "voltage": [],
            "min_clearance": [],
            "clear_vlines": [],
        }

        # --- Visualization Setup (Identical 4-Panel Layout) ---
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
        ax.set_title("2D Drone Racing — Manual Keyboard Control (WASD / Arrows)", fontsize=11.8, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

        init_window = 15.0

        # Configure Velocity Subplot
        ax_vel.set_xlim(0.0, init_window)
        ax_vel.set_ylim(-drone.v_max * 1.15, drone.v_max * 1.15)
        ax_vel.axhline(drone.v_max, color="#718096", linestyle=":", linewidth=1.1, label=f"v_max ({drone.v_max} m/s)")
        ax_vel.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_vel.set_ylabel("Vel (m/s)", fontsize=9.5)
        ax_vel.set_title("Drone Inertial Velocity Profile", fontsize=10.5, fontweight="bold")
        ax_vel.grid(True, linestyle="--", alpha=0.45)

        # Configure Acceleration Subplot
        acc_limit_display = drone.a_max * 1.25
        ax_acc.set_xlim(0.0, init_window)
        ax_acc.set_ylim(-acc_limit_display, acc_limit_display)
        ax_acc.axhline(drone.a_max, color="#718096", linestyle=":", linewidth=1.1, label=f"±a_max ({drone.a_max} m/s²)")
        ax_acc.axhline(-drone.a_max, color="#718096", linestyle=":", linewidth=1.1)
        ax_acc.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_acc.set_ylabel("Accel (m/s²)", fontsize=9.5)
        ax_acc.set_title("Drone Net Acceleration Profile", fontsize=10.5, fontweight="bold")
        ax_acc.grid(True, linestyle="--", alpha=0.45)

        # Configure Wind Perturbation Subplot
        wind_limit_display = 6.5
        ax_wind.set_xlim(0.0, init_window)
        ax_wind.set_ylim(-wind_limit_display, wind_limit_display)
        ax_wind.axhline(0.0, color="#a0aec0", linewidth=0.8)
        ax_wind.set_ylabel("Wind (m/s)", fontsize=9.5)
        ax_wind.set_title("Local Stochastic Wind Shear Experienced by Drone", fontsize=10.5, fontweight="bold")
        ax_wind.grid(True, linestyle="--", alpha=0.45)

        # Configure Battery SoC (%) & Power Draw (W) Subplot
        ax_batt.set_xlim(0.0, init_window)
        ax_batt.set_ylim(0.0, 101.0)
        ax_batt.set_xlabel("Time (s)", fontsize=10.5)
        ax_batt.set_ylabel("SoC (%)", fontsize=9.5, color="#2f855a")
        ax_batt.tick_params(axis="y", labelcolor="#2f855a")
        ax_batt_pwr.set_ylim(0.0, 140.0)
        ax_batt_pwr.set_ylabel("Power (W)", fontsize=9.5, color="#c53030")
        ax_batt_pwr.tick_params(axis="y", labelcolor="#c53030")
        ax_batt.set_title("Battery State of Charge (SoC) & Electrical Power Draw", fontsize=10.5, fontweight="bold")
        ax_batt.grid(True, linestyle="--", alpha=0.45)

        # Plot spatial wind shear vector field (quiver grid) in background
        init_grid_w = wind_field.sample_wind(grid_points, 0.0, add_turbulence=False)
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
        cmd_line, = ax.plot([], [], color="#dd6b20", linewidth=2.2, label="Thrust Command Vector", zorder=4)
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

        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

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

        def add_checkpoint_marker(t_clear: float, label_text: str):
            for axis in (ax_vel, ax_acc, ax_wind, ax_batt):
                vl = axis.axvline(t_clear, color="#38a169", linestyle="--", alpha=0.55, linewidth=1.0)
                sim["clear_vlines"].append(vl)
            txt = ax_vel.text(
                t_clear,
                drone.v_max * 1.02,
                label_text,
                fontsize=8,
                color="#276749",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
            sim["clear_vlines"].append(txt)

        def reset_simulation():
            wind_field.reset()
            battery.reset()
            pilot.clear_keys()

            for artist in sim["clear_vlines"]:
                artist.remove()
            sim["clear_vlines"].clear()

            sim["step"] = 0
            sim["state"] = start_state.copy()
            sim["active_wp_idx"] = 0
            sim["estimated_wind"] = np.zeros(2, dtype=float)
            sim["race_finished"] = False
            sim["collision_count"] = 0
            sim["in_collision_prev"] = False

            for key in (
                "times", "pos_x", "pos_y", "vx", "vy", "speed",
                "ax", "ay", "acc_mag", "wx", "wy", "w_mag", "w_est_mag",
                "soc", "power", "voltage", "min_clearance"
            ):
                sim[key].clear()

            ax_vel.set_xlim(0.0, init_window)
            print("\n--- Simulation Reset (Use Arrow Keys or WASD to fly) ---")

        def on_key_press(event):
            if event.key and event.key.lower() == "r":
                reset_simulation()
                return
            pilot.on_key_press(event.key)

        def on_key_release(event):
            pilot.on_key_release(event.key)

        fig.canvas.mpl_connect("key_press_event", on_key_press)
        fig.canvas.mpl_connect("key_release_event", on_key_release)

        print("Manual Keyboard Simulation Started!")
        print("Click inside the plot window and use WASD or Arrow keys to fly (Space = Brake, R = Reset).")

        def update(_frame):
            if sim["race_finished"]:
                return [
                    wind_field_quiver,
                    exec_line,
                    cmd_line,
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

            t_curr = sim["step"] * dt
            state = sim["state"]

            # Advance stochastic wind shear process
            wind_field.step_stochastic_process(dt)
            true_local_wind = wind_field.sample_wind(state[:2], t_curr, add_turbulence=True)
            grid_w = wind_field.sample_wind(grid_points, t_curr, add_turbulence=False)

            # Read keyboard control command (capped at drone.a_max)
            u_cmd = pilot.compute_control(state)

            # Update battery consumption from commanded thrust
            batt_stats = battery.step(u_cmd, drone.a_max, dt)

            # Step drone dynamics forward (enforcing a_max and v_max)
            prev_pos = state[:2].copy()
            prev_vel = state[2:].copy()
            next_state = drone.step_single(state, u_cmd, wind_vector=true_local_wind)

            # Enforce arena wall boundaries with inelastic wall slide
            xmin, xmax, ymin, ymax = bounds
            r_body = pilot.drone_radius
            if next_state[0] < xmin + r_body:
                next_state[0] = xmin + r_body
                next_state[2] = max(0.0, next_state[2])
            elif next_state[0] > xmax - r_body:
                next_state[0] = xmax - r_body
                next_state[2] = min(0.0, next_state[2])

            if next_state[1] < ymin + r_body:
                next_state[1] = ymin + r_body
                next_state[3] = max(0.0, next_state[3])
            elif next_state[1] > ymax - r_body:
                next_state[1] = ymax - r_body
                next_state[3] = min(0.0, next_state[3])

            realized_acc = (next_state[2:] - prev_vel) / dt

            # Online Wind Disturbance Observer
            inferred_wind = prev_vel + (realized_acc - u_cmd) / max(drone.drag_coeff, 1e-4)
            inferred_wind = np.clip(inferred_wind, -8.0, 8.0)
            sim["estimated_wind"] = 0.65 * sim["estimated_wind"] + 0.35 * inferred_wind

            # Obstacle surface-to-surface clearance & collision tracking
            min_clear = min(
                float(obs.signed_distance_batch(next_state[:2])) - r_body
                for obs in obstacles
            )
            in_collision_now = min_clear <= 0.0
            if in_collision_now and not sim["in_collision_prev"]:
                sim["collision_count"] += 1
                print(f"Warning ({t_curr:5.2f}s): Obstacle contact! (Total contacts: {sim['collision_count']})")
            sim["in_collision_prev"] = in_collision_now

            # Check sequential checkpoint / goal progression
            wp_idx = sim["active_wp_idx"]
            swept_dist = KeyboardPilotController.segment_point_distance(
                prev_pos, next_state[:2], waypoints[wp_idx]
            )
            if not sim["race_finished"]:
                if wp_idx < len(waypoints) - 1:
                    if swept_dist <= checkpoint_radius:
                        print(f"Time {t_curr:5.2f}s: Cleared Checkpoint {wp_idx + 1}!")
                        add_checkpoint_marker(t_curr, f"CP {wp_idx + 1}")
                        sim["active_wp_idx"] += 1
                else:
                    if swept_dist <= goal_radius:
                        print(f"Time {t_curr:5.2f}s: Reached Final Goal! (Contacts: {sim['collision_count']})")
                        add_checkpoint_marker(t_curr, "Goal")
                        sim["race_finished"] = True

            sim["state"] = next_state
            sim["step"] += 1

            # Record live telemetry
            speed = float(np.linalg.norm(next_state[2:]))
            acc_mag = float(np.linalg.norm(realized_acc))
            w_mag = float(np.linalg.norm(true_local_wind))
            w_est_mag = float(np.linalg.norm(sim["estimated_wind"]))

            sim["times"].append(t_curr)
            sim["pos_x"].append(next_state[0])
            sim["pos_y"].append(next_state[1])
            sim["vx"].append(next_state[2])
            sim["vy"].append(next_state[3])
            sim["speed"].append(speed)
            sim["ax"].append(realized_acc[0])
            sim["ay"].append(realized_acc[1])
            sim["acc_mag"].append(acc_mag)
            sim["wx"].append(true_local_wind[0])
            sim["wy"].append(true_local_wind[1])
            sim["w_mag"].append(w_mag)
            sim["w_est_mag"].append(w_est_mag)
            sim["soc"].append(batt_stats["soc_pct"])
            sim["power"].append(batt_stats["power_w"])
            sim["voltage"].append(batt_stats["voltage"])
            sim["min_clearance"].append(min_clear)

            # Expand time axis smoothly as manual flight progresses
            if t_curr > ax_vel.get_xlim()[1] - 1.0:
                ax_vel.set_xlim(0.0, t_curr + 8.0)
            if batt_stats["power_w"] > ax_batt_pwr.get_ylim()[1] * 0.9:
                ax_batt_pwr.set_ylim(0.0, batt_stats["power_w"] * 1.2)

            # Update spatial wind shear vector field
            grid_w_mag = np.linalg.norm(grid_w, axis=-1)
            wind_field_quiver.set_UVC(grid_w[..., 0], grid_w[..., 1], grid_w_mag)

            # Update 2D arena trajectory, drone marker, thrust command line & vectors
            exec_line.set_data(sim["pos_x"], sim["pos_y"])
            drone_marker.set_data([next_state[0]], [next_state[1]])
            drone_marker.set_color("#e53e3e" if in_collision_now else "#2b6cb0")

            cmd_tip = next_state[:2] + 0.16 * u_cmd
            cmd_line.set_data([next_state[0], cmd_tip[0]], [next_state[1], cmd_tip[1]])

            vel_quiver.set_offsets([[next_state[0], next_state[1]]])
            vel_quiver.set_UVC(next_state[2], next_state[3])
            local_wind_quiver.set_offsets([[next_state[0], next_state[1]]])
            local_wind_quiver.set_UVC(true_local_wind[0], true_local_wind[1])

            # Update checkpoint colors
            curr_wp = sim["active_wp_idx"]
            for i, c_patch in enumerate(cp_circles):
                if i < curr_wp or sim["race_finished"]:
                    c_patch.set_facecolor("#48bb78")
                    c_patch.set_edgecolor("#22543d")
                elif i == curr_wp:
                    c_patch.set_facecolor("#ed8936")
                    c_patch.set_edgecolor("#9c4221")
                else:
                    c_patch.set_facecolor("#ecc94b")
                    c_patch.set_edgecolor("#b7791f")

            # Update Telemetry curves
            t_arr = sim["times"]
            vx_line.set_data(t_arr, sim["vx"])
            vy_line.set_data(t_arr, sim["vy"])
            speed_line.set_data(t_arr, sim["speed"])
            vel_cursor.set_xdata([t_curr, t_curr])

            ax_line.set_data(t_arr, sim["ax"])
            ay_line.set_data(t_arr, sim["ay"])
            acc_mag_line.set_data(t_arr, sim["acc_mag"])
            acc_cursor.set_xdata([t_curr, t_curr])

            wx_line.set_data(t_arr, sim["wx"])
            wy_line.set_data(t_arr, sim["wy"])
            wmag_line.set_data(t_arr, sim["w_mag"])
            west_line.set_data(t_arr, sim["w_est_mag"])
            wind_cursor.set_xdata([t_curr, t_curr])

            soc_line.set_data(t_arr, sim["soc"])
            pwr_line.set_data(t_arr, sim["power"])
            batt_cursor.set_xdata([t_curr, t_curr])

            if sim["race_finished"]:
                target_label = f"GOAL REACHED in {t_curr:5.2f}s! (Press R to Replay)"
            elif curr_wp < len(checkpoints):
                target_label = f"CP {curr_wp + 1} ({curr_wp}/{len(checkpoints)} CPs)"
            else:
                target_label = f"GOAL ({len(checkpoints)}/{len(checkpoints)} CPs)"

            clear_status = (
                f"{min_clear:4.2f} m (COLLISION!)"
                if in_collision_now
                else f"{min_clear:4.2f} m (Contacts: {sim['collision_count']})"
            )

            hud_text.set_text(
                f"Time:      {t_curr:5.2f} s\n"
                f"Keys:      {pilot.active_keys_label()} [R=Reset]\n"
                f"Speed:     {speed:4.2f} / {drone.v_max:4.2f} m/s\n"
                f"Accel:     {acc_mag:4.2f} m/s² (Cmd: {np.linalg.norm(u_cmd):4.2f}/{drone.a_max:4.2f})\n"
                f"Wind:      {w_mag:4.2f} m/s ({true_local_wind[0]:+4.1f}, {true_local_wind[1]:+4.1f})\n"
                f"Battery:   {batt_stats['soc_pct']:5.1f}% ({batt_stats['voltage']:4.2f}V | {batt_stats['power_w']:5.1f}W)\n"
                f"Clearance: {clear_status}\n"
                f"Target:    {target_label}"
            )

            return [
                wind_field_quiver,
                exec_line,
                cmd_line,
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
            interval=int(dt * 1000),
            blit=False,
            cache_frame_data=False,
        )

        plt.show()
        return ani

    except Exception as exc:
        print(f"Simulation encountered an error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    run_simulation()