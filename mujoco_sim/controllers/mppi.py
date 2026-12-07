"""3D MPPI racing controller, ported from the 2D MPPIController in
2d_drone_racing_mppi_simulation.py (branch v1.0).

How it runs
-----------
Every plan_dt (0.05 s, as in 2D) it:
  1. updates the online wind estimate from the residual acceleration
     (the 2D disturbance observer: w = v + (a_realized - a_cmd) / drag_coeff),
  2. rolls out num_samples noisy acceleration sequences over the horizon with a
     3D point-mass model (drag relative to the sampled wind), scores them with
     the 2D cost terms, and updates the nominal sequence by MPPI weighting,
  3. passes the first acceleration through the 2D CBF safety filter.
Between replans the acceleration is held (zero-order hold, as in 2D). The
GeometricController attitude loop turns it into motor thrusts at control_dt.

What changed for 3D
-------------------
- States, controls, noise and wind are 3D. The arena check covers x, y and z
  (floor and ceiling included).
- Obstacles are exact signed-distance fields of the MuJoCo geoms: prisms,
  boxes, cylinders, spheres, capsules and ellipsoids (ellipsoids approximated).
  Gate frames are obstacles too, with their own safety margin.
- Checkpoints are directional gates. Each gate gets an optional approach point
  approach_dist in front of it (reached within checkpoint_radius, like a 2D
  checkpoint). The gate itself counts as reached in a rollout only when the
  step crosses the gate plane in +normal inside the opening (shrunk by
  gate_inset). The env's gate counter is the authority for the real drone.
- Horizontal acceleration is limited by max_tilt_deg as well as a_max per
  axis, so the plan is something the attitude loop can fly.
- drag_coeff defaults to the Crazyflie's Förster drag at hover (about 0.25 1/s)
  instead of the 2D drone's 0.52, so the planner and wind observer match the sim.
- The CBF filter only uses the world obstacles and the arena walls, as in 2D.
  Gate frames are left to the MPPI cost: a distance CBF on a thin bar brakes
  hard when the drone passes close by at speed.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..model_builder import gate_geom_name
from .base import register
from .geometric import GeometricController

from drone_spec import thrust_to_rotor_speed


# ---------------------------------------------------------------------------
# Signed-distance shapes (points (N, 3) -> distances (N,), negative inside)
# ---------------------------------------------------------------------------
def _combine(d_a, d_b):
    """Exact SDF of the intersection of two orthogonal extents (e.g. 2D shape x z slab)."""
    outside = np.sqrt(np.maximum(d_a, 0.0) ** 2 + np.maximum(d_b, 0.0) ** 2)
    return outside + np.minimum(np.maximum(d_a, d_b), 0.0)


class _Shape:
    # Work counters for the MCU compute model (mujoco_sim/mcu.py): points tested
    # against the bounding box, and points that needed the exact distance.
    n_pts = 0
    n_exact = 0

    def __init__(self, name, centre, R, safety_margin):
        self.name = name
        self.c = np.asarray(centre, float)
        self.R = np.asarray(R, float).reshape(3, 3)   # columns = local axes in world
        self.safety_margin = float(safety_margin)

    def local(self, pts):
        return (pts - self.c) @ self.R

    def sdf(self, pts):
        raise NotImplementedError

    def _local_box(self):
        """(offset, half extents) of a box in the local frame that contains the shape."""
        raise NotImplementedError

    def _set_aabb(self, corners_world):
        lo, hi = corners_world.min(axis=0), corners_world.max(axis=0)
        self.aabb_c, self.aabb_h = (lo + hi) / 2.0, (hi - lo) / 2.0

    def finalize(self):
        off, h = self._local_box()
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        self._set_aabb(self.c + (off + signs * h) @ self.R.T)
        return self

    def sdf_near(self, pts, thresh):
        """SDF where it can be below thresh; elsewhere a lower bound (distance to the
        shape's world bounding box). Both give the same costs, at a fraction of the work."""
        q = np.abs(pts - self.aabb_c) - self.aabb_h
        d = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        near = d < thresh
        n = int(np.count_nonzero(near))
        self.n_pts += len(pts)
        if n:
            self.n_exact += n
            d[near] = self.sdf(pts[near])
        return d

    def normal(self, p, eps=1e-4):
        """Outward unit normal at one point (central differences of the SDF)."""
        pts = p[None, :] + np.vstack([np.eye(3) * eps, -np.eye(3) * eps])
        d = self.sdf(pts)
        g = (d[:3] - d[3:]) / (2 * eps)
        n = np.linalg.norm(g)
        return g / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


class _Boxes(_Shape):
    """Several boxes evaluated together (gate frames). sdf returns the min over boxes."""

    def __init__(self, name, centres, Rs, halves, safety_margin):
        self.name, self.safety_margin = name, float(safety_margin)
        self.cs = np.asarray(centres, float).reshape(-1, 3)
        self.Rs = np.asarray(Rs, float).reshape(-1, 3, 3)
        self.hs = np.asarray(halves, float).reshape(-1, 3)
        corners = []
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        for c, R, h in zip(self.cs, self.Rs, self.hs):
            corners.append(c + (signs * h) @ R.T)
        self._set_aabb(np.vstack(corners))

    def finalize(self):
        return self

    def sdf(self, pts):
        loc = np.einsum("nbj,bjk->nbk", pts[:, None, :] - self.cs[None], self.Rs)
        q = np.abs(loc) - self.hs[None]
        d = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
        return d.min(axis=1)


class _Box(_Shape):
    def __init__(self, name, c, R, half, m):
        super().__init__(name, c, R, m)
        self.h = np.asarray(half, float)

    def _local_box(self):
        return np.zeros(3), self.h

    def sdf(self, pts):
        q = np.abs(self.local(pts)) - self.h
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


class _Cylinder(_Shape):
    def __init__(self, name, c, R, radius, half_h, m):
        super().__init__(name, c, R, m)
        self.r, self.hh = float(radius), float(half_h)

    def _local_box(self):
        return np.zeros(3), np.array([self.r, self.r, self.hh])

    def sdf(self, pts):
        loc = self.local(pts)
        return _combine(np.linalg.norm(loc[:, :2], axis=1) - self.r, np.abs(loc[:, 2]) - self.hh)


class _Sphere(_Shape):
    def __init__(self, name, c, R, radius, m):
        super().__init__(name, c, R, m)
        self.r = float(radius)

    def _local_box(self):
        return np.zeros(3), np.full(3, self.r)

    def sdf(self, pts):
        return np.linalg.norm(pts - self.c, axis=1) - self.r


class _Capsule(_Shape):
    def __init__(self, name, c, R, radius, half_h, m):
        super().__init__(name, c, R, m)
        self.r, self.hh = float(radius), float(half_h)

    def _local_box(self):
        return np.zeros(3), np.array([self.r, self.r, self.hh + self.r])

    def sdf(self, pts):
        loc = self.local(pts)
        loc[:, 2] -= np.clip(loc[:, 2], -self.hh, self.hh)
        return np.linalg.norm(loc, axis=1) - self.r


class _Ellipsoid(_Shape):
    """Approximate (first-order) ellipsoid SDF; exact on the surface."""

    def __init__(self, name, c, R, radii, m):
        super().__init__(name, c, R, m)
        self.s = np.asarray(radii, float)

    def _local_box(self):
        return np.zeros(3), self.s

    def sdf(self, pts):
        loc = self.local(pts)
        k0 = np.linalg.norm(loc / self.s, axis=1)
        k1 = np.linalg.norm(loc / self.s ** 2, axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


class _Prism(_Shape):
    """Convex polygon in local x-y, extruded over local z in [-half_h, half_h]."""

    def __init__(self, name, c, R, vertices, half_h, m):
        super().__init__(name, c, R, m)
        v = np.asarray(vertices, float)
        ang = np.arctan2(*(v - v.mean(axis=0)).T[::-1])
        self.v = v[np.argsort(ang)]                      # counter-clockwise
        self.e = np.roll(self.v, -1, axis=0) - self.v
        self.e_len2 = np.sum(self.e ** 2, axis=1)
        nrm = np.column_stack((self.e[:, 1], -self.e[:, 0]))
        self.n = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
        self.hh = float(half_h)

    def _local_box(self):
        lo, hi = self.v.min(axis=0), self.v.max(axis=0)
        return np.r_[(lo + hi) / 2, 0.0], np.r_[(hi - lo) / 2, self.hh]

    def _sdf2(self, xy):
        # Exact 2D convex polygon SDF (same as the 2D ConvexPolygonObstacle).
        diff = xy[:, None, :] - self.v[None]
        max_proj = np.max(np.sum(diff * self.n[None], axis=-1), axis=-1)
        t = np.clip(np.sum(diff * self.e[None], axis=-1) / self.e_len2[None], 0.0, 1.0)
        closest = self.v[None] + t[..., None] * self.e[None]
        edge = np.min(np.linalg.norm(xy[:, None, :] - closest, axis=-1), axis=-1)
        return np.where(max_proj <= 0.0, max_proj, edge)

    def sdf(self, pts):
        loc = self.local(pts)
        return _combine(self._sdf2(loc[:, :2]), np.abs(loc[:, 2]) - self.hh)


def _euler_R(euler_deg) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.deg2rad(np.asarray(euler_deg, float)), "xyz")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------
@register("mppi")
class MPPIController(GeometricController):
    defaults = {
        # --- attitude loop (from GeometricController) ---
        "att_wn": [25.0, 25.0, 8.0],
        "att_zeta": [0.9, 0.9, 0.9],
        "yaw_deg": None,
        "max_tilt_deg": 40.0,           # also caps planned horizontal accel at g tan(tilt)

        # --- MPPI (2D values unless noted) ---
        "plan_dt": 0.05,                # replanning / rollout step (s)
        "horizon": 28,
        "num_samples": 650,
        "lambda_temp": 1.1,
        "noise_sigma": [2.5, 2.5, 1.0],   # m/s^2; z is new in 3D
        "v_max": 4.8,                   # m/s
        "a_max": 7.2,                   # m/s^2 per horizontal axis
        "a_max_z": 5.0,                 # m/s^2 vertical (new in 3D)
        "accel_lag": 0.08,              # s; rollouts apply the commanded acceleration
                                        # through a first-order lag (attitude loop
                                        # response, new in 3D). 0 = instant, as in 2D.
        "drag_coeff": None,             # 1/s; None -> Crazyflie drag at hover
        "quad_drag_coeff": 0.0,         # 1/m (2D drone used 0.08)
        "checkpoint_radius": 0.50,      # approach points / goal-free waypoints (m)
        "drone_radius": 0.18,           # planning body radius (m)
        "safety_margin": 0.32,          # proximity-cost band for world obstacles (m)
        "w_target": 12.0,
        "w_terminal": 24.0,
        "w_vel_align": 3.4,
        "w_ctrl": 0.10,
        "w_smooth": 0.25,
        "w_collision": 25000.0,
        "w_proximity": 360.0,
        "wall_buffer": 0.15,            # extra clearance to arena walls on top of drone_radius (m)

        # --- cost-to-go (new in 3D) ---
        # euclidean: straight-line distance to the active waypoint, as in 2D.
        # geodesic: shortest obstacle-free path distance in the x-y plane (grid
        #   Dijkstra, computed once at reset), combined with the height error.
        #   Avoids the local minima the straight line has behind obstacles.
        "cost_to_go": "geodesic",
        "grid_res": 0.1,                # m, geodesic grid cell size
        "geo_inflation": None,          # m; None -> drone_radius + safety_margin, so the
                                        # field never routes through gaps the proximity
                                        # cost forbids. Gate posts use drone_radius only.

        # --- gates (new in 3D) ---
        "approach_dist": 1.0,           # approach point this far before each gate (0 = none)
        "approach_radius": None,        # m; reach radius of approach points (None -> checkpoint_radius)
        "gate_inset": 0.12,             # rollouts must cross this far inside the opening (m)
        "gate_safety_margin": 0.25,     # proximity-cost band for gate frames (m)
        # --- energy (power-aware MPPI) ---
        # Rollouts predict electrical power with the battery's momentum-theory model
        # (battery: section): thrust T = m |a + g| split over 4 rotors,
        # P = 4 (T/4)^1.5 / sqrt(2 rho A) / (FM * eta_motor) + avionics.
        # Each step adds w_energy * P * plan_dt (cost per joule). 0 = pure racing.
        "w_energy": 0.0,
        "num_vis_samples": 25,          # rollouts kept for plotting (top weights)

        "w_gate_miss": 2000.0,          # rollout crosses the active gate's plane in +normal
                                        # outside the opening (the env counts that as a miss)

        # --- wind ---
        "wind_source": "estimate",      # estimate (2D observer) | oracle (true wind) | none
        "wind_rollout_sigma": 1.05,     # m/s gust uncertainty sampled in rollouts
        "wind_filter": 0.35,            # observer blend: est = (1-a) est + a inferred
        "wind_clip": 8.0,               # m/s

        # --- CBF safety filter ---
        "cbf": True,
        "cbf_k1": 7.5,
        "cbf_k2": 9.5,
        "cbf_activation": 0.55,         # only barriers with h below this are enforced (m)
        "cbf_clearance_extra": 0.06,    # clearance = drone_radius + this (m)

        "seed": 0,
    }

    # Simulated compute latency (set by run / sweep --latency, not a YAML param):
    # a callable (controller, counter delta) -> solve time in s, e.g.
    # mcu.LatencyModel(100). None = the sim waits for the planner (free compute).
    latency_model = None

    # ------------------------------------------------------------------ setup
    def reset(self, obs):
        p = self.params
        # Attitude-loop setup, as in GeometricController.reset (its position gains are unused).
        Jd = np.diag(self.P.J)
        wn, zeta = np.asarray(p["att_wn"], float), np.asarray(p["att_zeta"], float)
        self.KR, self.Kw = Jd * wn ** 2, Jd * 2.0 * zeta * wn
        self.yaw = np.deg2rad(p["yaw_deg"] if p["yaw_deg"] is not None else self.world.start_yaw_deg)
        self.tan_tilt = np.tan(np.deg2rad(p["max_tilt_deg"]))
        if self.env is None:
            raise ValueError("mppi needs the env (for the obstacle geometry)")
        self.rng = np.random.default_rng(p["seed"])
        self.T, self.K, self.dt = int(p["horizon"]), int(p["num_samples"]), float(p["plan_dt"])
        self.sigma = np.asarray(p["noise_sigma"], float).reshape(3)
        self.a_lim = np.array([p["a_max"], p["a_max"], p["a_max_z"]], float)
        self.a_xy_max = self.P.g * np.tan(np.deg2rad(p["max_tilt_deg"]))
        tau = float(p["accel_lag"])
        self.lag_gain = 1.0 - np.exp(-self.dt / tau) if tau > 0 else 1.0
        if p["drag_coeff"] is None:
            w_hover = float(thrust_to_rotor_speed(self.P.f_hover, self.P))
            self.c1 = float(-self.P.K_aero[0, 0] * 4.0 * w_hover / self.P.m)
        else:
            self.c1 = float(p["drag_coeff"])
        self.c2 = float(p["quad_drag_coeff"])
        b = self.env.cfg.battery if self.env is not None else None
        if b is not None:
            area = np.pi * b.rotor_radius_m ** 2
            self.k_power = 4.0 * 0.25 ** 1.5 / np.sqrt(2.0 * b.air_density * area) / (
                b.figure_of_merit * b.motor_efficiency)
            self.p_avionics = float(b.avionics_power_w)
        else:
            self.k_power, self.p_avionics = 0.0, 0.0

        self._build_scene()
        self._build_waypoints()

        lo = np.asarray(self.world.bounds_min, float)
        hi = np.asarray(self.world.bounds_max, float)
        buf = p["drone_radius"] + p["wall_buffer"]
        self.safe_lo, self.safe_hi = lo + buf, hi - buf
        self.bounds_lo, self.bounds_hi = lo, hi

        self.U = np.zeros((self.T, 3))
        self.wind_est = np.zeros(3)
        self.active = self._first_wp_of_gate(obs["gate_index"])
        self.u_hold = np.zeros(3)
        self.next_plan_t = -1.0
        self._last_plan = None          # (t, vel) at the previous replan
        self._reset_sums()
        self._prev_pos = obs["pos"].copy()
        # For inspection / plotting
        self.plan_traj = np.repeat(obs["pos"][None], self.T + 1, axis=0)
        self.sample_trajs = np.zeros((0, self.T + 1, 3))
        self.plan_power = np.zeros(self.T)
        self.plan_energy = 0.0
        self.plan_times = []
        self.n_planner_runs = 0
        self._lat_reset()
        self._cbf_log_reset()

    def _build_scene(self):
        m, d = self.env.model, self.env.data
        p = self.params
        mujoco.mj_forward(m, d)
        gid = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)  # noqa: E731
        self.obstacles = []
        for i, o in enumerate(self.world.obstacles):
            name, margin = o.name or f"obstacle{i}", p["safety_margin"]
            if o.type == "prism":
                self.obstacles.append(_Prism(name, o.pos, _euler_R(o.euler_deg), o.vertices, o.size[0], margin))
                continue
            g = gid(name)
            c, R, s = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy(), m.geom_size[g]
            shape = {
                "box": lambda: _Box(name, c, R, s, margin),
                "cylinder": lambda: _Cylinder(name, c, R, s[0], s[1], margin),
                "capsule": lambda: _Capsule(name, c, R, s[0], s[1], margin),
                "sphere": lambda: _Sphere(name, c, R, s[0], margin),
                "ellipsoid": lambda: _Ellipsoid(name, c, R, s, margin),
            }[o.type]()
            self.obstacles.append(shape)
        for s in self.obstacles:
            s.finalize()
        self.gate_frames = []                     # one box group (4 bars) per gate
        for i, _ in enumerate(self.world.gates):
            g = [gid(gate_geom_name(i, part)) for part in ("top", "bottom", "left", "right")]
            self.gate_frames.append(_Boxes(f"gate{i}", d.geom_xpos[g], d.geom_xmat[g], m.geom_size[g],
                                           p["gate_safety_margin"]))
        self.shapes = self.obstacles + self.gate_frames
        # Beyond this distance a shape adds no cost, so the exact SDF can be skipped.
        self.cull = [s.safety_margin + 0.03 * p["v_max"] + 0.05 for s in self.shapes]

    def _build_waypoints(self):
        p, gates = self.params, self.world.gates
        pos, is_gate, gate_of, radius = [], [], [], []
        self._gate_first_wp = []
        # Every waypoint before the goal belongs to a gate: the approach point and the
        # gate itself. gc/full = that gate's centre and full half-opening (env rule),
        # halves = half-opening shrunk by gate_inset (what a rollout must hit).
        normals, laterals, halves, gcs, fulls = [], [], [], [], []
        for k, g in enumerate(gates):
            yaw = np.deg2rad(g.yaw_deg)
            n = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            lat = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            c = np.asarray(g.pos, float)
            self._gate_first_wp.append(len(pos))
            full = [g.width / 2, g.height / 2]
            inset = [g.width / 2 - p["gate_inset"], g.height / 2 - p["gate_inset"]]
            if p["approach_dist"] > 0:
                pos.append(c - p["approach_dist"] * n); is_gate.append(False); gate_of.append(k)
                radius.append(p["checkpoint_radius"] if p["approach_radius"] is None else p["approach_radius"])
                normals.append(n); laterals.append(lat); halves.append(inset); gcs.append(c); fulls.append(full)
            pos.append(c); is_gate.append(True); gate_of.append(k); radius.append(0.0)
            normals.append(n); laterals.append(lat); halves.append(inset); gcs.append(c); fulls.append(full)
        self._gate_first_wp.append(len(pos))
        pos.append(np.asarray(self.world.goal_pos, float)); is_gate.append(False); gate_of.append(len(gates))
        radius.append(self.world.goal_radius)
        normals.append(np.zeros(3)); laterals.append(np.zeros(3)); halves.append([0.0, 0.0])
        gcs.append(np.full(3, 1e9)); fulls.append([0.0, 0.0])          # goal: no plane

        self.wp = np.asarray(pos, float)
        self.wp_gate = np.asarray(is_gate)
        self.wp_gate_of = np.asarray(gate_of)
        self.wp_r = np.asarray(radius, float)
        self.wp_n, self.wp_lat = np.asarray(normals), np.asarray(laterals)
        self.wp_half = np.asarray(halves, float)
        self.wp_gc, self.wp_full = np.asarray(gcs, float), np.asarray(fulls, float)
        self.wp_has_plane = np.arange(len(self.wp)) < len(self.wp) - 1
        if p["cost_to_go"] == "geodesic":
            self._build_geodesic()
            seg = np.array([self._geo(self.wp[i:i + 1], np.array([i + 1]))[0][0]
                            for i in range(len(self.wp) - 1)])
        elif p["cost_to_go"] == "euclidean":
            seg = np.linalg.norm(np.diff(self.wp, axis=0), axis=1)
        else:
            raise ValueError(f"mppi: cost_to_go must be euclidean or geodesic, not {p['cost_to_go']!r}")
        self.rem_from_wp = np.zeros(len(self.wp))
        self.rem_from_wp[:-1] = np.cumsum(seg[::-1])[::-1]

    # ------------------------------------------------------- geodesic fields
    def _build_geodesic(self):
        """One x-y distance field per waypoint: obstacle-free path length on an
        8-connected grid. World obstacles are sampled at the mean waypoint height and
        inflated by geo_inflation; gate side posts at their own height, by drone_radius (so the opening
        stays open). Top/bottom gate bars don't block in x-y."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        res = float(self.params["grid_res"])
        lo = np.asarray(self.world.bounds_min, float)
        hi = np.asarray(self.world.bounds_max, float)
        xs = np.arange(lo[0], hi[0] + 1e-9, res)
        ys = np.arange(lo[1], hi[1] + 1e-9, res)
        nx, ny = len(xs), len(ys)
        X, Y = np.meshgrid(xs, ys)                       # (ny, nx)
        z = float(np.mean(self.wp[:, 2]))
        pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
        r = self.params["drone_radius"]
        infl = self.params["geo_inflation"]
        infl = r + self.params["safety_margin"] if infl is None else float(infl)
        blocked = np.zeros(X.size, dtype=bool)
        for s in self.obstacles:
            blocked |= s.sdf(pts) <= infl
        for s in self.gate_frames:                     # gate side posts only
            side = s.hs[:, 2] > s.hs[:, 1]              # vertical bars are taller than wide
            posts = _Boxes("posts", s.cs[side], s.Rs[side], s.hs[side], 0.0)
            at_gate = pts.copy()
            at_gate[:, 2] = s.cs[side, 2].mean()        # sample at the gate's own height
            blocked |= posts.sdf(at_gate) <= r
        free = ~blocked.reshape(ny, nx)

        ids = np.arange(nx * ny).reshape(ny, nx)
        rows, cols, w = [], [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):   # undirected 8-neighbourhood
            xa = slice(0, nx - dx) if dx >= 0 else slice(-dx, nx)
            xb = slice(dx, nx) if dx >= 0 else slice(0, nx + dx)
            a, b = ids[0:ny - dy, xa].ravel(), ids[dy:ny, xb].ravel()
            ok = free.ravel()[a] & free.ravel()[b]
            rows.append(a[ok]); cols.append(b[ok])
            w.append(np.full(ok.sum(), res * np.hypot(dx, dy)))
        G = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(nx * ny, nx * ny)).tocsr()

        fields = []
        for wp in self.wp:
            ix = int(np.clip(round((wp[0] - lo[0]) / res), 0, nx - 1))
            iy = int(np.clip(round((wp[1] - lo[1]) / res), 0, ny - 1))
            if not free[iy, ix]:                           # snap to the nearest free cell
                fy, fx = np.nonzero(free)
                k = np.argmin((fx - ix) ** 2 + (fy - iy) ** 2)
                iy, ix = fy[k], fx[k]
            D = dijkstra(G, directed=False, indices=ids[iy, ix]).reshape(ny, nx)
            finite = np.isfinite(D)
            D[~finite] = D[finite].max() + 5.0             # inside obstacles: rollouts collide anyway
            fields.append(D)
        self.geo_F = np.asarray(fields)                    # (M, ny, nx)
        gy, gx = np.gradient(self.geo_F, res, axis=(1, 2))
        self.geo_G = np.stack([gx, gy], axis=-1)           # (M, ny, nx, 2)
        self.geo_lo, self.geo_res, self.geo_n = lo[:2], res, (nx, ny)

    def _cost_to_go(self, pos, idx):
        """(distance, unit direction) from each position to its active waypoint."""
        if self.params["cost_to_go"] == "geodesic":
            return self._geo(pos, idx)
        to_tgt = self.wp[idx] - pos
        dist = np.linalg.norm(to_tgt, axis=1)
        return dist, to_tgt / np.maximum(dist[:, None], 1e-6)

    def _geo(self, pos, idx):
        """Path distance to waypoint idx and the unit direction to fly along it."""
        nx, ny = self.geo_n
        f = (pos[:, :2] - self.geo_lo) / self.geo_res
        i0 = np.clip(np.floor(f).astype(int), 0, [nx - 2, ny - 2])
        t = np.clip(f - i0, 0.0, 1.0)
        ix, iy = i0[:, 0], i0[:, 1]
        F = self.geo_F
        d_xy = ((F[idx, iy, ix] * (1 - t[:, 0]) + F[idx, iy, ix + 1] * t[:, 0]) * (1 - t[:, 1])
                + (F[idx, iy + 1, ix] * (1 - t[:, 0]) + F[idx, iy + 1, ix + 1] * t[:, 0]) * t[:, 1])
        dz = self.wp[idx, 2] - pos[:, 2]
        dist = np.sqrt(d_xy ** 2 + dz ** 2)
        g = -self.geo_G[idx, iy + np.rint(t[:, 1]).astype(int), ix + np.rint(t[:, 0]).astype(int)]
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        direction = np.column_stack([g * d_xy[:, None], dz])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        return dist, direction

    def _first_wp_of_gate(self, gate_index):
        return self._gate_first_wp[min(gate_index, len(self._gate_first_wp) - 1)]

    # --------------------------------------------------------------- dynamics
    def _clip_u(self, u):
        u = np.clip(u, -self.a_lim, self.a_lim)
        h = np.linalg.norm(u[..., :2], axis=-1, keepdims=True)
        scale = np.minimum(1.0, self.a_xy_max / np.maximum(h, 1e-9))
        return np.concatenate([u[..., :2] * scale, u[..., 2:]], axis=-1)

    def _step(self, pos, vel, a_app, u, wind):
        """2D Drone2D.step_batch in 3D: drag on airspeed, speed cap, trapezoid position
        update. a_app is the thrust acceleration actually applied; it moves towards the
        command u with time constant accel_lag. Returns (pos, vel, a_app)."""
        a_app = a_app + self.lag_gain * (u - a_app)
        rel = vel - wind
        rs = np.linalg.norm(rel, axis=-1, keepdims=True)
        acc = a_app - (self.c1 * rel + self.c2 * rs * rel)
        nv = vel + acc * self.dt
        sp = np.linalg.norm(nv, axis=-1, keepdims=True)
        nv = nv * np.minimum(1.0, self.params["v_max"] / np.maximum(sp, 1e-8))
        return pos + 0.5 * (vel + nv) * self.dt, nv, a_app

    def predicted_power(self, a_app):
        """Electrical power [W] to produce thrust acceleration a_app (..., 3), gravity excluded."""
        T = self.P.m * np.linalg.norm(a_app + np.array([0.0, 0.0, self.P.g]), axis=-1)
        return self.k_power * T ** 1.5 + self.p_avionics

    # ---------------------------------------------------------------- planner
    def _reached(self, prev, pos, idx, with_miss=False):
        """Per-sample: did the step prev->pos reach waypoint idx? With with_miss, also
        return whether it crossed a gate waypoint's plane outside the opening."""
        tgt = self.wp[idx]
        seg = pos - prev
        t = np.clip(np.sum((tgt - prev) * seg, axis=1) / np.maximum(np.sum(seg ** 2, axis=1), 1e-12), 0, 1)
        near = np.linalg.norm(prev + t[:, None] * seg - tgt, axis=1) <= self.wp_r[idx]

        # Crossing of the owning gate's plane in +normal, and where on the plane.
        gc, n = self.wp_gc[idx], self.wp_n[idx]
        s0 = np.sum((prev - gc) * n, axis=1)
        s1 = np.sum((pos - gc) * n, axis=1)
        cross = (s0 < 0.0) & (s1 >= 0.0) & self.wp_has_plane[idx]
        frac = np.where(cross, -s0 / np.where(cross, s1 - s0, 1.0), 0.0)
        x = prev + frac[:, None] * seg - gc
        lat, vert = np.abs(np.sum(x * self.wp_lat[idx], axis=1)), np.abs(x[:, 2])
        inside = (lat <= self.wp_half[idx, 0]) & (vert <= self.wp_half[idx, 1])
        reached = np.where(self.wp_gate[idx], cross & inside, near)
        if with_miss:
            in_full = (lat <= self.wp_full[idx, 0]) & (vert <= self.wp_full[idx, 1])
            return reached, cross & ~in_full & self.wp_gate[idx]
        return reached

    def _obstacle_cost(self, prev, pos, vel):
        p = self.params
        K = pos.shape[0]
        cost = np.zeros(K)
        out = np.any((pos < self.safe_lo) | (pos > self.safe_hi), axis=1)
        collided = out.copy()
        cost[out] += p["w_collision"]

        pts = np.concatenate([0.5 * (prev + pos), pos])
        speeds = np.linalg.norm(vel, axis=1)
        speed_factor = 1.0 + 0.25 * speeds / max(p["v_max"], 1e-3)
        r = p["drone_radius"]
        for shape, cull in zip(self.shapes, self.cull):
            d2 = shape.sdf_near(pts, max(cull, r + 0.01))
            sd = np.minimum(d2[:K], d2[K:])
            hit = sd <= r
            collided |= hit
            cost[hit] += p["w_collision"]
            eff = shape.safety_margin + 0.03 * speeds
            buf = (~hit) & (sd < eff)
            if np.any(buf):
                pen = (eff[buf] - sd[buf]) / np.maximum(eff[buf] - r, 1e-3)
                cost[buf] += p["w_proximity"] * speed_factor[buf] * (pen ** 2 + 0.5 * pen ** 4)
        return cost, collided

    def _rollout_cost(self, pos0, vel0, acc0, Upert, winds):
        """Roll out K control sequences (K, T, 3) and score them with the 2D cost.
        Returns (total cost, collided, paths (K, T+1, 3), predicted energy J)."""
        p = self.params
        K, T = Upert.shape[:2]
        pos = np.repeat(pos0[None], K, axis=0)
        vel = np.repeat(vel0[None], K, axis=0)
        acc = np.repeat(acc0[None], K, axis=0)
        idx = np.full(K, self.active, dtype=int)
        last = len(self.wp) - 1
        total = np.zeros(K)
        energy = np.zeros(K)
        collided = np.zeros(K, dtype=bool)
        paths = np.empty((K, T + 1, 3)); paths[:, 0] = pos0

        for t in range(T):
            prev = pos
            u = Upert[:, t]
            pos, vel, acc = self._step(pos, vel, acc, u, winds[:, t])
            paths[:, t + 1] = pos
            e_step = self.predicted_power(acc) * self.dt
            energy += e_step

            reached, missed = self._reached(prev, pos, idx, with_miss=True)
            reached &= (idx < last) & ~collided
            idx = idx + reached
            dist, direction = self._cost_to_go(pos, idx)
            stage = p["w_target"] * (dist + self.rem_from_wp[idx])
            stage -= p["w_vel_align"] * np.sum(vel * direction, axis=1)
            stage += p["w_ctrl"] * np.sum(u ** 2, axis=1) + p["w_gate_miss"] * missed
            stage += p["w_energy"] * e_step
            if t > 0:
                stage += p["w_smooth"] * np.sum((u - Upert[:, t - 1]) ** 2, axis=1)
            oc, hit = self._obstacle_cost(prev, pos, vel)
            collided |= hit
            oc[collided] += p["w_collision"]
            total += stage + oc

        total += p["w_terminal"] * (self._cost_to_go(pos, idx)[0] + self.rem_from_wp[idx])
        total[collided] += 5.0 * p["w_collision"]
        at_goal = idx == last
        total[at_goal] += 2.0 * np.linalg.norm(vel[at_goal], axis=1)
        return total, collided, paths, energy

    def plan(self, pos0, vel0, acc0=None):
        """One MPPI update (2D compute_control in 3D). Returns the first control."""
        p, K, T = self.params, self.K, self.T
        self.n_planner_runs += 1
        noise = self.rng.normal(0.0, self.sigma, size=(K, T, 3))
        Upert = self._clip_u(self.U[None] + noise)
        eff_noise = Upert - self.U[None]
        winds = self.wind_est + self.rng.normal(0.0, p["wind_rollout_sigma"], size=(K, T, 3))
        acc0 = np.zeros(3) if acc0 is None else acc0
        total, collided, paths, energy = self._rollout_cost(pos0, vel0, acc0, Upert, winds)

        w = np.exp(-(total - total.min()) / p["lambda_temp"])
        if np.any(~collided):
            w[collided] = 0.0
        w /= max(w.sum(), 1e-12)
        self.U = self._clip_u(self.U + np.einsum("k,ktj->tj", w, eff_noise))
        top = np.argsort(w)[-int(p["num_vis_samples"]):]
        self.sample_trajs = paths[top]                    # for plotting
        self.plan_energy = float(np.sum(w * energy))      # weighted predicted energy (J)

        # Nominal trajectory under the mean wind estimate (for plotting / inspection)
        traj = np.zeros((T + 1, 3)); traj[0] = pos0
        pp, vv, aa = pos0.copy(), vel0.copy(), acc0.copy()
        pw = np.zeros(T)
        for t in range(T):
            pp, vv, aa = self._step(pp, vv, aa, self.U[t], self.wind_est)
            traj[t + 1] = pp
            pw[t] = self.predicted_power(aa)
        self.plan_traj = traj
        self.plan_power = pw                              # predicted W along the plan
        self.all_collided = not np.any(~collided)

        u0 = self.U[0].copy()
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0.0
        return u0

    # -------------------------------------------------------------------- CBF
    def cbf_filter(self, pos, vel, u_nom):
        p = self.params
        u = self._clip_u(u_nom.copy())
        rel = vel - self.wind_est
        drag = self.c1 * rel + self.c2 * np.linalg.norm(rel) * rel
        cons = []
        for ax in range(3):
            e = np.zeros(3); e[ax] = 1.0
            cons.append((pos[ax] - self.bounds_lo[ax], e))
            cons.append((self.bounds_hi[ax] - pos[ax], -e))
        for s in self.obstacles:
            cons.append((float(s.sdf(pos[None])[0]), s.normal(pos)))
        names = self._cbf_names()
        clear = p["drone_radius"] + p["cbf_clearance_extra"]
        k1, k2 = p["cbf_k1"], p["cbf_k2"]
        for _ in range(3):
            for (sd, n), name in zip(cons, names):
                h = sd - clear
                if h > p["cbf_activation"]:
                    continue
                rhs = -(k1 + k2) * float(vel @ n) - k1 * k2 * h
                acc_n = float((u - drag) @ n)
                if acc_n < rhs:
                    self._cbf_note(name, rhs - acc_n)
                    u = self._clip_u(u + (rhs - acc_n) * n)
        return u

    # CBF logging (bookkeeping only: nothing here feeds back into the command).
    _WALLS = ("wall_x_lo", "wall_x_hi", "wall_y_lo", "wall_y_hi", "floor", "ceiling")

    def _cbf_names(self):
        return list(self._WALLS) + [s.name for s in self.obstacles]

    def _cbf_log_reset(self):
        self.cbf_log = {"calls": 0, "changed": 0, "episodes": 0, "du": [], "barrier": {}}
        self._cbf_prev_changed = False
        self._cbf_step = {}

    def _cbf_note(self, name, amount):
        """A barrier corrected the command in this filter call, by `amount` (m/s^2 along its normal)."""
        self._cbf_step[name] = self._cbf_step.get(name, 0.0) + float(amount)

    def _cbf_apply(self, pos, vel, u):
        """The command with the CBF applied (if enabled), logging the intervention."""
        if not self.params["cbf"]:
            return u
        self._cbf_step = {}
        uf = self.cbf_filter(pos, vel, u)
        lg = self.cbf_log
        lg["calls"] += 1
        du = float(np.linalg.norm(np.asarray(uf, float) - self._clip_u(np.asarray(u, float))))
        changed = du > 0.0
        if changed:
            lg["changed"] += 1
            lg["du"].append(du)
            if not self._cbf_prev_changed:
                lg["episodes"] += 1
            if self._cbf_step:
                top = max(self._cbf_step, key=self._cbf_step.get)
                lg["barrier"][top] = lg["barrier"].get(top, 0) + 1
        self._cbf_prev_changed = changed
        return uf

    def cbf_summary(self):
        """Per-run CBF statistics. Fractions are of filter calls (20 Hz control ticks, plus
        new-plan arrivals with compute latency); |du| = |u_filtered - u_nominal| in m/s^2,
        u_nominal being the command after the filter's own saturation (so clipping alone
        does not count); dominant barrier = the one that corrected the command most often."""
        lg = getattr(self, "cbf_log", None)
        if not self.params.get("cbf", False) or lg is None:
            return {"cbf_enabled": bool(self.params.get("cbf", False)), "cbf_calls": 0,
                    "cbf_intervention_frac": float("nan"), "cbf_episodes": 0,
                    "cbf_du_mean": float("nan"), "cbf_du_max": float("nan"),
                    "cbf_top_barrier": "", "cbf_top_barrier_frac": float("nan"), "cbf_barriers": ""}
        du = np.asarray(lg["du"], float)
        bar = sorted(lg["barrier"].items(), key=lambda kv: -kv[1])
        return {"cbf_enabled": True, "cbf_calls": lg["calls"],
                "cbf_intervention_frac": lg["changed"] / max(lg["calls"], 1),
                "cbf_episodes": lg["episodes"],
                "cbf_du_mean": float(du.mean()) if len(du) else 0.0,
                "cbf_du_max": float(du.max()) if len(du) else 0.0,
                "cbf_top_barrier": bar[0][0] if bar else "",
                "cbf_top_barrier_frac": bar[0][1] / lg["changed"] if bar else float("nan"),
                "cbf_barriers": ";".join(f"{k}:{v}" for k, v in bar)}

    # ------------------------------------------------------------------- loop
    def _reset_sums(self):
        self._thrust_sum, self._vel_sum = np.zeros(3), np.zeros(3)
        self._D_sum, self._n = np.zeros((3, 3)), 0

    def _accumulate(self, obs):
        """Per control step: thrust acceleration actually applied, and the drag matrix.

        The 2D observer compared the realized acceleration with the commanded one.
        Here the attitude loop needs ~0.1 s to tilt, and that lag divided by the small
        Crazyflie drag (~0.25 1/s) swamps the estimate. So the residual is taken
        against the thrust really produced (motor forces along body z) and inverted
        through the Förster drag model the sim uses: a_drag = D (v - w),
        D = R K_aero R^T sum(rotor speed) / m.
        """
        R, f = obs["R"], obs["u_prev"]
        a_thrust = R[:, 2] * np.sum(f) / self.P.m - np.array([0.0, 0.0, self.P.g])
        w_sum = float(np.sum(thrust_to_rotor_speed(f, self.P)))
        self._thrust_sum += a_thrust
        self._D_sum += R @ self.P.K_aero @ R.T * (w_sum / self.P.m)
        self._vel_sum += obs["vel"]
        self._n += 1

    def _update_wind(self, t, vel):
        p = self.params
        if p["wind_source"] == "none" or self._last_plan is None or self._n == 0:
            return
        t0, v0 = self._last_plan
        a_real = (vel - v0) / max(t - t0, 1e-6)
        a_drag = a_real - self._thrust_sum / self._n
        D, v_mean = self._D_sum / self._n, self._vel_sum / self._n
        try:
            v_rel = np.linalg.solve(D, a_drag)
        except np.linalg.LinAlgError:
            return
        inferred = np.clip(v_mean - v_rel, -p["wind_clip"], p["wind_clip"])
        a = p["wind_filter"]
        self.wind_est = (1.0 - a) * self.wind_est + a * inferred

    def _advance_waypoint(self, obs):
        # Gates: the env decides. Approach points: reached within checkpoint_radius.
        self.active = max(self.active, self._first_wp_of_gate(obs["gate_index"]))
        i = self.active
        if i < len(self.wp) - 1 and not self.wp_gate[i]:
            if self._reached(self._prev_pos[None], obs["pos"][None], np.array([i]))[0]:
                self.active += 1
        self._prev_pos = obs["pos"].copy()

    def compute(self, obs):
        if self.latency_model is not None:
            return self._compute_latency(obs)
        t, pos, vel = obs["t"], obs["pos"], obs["vel"]
        self._advance_waypoint(obs)
        if self._last_plan is not None:
            self._accumulate(obs)
        if t >= self.next_plan_t - 1e-9:
            if self.params["wind_source"] == "oracle":
                self.wind_est = obs["wind"].copy()
            else:
                self._update_wind(t, vel)
            a_now = obs["R"][:, 2] * np.sum(obs["u_prev"]) / self.P.m - np.array([0.0, 0.0, self.P.g])
            u = self.plan(pos, vel, a_now)
            self.u_hold = self._cbf_apply(pos, vel, u)
            self._last_plan = (t, vel.copy())
            self._reset_sums()
            self.next_plan_t = t + self.dt
            self.plan_times.append(t)
        return self.track_acceleration(self.u_hold, self.yaw, obs)

    # ------------------------------------------------------ compute latency
    # With latency_model set, a replan started at t0 (from the state at t0)
    # becomes available only at t0 + its estimated solve time. Until then the
    # controller keeps flying the previous plan: its control sequence indexed
    # by the time since that plan started, plus its feedback to the nominal
    # trajectory where it has one (Tube-MPPI, iCEM). The next replan starts when
    # the planner is free: a planner slower than its interval falls behind
    # (replans less often, on staler states) instead of the sim waiting for it.
    # The 20 Hz low level (wind observer, plan following, CBF) and the 500 Hz
    # attitude loop run on time. With a zero latency this reproduces compute().
    def _lat_reset(self):
        self._job = None                   # plan being computed (not yet available)
        self._active = None                # plan being flown
        self._next_job_t = -1.0
        self._job_t_prev = None
        self.latency_log = []              # solve time of every replan (s)
        self.plan_age_log = []             # age of the plan flown, at every 20 Hz tick (s)

    def _planner_interval(self):
        return self.dt

    def _elapsed_steps(self, t):
        """Plan steps since the previous replan started (1 when it keeps up)."""
        if self._job_t_prev is None:
            return 1
        return max(1, int(round((t - self._job_t_prev) / self.dt)))

    def _shift_warm_start(self, m):
        """Advance the warm start by m extra plan steps (plan() already shifts by one)."""
        if m <= 0:
            return
        if m >= len(self.U):
            self.U[:] = 0.0
            return
        self.U[:-m] = self.U[m:].copy()
        self.U[-m:] = 0.0

    def _run_planner(self, t, pos, vel, acc):
        """One replan from the state at t. Returns the plan: control sequence U (n, 3) from t on,
        optionally a nominal trajectory Xp, Xv (n+1, 3) with feedback gains kp, kv."""
        self._shift_warm_start(self._elapsed_steps(t) - 1)
        u0 = self.plan(pos, vel, acc)
        return {"U": np.vstack([u0[None], self.U[:-1]])}

    def _follow(self, plan, t, pos, vel):
        k = int(np.floor((t - plan["t0"]) / self.dt + 1e-6))
        k = min(max(k, 0), len(plan["U"]) - 1)
        u = plan["U"][k]
        if "Xp" in plan:
            u = u + plan["kp"] * (plan["Xp"][k] - pos) + plan["kv"] * (plan["Xv"][k] - vel)
        return self._clip_u(u)

    def _compute_latency(self, obs):
        from .. import mcu
        t, pos, vel = obs["t"], obs["pos"], obs["vel"]
        self._advance_waypoint(obs)
        if self._last_plan is not None:
            self._accumulate(obs)
        tick = t >= self.next_plan_t - 1e-9                 # 20 Hz low-level tick
        if tick:
            if self.params["wind_source"] == "oracle":
                self.wind_est = obs["wind"].copy()
            else:
                self._update_wind(t, vel)
            self._last_plan = (t, vel.copy())
            self._reset_sums()
            self.next_plan_t = t + self.dt
        new = False
        if self._job is not None and t >= self._job["ready"] - 1e-9:
            self._active, self._job, new = self._job, None, True
        if self._job is None and t >= self._next_job_t - 1e-9:
            a_now = obs["R"][:, 2] * np.sum(obs["u_prev"]) / self.P.m - np.array([0.0, 0.0, self.P.g])
            c0 = mcu.snapshot(self)
            plan = self._run_planner(t, pos, vel, a_now)
            lat = float(self.latency_model(self, mcu.delta(c0, mcu.snapshot(self))))
            plan.update(t0=t, ready=t + lat, latency=lat)
            self._job_t_prev = t
            self.plan_times.append(t)
            self.latency_log.append(lat)
            self._next_job_t = t + max(self._planner_interval(), lat)
            if lat <= 0.0:
                self._active, new = plan, True
            else:
                self._job = plan
        if tick or new:
            u = np.zeros(3) if self._active is None else self._follow(self._active, t, pos, vel)
            self.u_hold = self._cbf_apply(pos, vel, u)
            if tick:
                self.plan_age_log.append(t - self._active["t0"] if self._active is not None else t)
        return self.track_acceleration(self.u_hold, self.yaw, obs)
