"""Builds the MJCF (MuJoCo XML) model from a Config.

The drone is a single free-floating rigid body with the CrazyflieParams mass and
full inertia. Each motor is a MuJoCo <motor> actuator on a site at the motor
position: it pushes along body +z with force = ctrl [N], and its gear adds the
reaction torque spin_i * c_yaw * f_i about body z. That reproduces the
drone_spec.py mixer exactly, so ctrl = [f1, f2, f3, f4] in Newtons.
"""

from __future__ import annotations

import numpy as np

from drone_spec import CrazyflieParams

from .config import Config


def _v(x) -> str:
    return " ".join(f"{float(a):.9g}" for a in np.ravel(x))


def yaw_quat(yaw_deg: float) -> np.ndarray:
    h = np.deg2rad(yaw_deg) / 2.0
    return np.array([np.cos(h), 0.0, 0.0, np.sin(h)])


def motor_positions(P: CrazyflieParams) -> np.ndarray:
    """(4, 3) motor positions in the body frame, same order as the drone_spec mixer."""
    d = P.d
    return np.array([[d, -d, 0.0], [-d, -d, 0.0], [-d, d, 0.0], [d, d, 0.0]])


def gate_geom_name(i: int, part: str) -> str:
    return f"gate{i}_{part}"


def build_mjcf(cfg: Config, P: CrazyflieParams, drones: list[dict] | None = None) -> str:
    """drones: None for the single drone (names drone, drone_collision, m1..m4). For several
    drones in one scene, a list of {"prefix": "d0_", "rgba": [r, g, b, a]}: every name gets the
    prefix, and drone collision geoms get contype 2 / conaffinity 1, so they collide with the
    world (contype 1) but never with each other."""
    if drones is None:
        return _build(cfg, P, [{"prefix": "", "rgba": cfg.visual.drone_rgba, "contype": 1}])
    return _build(cfg, P, [{**d, "contype": 2} for d in drones])


def _drone_xml(cfg, P, prefix, rgba, contype):
    w, vis = cfg.world, cfg.visual
    J = P.J
    arm_len = P.arm
    k = float(vis.drone_scale)
    body_rgba = _v(rgba)
    rotors, arms, sites, actuators = [], [], [], []
    for i, p in enumerate(motor_positions(P), start=1):
        sites.append(f'<site name="{prefix}motor{i}" pos="{_v(p)}" size="0.004"/>')
        rotor_rgba = "0.2 0.9 1 0.55" if i in (1, 4) else "0.9 0.9 0.9 0.45"   # front rotors cyan
        rotors.append(
            f'<geom name="{prefix}rotor{i}" class="visual" type="cylinder" pos="{_v(k * (p + [0, 0, 0.006]))}" '
            f'size="{0.023 * k:.9g} {0.001 * k:.9g}" rgba="{rotor_rgba}"/>')
        arms.append(
            f'<geom name="{prefix}arm{i}" class="visual" type="capsule" fromto="0 0 0 {_v(k * p)}" '
            f'size="{0.003 * k:.9g}" rgba="{body_rgba}"/>')
        gear = [0, 0, 1, 0, 0, P.spin[i - 1] * P.c_yaw]
        actuators.append(
            f'<motor name="{prefix}m{i}" site="{prefix}motor{i}" gear="{_v(gear)}" ctrllimited="true" '
            f'ctrlrange="0 {P.f_max:.9g}"/>')
    body = f"""
    <body name="{prefix}drone" pos="{_v(w.start_pos)}" quat="{_v(yaw_quat(w.start_yaw_deg))}">
      <freejoint name="{prefix}drone_root"/>
      <inertial pos="0 0 0" mass="{P.m:.9g}"
                fullinertia="{_v([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]])}"/>
      <geom name="{prefix}drone_collision" type="sphere" size="{cfg.drone.collision_radius:.9g}"
            contype="{contype}" conaffinity="1" rgba="0.2 0.6 1 0.08" group="3"/>
      <geom name="{prefix}hull" class="visual" type="box"
            size="{arm_len * 0.35 * k:.9g} {arm_len * 0.35 * k:.9g} {0.006 * k:.9g}" rgba="{body_rgba}"/>
      <geom name="{prefix}nose" class="visual" type="sphere" pos="{arm_len * 0.45 * k:.9g} 0 {0.004 * k:.9g}"
            size="{0.008 * k:.9g}" rgba="1 1 0.2 1"/>
      {''.join(arms)}
      {''.join(rotors)}
      {''.join(sites)}
      <site name="{prefix}imu" pos="0 0 0" size="0.003"/>
      <camera name="{prefix}fpv" pos="0.01 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="90"/>
    </body>"""
    sensors = f"""
    <framepos name="{prefix}pos" objtype="body" objname="{prefix}drone"/>
    <framequat name="{prefix}quat" objtype="body" objname="{prefix}drone"/>
    <framelinvel name="{prefix}linvel" objtype="body" objname="{prefix}drone"/>
    <gyro name="{prefix}gyro" site="{prefix}imu"/>
    <accelerometer name="{prefix}accel" site="{prefix}imu"/>"""
    return body, "".join(actuators), sensors


def _build(cfg: Config, P: CrazyflieParams, drones: list[dict]) -> str:
    w, s = cfg.world, cfg.sim
    lo, hi = np.asarray(w.bounds_min, float), np.asarray(w.bounds_max, float)
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    vis = cfg.visual
    parts = [_drone_xml(cfg, P, d["prefix"], d["rgba"], d["contype"]) for d in drones]
    drone = "".join(p[0] for p in parts)
    actuators = "".join(p[1] for p in parts)
    sensors = "".join(p[2] for p in parts)

    # ---- gates (4 bars around the opening; opening normal = body +x) -------
    gates = []
    for i, g in enumerate(w.gates):
        t, hw, hh = g.frame, g.width / 2.0, g.height / 2.0
        bars = {
            "top":    ([0, 0, hh + t / 2], [t / 2, hw + t, t / 2]),
            "bottom": ([0, 0, -hh - t / 2], [t / 2, hw + t, t / 2]),
            "left":   ([0, hw + t / 2, 0], [t / 2, t / 2, hh]),
            "right":  ([0, -hw - t / 2, 0], [t / 2, t / 2, hh]),
        }
        geoms = "".join(
            f'<geom name="{gate_geom_name(i, k)}" class="obstacle" type="box" pos="{_v(p)}" '
            f'size="{_v(sz)}" rgba="1 0.55 0 1"/>' for k, (p, sz) in bars.items())
        gates.append(
            f'<body name="{g.name or f"gate{i}"}" pos="{_v(g.pos)}" euler="0 0 {g.yaw_deg:.9g}">'
            f'{geoms}<site name="gate{i}_centre" size="0.01" rgba="1 0.55 0 0.5"/></body>')

    # ---- obstacles -----------------------------------------------------------
    obstacles, meshes = [], []
    for i, o in enumerate(w.obstacles):
        name = o.name or f"obstacle{i}"
        if o.type == "prism":
            # Extrude the polygon to a convex mesh; vertices are in the geom frame.
            v2, hh = np.asarray(o.vertices, dtype=float), float(o.size[0])
            verts = np.vstack([np.column_stack([v2, np.full(len(v2), z)]) for z in (-hh, hh)])
            meshes.append(f'<mesh name="{name}_mesh" vertex="{_v(verts)}"/>')
            shape = f'type="mesh" mesh="{name}_mesh"'
        else:
            shape = f'type="{o.type}" size="{_v(o.size)}"'
        obstacles.append(
            f'<geom name="{name}" class="obstacle" {shape} pos="{_v(o.pos)}" euler="{_v(o.euler_deg)}"/>')

    floor = (f'<geom name="floor" type="plane" pos="{_v([centre[0], centre[1], lo[2]])}" '
             f'size="{_v([half[0] + 1, half[1] + 1, 0.1])}" material="grid" contype="1" conaffinity="1"/>'
             if w.floor else "")

    cam_pos = centre + np.array([-half[0] - 2.0, -half[1] - 2.0, half[2] + 2.0])

    return f"""<mujoco model="drone_world">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{s.physics_dt:.9g}" gravity="0 0 {-P.g:.9g}" integrator="{s.integrator}"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.3 0.4 0.55"
             width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.42 0.44 0.47" rgb2="0.36 0.38 0.41"
             width="512" height="512" mark="edge" markrgb="0.6 0.6 0.6"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true"/>
    {''.join(meshes)}
  </asset>
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="1" rgba="0.3 0.3 0.3 1"/>
    </default>
    <default class="obstacle">
      <geom contype="1" conaffinity="1" rgba="0.55 0.6 0.68 {vis.obstacle_alpha:.9g}"/>
    </default>
  </default>
  <worldbody>
    <light pos="{_v(centre + [0, 0, half[2] + 3])}" dir="0 0 -1" directional="true"/>
    <camera name="overview" pos="{_v(cam_pos)}" mode="targetbody" target="{drones[0]["prefix"]}drone"/>
    {floor}
    <site name="goal" pos="{_v(w.goal_pos)}" type="sphere" size="{w.goal_radius:.9g}" rgba="0.1 0.8 0.2 0.35"/>
    {''.join(gates)}
    {''.join(obstacles)}
    {drone}
  </worldbody>
  <actuator>
    {actuators}
  </actuator>
  <sensor>{sensors}
  </sensor>
</mujoco>
"""
