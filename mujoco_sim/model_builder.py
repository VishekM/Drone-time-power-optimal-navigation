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


def build_mjcf(cfg: Config, P: CrazyflieParams) -> str:
    w, s = cfg.world, cfg.sim
    lo, hi = np.asarray(w.bounds_min, float), np.asarray(w.bounds_max, float)
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    J = P.J
    arm_len = P.arm

    # ---- drone body ---------------------------------------------------------
    rotors, arms, sites, actuators = [], [], [], []
    for i, p in enumerate(motor_positions(P), start=1):
        sites.append(f'<site name="motor{i}" pos="{_v(p)}" size="0.004"/>')
        rotors.append(
            f'<geom name="rotor{i}" class="visual" type="cylinder" pos="{_v(p + [0, 0, 0.006])}" '
            f'size="0.023 0.001" rgba="0.6 0.6 0.6 0.35"/>')
        arms.append(
            f'<geom name="arm{i}" class="visual" type="capsule" fromto="0 0 0 {_v(p)}" size="0.003"/>')
        gear = [0, 0, 1, 0, 0, P.spin[i - 1] * P.c_yaw]
        actuators.append(
            f'<motor name="m{i}" site="motor{i}" gear="{_v(gear)}" ctrllimited="true" '
            f'ctrlrange="0 {P.f_max:.9g}"/>')

    drone = f"""
    <body name="drone" pos="{_v(w.start_pos)}" quat="{_v(yaw_quat(w.start_yaw_deg))}">
      <freejoint name="drone_root"/>
      <inertial pos="0 0 0" mass="{P.m:.9g}"
                fullinertia="{_v([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]])}"/>
      <geom name="drone_collision" type="sphere" size="{cfg.drone.collision_radius:.9g}"
            contype="1" conaffinity="1" rgba="0.2 0.6 1 0.08" group="3"/>
      <geom name="hull" class="visual" type="box" size="{arm_len * 0.35:.9g} {arm_len * 0.35:.9g} 0.006"
            rgba="0.15 0.15 0.15 1"/>
      <geom name="nose" class="visual" type="sphere" pos="{arm_len * 0.4:.9g} 0 0.004" size="0.005"
            rgba="1 0.2 0.2 1"/>
      {''.join(arms)}
      {''.join(rotors)}
      {''.join(sites)}
      <site name="imu" pos="0 0 0" size="0.003"/>
      <camera name="fpv" pos="0.01 0 0.01" xyaxes="0 -1 0 0 0 1" fovy="90"/>
    </body>"""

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
    obstacles = [
        f'<geom name="{o.name or f"obstacle{i}"}" class="obstacle" type="{o.type}" pos="{_v(o.pos)}" '
        f'size="{_v(o.size)}" euler="{_v(o.euler_deg)}"/>'
        for i, o in enumerate(w.obstacles)]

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
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.72 0.72 0.72"
             width="512" height="512" mark="edge" markrgb="0.6 0.6 0.6"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true"/>
  </asset>
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="1" rgba="0.3 0.3 0.3 1"/>
    </default>
    <default class="obstacle">
      <geom contype="1" conaffinity="1" rgba="0.55 0.6 0.68 1"/>
    </default>
  </default>
  <worldbody>
    <light pos="{_v(centre + [0, 0, half[2] + 3])}" dir="0 0 -1" directional="true"/>
    <camera name="overview" pos="{_v(cam_pos)}" mode="targetbody" target="drone"/>
    {floor}
    <site name="goal" pos="{_v(w.goal_pos)}" type="sphere" size="{w.goal_radius:.9g}" rgba="0.1 0.8 0.2 0.35"/>
    {''.join(gates)}
    {''.join(obstacles)}
    {drone}
  </worldbody>
  <actuator>
    {''.join(actuators)}
  </actuator>
  <sensor>
    <framepos name="pos" objtype="body" objname="drone"/>
    <framequat name="quat" objtype="body" objname="drone"/>
    <framelinvel name="linvel" objtype="body" objname="drone"/>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accel" site="imu"/>
  </sensor>
</mujoco>
"""
