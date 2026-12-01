"""Baseline: waypoint-following geometric controller (Lee, Leok & McClamroch, 2010).

It flies to each gate centre in turn, aiming a little past the gate along its
normal, then to the goal. It's a reference to check the framework and to compare
MPPI/LQR/etc. against, not an optimised planner.

Gains are given as natural frequency (rad/s) and damping ratio and scaled by
the inertia, so they still make sense if you change the drone parameters.
"""

from __future__ import annotations

import numpy as np

from .base import Controller, register


def _vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


@register("geometric")
class GeometricController(Controller):
    defaults = {
        "kp": [4.0, 4.0, 6.0],          # position gain (1/s^2)
        "kd": [3.0, 3.0, 4.0],          # velocity gain (1/s)
        "max_pos_err": 0.8,             # clip on position error (m): sets cruise speed
        "max_tilt_deg": 35.0,
        "att_wn": [25.0, 25.0, 8.0],    # attitude natural frequency roll/pitch/yaw (rad/s)
        "att_zeta": [0.9, 0.9, 0.9],
        "gate_overshoot": 0.4,          # aim this far past each gate along its normal (m)
        "approach_dist": 0.5,           # line up this far in front of each gate (m)
        "align_tol": 0.12,              # off-axis distance that counts as lined up (m)
        "yaw_deg": None,                # fixed yaw; None -> keep the start yaw
    }

    def reset(self, obs):
        p = self.params
        Jd = np.diag(self.P.J)
        wn, zeta = np.asarray(p["att_wn"], float), np.asarray(p["att_zeta"], float)
        self.KR = Jd * wn ** 2
        self.Kw = Jd * 2.0 * zeta * wn
        self.kp, self.kd = np.asarray(p["kp"], float), np.asarray(p["kd"], float)
        self.yaw = np.deg2rad(p["yaw_deg"] if p["yaw_deg"] is not None else self.world.start_yaw_deg)
        self.tan_tilt = np.tan(np.deg2rad(p["max_tilt_deg"]))
        self._aligned_gate = -1

    def compute(self, obs):
        pos, vel = obs["pos"], obs["vel"]

        target = obs["target"]
        n_gate = obs["target_normal"]
        if n_gate is not None:
            # Line up on the gate axis first, then fly straight through it.
            rel = pos - target
            off_axis = np.linalg.norm(rel - (rel @ n_gate) * n_gate)
            if self._aligned_gate != obs["gate_index"] and off_axis < self.params["align_tol"]:
                self._aligned_gate = obs["gate_index"]
            if self._aligned_gate == obs["gate_index"]:
                target = target + self.params["gate_overshoot"] * n_gate
            else:
                target = target - self.params["approach_dist"] * n_gate

        e = target - pos
        n = np.linalg.norm(e)
        if n > self.params["max_pos_err"]:
            e *= self.params["max_pos_err"] / n

        return self.track_acceleration(self.kp * e - self.kd * vel, self.yaw, obs)

    def track_acceleration(self, a_des, yaw: float, obs) -> np.ndarray:
        """Motor thrusts that produce world acceleration a_des (gravity excluded) at heading yaw [rad]."""
        P = self.P
        R, omega = obs["R"], obs["omega"]

        # Gravity compensation + tilt limit
        a = np.array(a_des, dtype=float)
        a[2] += P.g
        a[2] = max(a[2], 0.2 * P.g)
        horiz = np.linalg.norm(a[:2])
        if horiz > self.tan_tilt * a[2]:
            a[:2] *= self.tan_tilt * a[2] / horiz

        # Collective thrust along current body z
        b3 = R[:, 2]
        thrust = P.m * float(a @ b3)

        # Desired attitude
        b3d = a / np.linalg.norm(a)
        b1c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])

        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        torque = -self.KR * eR - self.Kw * omega + np.cross(omega, P.J @ omega)
        return self.wrench_to_motors(thrust, torque)
