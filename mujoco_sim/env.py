"""DroneEnv: the simulation loop around a MuJoCo model.

    env = DroneEnv(cfg)
    obs = env.reset()
    while not env.done:
        u = controller.compute(obs)      # 4 motor thrusts [N]
        obs, info = env.step(u)

One env.step() lasts one control period (sim.control_dt) and runs
control_dt / physics_dt MuJoCo steps with u held constant. On every physics
step the env:
  * applies Förster rotor drag (drone_spec.drag_force_body) using velocity
    relative to the wind, as an external force on the drone,
  * advances the wind and battery models.
After each control period it checks gates, goal, collisions and bounds.

The state vector matches drone_spec.py:
  x = [p (3, world), v (3, world), q (4, wxyz body->world), omega (3, body)]
MuJoCo's free joint uses these same conventions, so qpos/qvel map to it directly.
"""

from __future__ import annotations

import mujoco
import numpy as np

from drone_spec import drag_force_body, hover_input, quat_to_rotmat

from .battery import make_battery
from .config import Config
from .model_builder import build_mjcf, gate_geom_name
from .wind import make_wind


class DroneEnv:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.P = cfg.drone.build_params()
        self.xml = build_mjcf(cfg, self.P)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)

        self._bind("")
        self.wind = make_wind(cfg.wind)
        self.battery = make_battery(cfg.battery, self.P)
        self.reset()

    def _bind(self, prefix: str) -> None:
        """Look up this drone's body, joint, actuators and collision geom (prefix "" = the
        single-drone model; "d3_" = drone 3 of a multi-drone scene, see multi_env.py)."""
        cfg = self.cfg
        self.prefix = prefix
        self.physics_dt = cfg.sim.physics_dt
        self.control_dt = cfg.sim.control_dt
        self.n_substeps = int(round(self.control_dt / self.physics_dt))

        name = lambda t, n: mujoco.mj_name2id(self.model, t, prefix + n)   # noqa: E731
        self.body_id = name(mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.drone_geom = name(mujoco.mjtObj.mjOBJ_GEOM, "drone_collision")
        jnt = name(mujoco.mjtObj.mjOBJ_JOINT, "drone_root")
        self._qa, self._va = int(self.model.jnt_qposadr[jnt]), int(self.model.jnt_dofadr[jnt])
        self._ca = name(mujoco.mjtObj.mjOBJ_ACTUATOR, "m1")
        self._geom_label = {}   # geom id -> "gate2", "obstacle:pillar", "floor"
        for i, _ in enumerate(cfg.world.gates):
            for part in ("top", "bottom", "left", "right"):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gate_geom_name(i, part))
                self._geom_label[gid] = f"gate{i}"
        for i, o in enumerate(cfg.world.obstacles):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, o.name or f"obstacle{i}")
            self._geom_label[gid] = f"obstacle:{o.name or i}"
        if cfg.world.floor:
            self._geom_label[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")] = "floor"

        # Gate geometry used for pass detection
        self.gate_centres = np.array([g.pos for g in cfg.world.gates], dtype=float).reshape(-1, 3)
        yaws = np.deg2rad([g.yaw_deg for g in cfg.world.gates])
        self.gate_normals = np.column_stack([np.cos(yaws), np.sin(yaws), np.zeros_like(yaws)])
        self.gate_laterals = np.column_stack([-np.sin(yaws), np.cos(yaws), np.zeros_like(yaws)])
        self.gate_half = np.array([[g.width / 2, g.height / 2] for g in cfg.world.gates]).reshape(-1, 2)
        self.goal = np.asarray(cfg.world.goal_pos, dtype=float)
        self.bounds_lo = np.asarray(cfg.world.bounds_min, dtype=float)
        self.bounds_hi = np.asarray(cfg.world.bounds_max, dtype=float)

    # ------------------------------------------------------------------ API
    def reset(self, seed: int | None = None, state: np.ndarray | None = None) -> dict:
        """Reset to the configured start (or to a given 13-dim state)."""
        mujoco.mj_resetData(self.model, self.data)
        if state is not None:
            self.set_state(state)
        rng = np.random.default_rng(self.cfg.sim.seed if seed is None else seed)
        self.wind.reset(rng)
        self._reset_drone()
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def _reset_drone(self) -> None:
        """Per-drone episode state (the model data and the wind are reset by the caller)."""
        self.battery.reset()
        self.u = hover_input(self.P)
        self.gate_index = 0
        self._prev_side = None
        self.done = False
        self.termination = None
        self.collisions: list[str] = []
        self.wind_now = np.zeros(3)

    def step(self, u) -> tuple[dict, dict]:
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        u = np.asarray(u, dtype=float).reshape(4)
        if not np.all(np.isfinite(u)):
            raise ValueError(f"non-finite motor command {u}")
        self.u = np.clip(u, self.P.f_min, self.P.f_max)
        self.data.ctrl[self._ca:self._ca + 4] = self.u

        for _ in range(self.n_substeps):
            self.wind_now = self.wind.velocity(self.position, self.time)
            self._apply_aero_forces()
            mujoco.mj_step(self.model, self.data)
            self.wind.step(self.physics_dt)
            if self.cfg.battery.enabled:
                self.battery.step(self.u, self.physics_dt)

        return self._after_step()

    def _after_step(self) -> tuple[dict, dict]:
        events = self._update_progress()
        self._check_termination()
        info = {"events": events, "done": self.done, "termination": self.termination}
        return self.observation(), info

    # -------------------------------------------------------------- state
    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def position(self) -> np.ndarray:
        return self.data.qpos[self._qa:self._qa + 3].copy()

    def get_state(self) -> np.ndarray:
        """13-dim state [p, v, q, omega] in drone_spec.py conventions."""
        q = self.data.qpos[self._qa:self._qa + 7]
        v = self.data.qvel[self._va:self._va + 6]
        return np.concatenate([q[0:3], v[0:3], q[3:7], v[3:6]])

    def set_state(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=float)
        qa, va = self._qa, self._va
        self.data.qpos[qa:qa + 3], self.data.qpos[qa + 3:qa + 7] = x[0:3], x[6:10] / np.linalg.norm(x[6:10])
        self.data.qvel[va:va + 3], self.data.qvel[va + 3:va + 6] = x[3:6], x[10:13]
        mujoco.mj_forward(self.model, self.data)

    def observation(self) -> dict:
        x = self.get_state()
        if self.gate_index < len(self.gate_centres):
            target, normal = self.gate_centres[self.gate_index], self.gate_normals[self.gate_index]
        else:
            target, normal = self.goal, None
        return {
            "t": self.time,
            "state": x,
            "pos": x[0:3], "vel": x[3:6], "quat": x[6:10], "omega": x[10:13],
            "R": quat_to_rotmat(x[6:10]),
            "u_prev": self.u.copy(),
            "gate_index": self.gate_index,
            "num_gates": len(self.gate_centres),
            "target": target.copy(),
            "target_normal": None if normal is None else normal.copy(),
            "goal": self.goal.copy(),
            "wind": self.wind_now.copy(),
            "battery": self.battery.state(),
        }

    # ---------------------------------------------------------- internals
    def _apply_aero_forces(self) -> None:
        f = np.zeros(3)
        if self.cfg.sim.use_drag:
            q = self.data.qpos[self._qa + 3:self._qa + 7]
            R = quat_to_rotmat(q)
            v_rel = self.data.qvel[self._va:self._va + 3] - self.wind_now
            f = R @ drag_force_body(v_rel, R, self.u, self.P)
        self.data.xfrc_applied[self.body_id, 0:3] = f   # world-frame force at the CoM
        self.data.xfrc_applied[self.body_id, 3:6] = 0.0

    def _update_progress(self) -> list[str]:
        events = []
        p = self.position
        if self.gate_index < len(self.gate_centres):
            k = self.gate_index
            rel = p - self.gate_centres[k]
            side = float(rel @ self.gate_normals[k])
            if self._prev_side is not None and self._prev_side < 0.0 <= side:
                lat, vert = abs(rel @ self.gate_laterals[k]), abs(rel[2])
                if lat <= self.gate_half[k, 0] and vert <= self.gate_half[k, 1]:
                    events.append(f"gate{k}_passed")
                    self.gate_index += 1
                    side = None
                else:
                    events.append(f"gate{k}_missed")
            self._prev_side = side
        return events

    def _contacts(self) -> list[str]:
        hits = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if self.drone_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.drone_geom else c.geom1
                hits.append(self._geom_label.get(int(other), f"geom{other}"))
        return hits

    def _check_termination(self) -> None:
        p = self.position
        hits = self._contacts()
        self.collisions.extend(h for h in hits if h not in self.collisions)
        reason = None
        if not np.all(np.isfinite(self.data.qpos[self._qa:self._qa + 7])):
            reason = "unstable"
        elif hits and self.cfg.sim.terminate_on_collision:
            reason = f"collision:{hits[0]}"
        elif np.any(p < self.bounds_lo) or np.any(p > self.bounds_hi):
            reason = "out_of_bounds"
        elif (self.gate_index >= len(self.gate_centres)
              and np.linalg.norm(p - self.goal) <= self.cfg.world.goal_radius):
            reason = "goal"
        elif self.battery.empty:
            reason = "battery_empty"
        elif self.time >= self.cfg.sim.duration - 1e-9:
            reason = "timeout"
        if reason:
            self.done, self.termination = True, reason
