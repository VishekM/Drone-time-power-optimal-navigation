"""Several drones on the same course at once, in one MuJoCo scene ("ghost race").

    env = MultiDroneEnv(base_cfg, [cfg_a, cfg_b, ...], labels, colors)
    obs = env.reset()                         # list, one obs per drone
    while not env.all_done:
        us = {i: ctrl[i].compute(obs[i]) for i in env.active}
        obs, infos = env.step(us)

The drones do not interact:
  - drone collision geoms have contype 2 / conaffinity 1 and the world contype 1,
    so a drone touches obstacles, gates and the floor but never another drone;
  - there is no downwash: each drone's drag uses only its own velocity and the wind;
  - every drone is its own free body (independent degrees of freedom), so the
    rigid-body integration of one does not depend on the others.
They share ONE wind field: one WindModel instance, reset with the run's seed and
stepped once per physics step, sampled at each drone's own position. Its random
parts (OU gust, held turbulence) are global states, so every drone sees the same
field at the same point and time, exactly as a single-drone run with that seed.

Each drone is a DroneSlot: the DroneEnv interface (observation, gates, battery,
collisions, termination, the attributes controllers and metrics use) bound to its
own body, joint and actuators in the shared model. When a drone finishes or
crashes it is frozen in place (pose held, collision geom switched off) and the
others fly on until all are done.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .battery import make_battery
from .env import DroneEnv
from .model_builder import build_mjcf
from .wind import make_wind


class DroneSlot(DroneEnv):
    """One drone of a MultiDroneEnv. Reset and step go through the MultiDroneEnv."""

    def __init__(self, multi: "MultiDroneEnv", cfg, index: int, label: str, rgba):
        self.cfg, self.P, self.xml = cfg, multi.P, multi.xml
        self.model, self.data = multi.model, multi.data
        self.index, self.label, self.rgba = index, label, np.asarray(rgba, float)
        self._bind(f"d{index}_")
        self.wind = multi.wind                       # shared
        self.battery = make_battery(cfg.battery, self.P)
        self.frozen = None
        self.t_end = None

    @property
    def time(self) -> float:
        """The shared clock while flying; the finish / crash time once done."""
        return self.t_end if self.t_end is not None else float(self.data.time)

    def reset(self, *a, **kw):
        raise RuntimeError("reset the MultiDroneEnv")

    def step(self, *a, **kw):
        raise RuntimeError("step the MultiDroneEnv")


_SAME = ("world", "drone")
_SAME_SIM = ("physics_dt", "control_dt", "use_drag", "integrator", "terminate_on_collision")


class MultiDroneEnv:
    def __init__(self, base_cfg, drone_cfgs, labels, colors):
        for c, lab in zip(drone_cfgs, labels):          # one course, one airframe, one physics
            for sec in _SAME:
                if getattr(c, sec) != getattr(base_cfg, sec):
                    raise ValueError(f"{lab}: {sec} section differs from the first drone's")
            for k in _SAME_SIM:
                if getattr(c.sim, k) != getattr(base_cfg.sim, k):
                    raise ValueError(f"{lab}: sim.{k} differs from the first drone's")
        self.cfg = base_cfg
        self.P = base_cfg.drone.build_params()
        self.xml = build_mjcf(base_cfg, self.P, drones=[{"prefix": f"d{i}_", "rgba": c}
                                                       for i, c in enumerate(colors)])
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.physics_dt = base_cfg.sim.physics_dt
        self.control_dt = base_cfg.sim.control_dt
        self.n_substeps = int(round(self.control_dt / self.physics_dt))
        self.wind = make_wind(base_cfg.wind)
        self.drones = [DroneSlot(self, c, i, lab, col)
                       for i, (c, lab, col) in enumerate(zip(drone_cfgs, labels, colors))]
        self._contype = {d.index: (int(self.model.geom_contype[d.drone_geom]),
                                   int(self.model.geom_conaffinity[d.drone_geom])) for d in self.drones}

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def active(self) -> list[int]:
        return [d.index for d in self.drones if not d.done]

    @property
    def all_done(self) -> bool:
        return all(d.done for d in self.drones)

    def reset(self, seed: int | None = None) -> list[dict]:
        mujoco.mj_resetData(self.model, self.data)
        self.wind.reset(np.random.default_rng(self.cfg.sim.seed if seed is None else seed))
        for d in self.drones:
            d._reset_drone()
            d.frozen, d.t_end = None, None
            ct, ca = self._contype[d.index]
            self.model.geom_contype[d.drone_geom], self.model.geom_conaffinity[d.drone_geom] = ct, ca
        mujoco.mj_forward(self.model, self.data)
        return [d.observation() for d in self.drones]

    def step(self, us: dict) -> tuple[list[dict], dict]:
        """us: {drone index: 4 motor thrusts} for the active drones. Returns every drone's
        observation and {index: info} for the drones that were active."""
        act = [self.drones[i] for i in self.active]
        for d in act:
            u = np.asarray(us[d.index], dtype=float).reshape(4)
            if not np.all(np.isfinite(u)):
                raise ValueError(f"{d.label}: non-finite motor command {u}")
            d.u = np.clip(u, self.P.f_min, self.P.f_max)
            self.data.ctrl[d._ca:d._ca + 4] = d.u
        for _ in range(self.n_substeps):
            for d in act:                              # same order of operations as DroneEnv.step
                d.wind_now = self.wind.velocity(d.position, self.time)
                d._apply_aero_forces()
            mujoco.mj_step(self.model, self.data)
            self.wind.step(self.physics_dt)
            for d in act:
                if d.cfg.battery.enabled:
                    d.battery.step(d.u, self.physics_dt)
            self._hold_frozen()
        infos, obs = {}, {}
        for d in act:                                  # observe before freezing, which zeroes the velocity
            obs[d.index], infos[d.index] = d._after_step()
            if d.done:
                d.t_end = float(self.data.time)
                self._freeze(d)
        return [obs[d.index] if d.index in obs else d.observation() for d in self.drones], infos

    # ------------------------------------------------------------- freezing
    def _freeze(self, d: DroneSlot) -> None:
        d.frozen = (self.data.qpos[d._qa:d._qa + 7].copy())
        self.model.geom_contype[d.drone_geom] = 0
        self.model.geom_conaffinity[d.drone_geom] = 0
        self.data.ctrl[d._ca:d._ca + 4] = 0.0
        self.data.xfrc_applied[d.body_id] = 0.0
        self._hold_frozen()

    def _hold_frozen(self) -> None:
        for d in self.drones:
            if d.frozen is not None:
                self.data.qpos[d._qa:d._qa + 7] = d.frozen
                self.data.qvel[d._va:d._va + 6] = 0.0
