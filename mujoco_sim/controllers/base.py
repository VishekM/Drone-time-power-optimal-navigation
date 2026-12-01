"""Controller interface.

Every controller gets:
  P      - CrazyflieParams (mass, inertia, mixer, motor limits, ...)
  world  - WorldConfig (start, goal, gates, obstacles) for planning
  params - the controller.params mapping from the YAML file
  env    - the DroneEnv, if the controller needs the MuJoCo model for rollouts

and must return 4 motor thrusts [N] from compute(obs). See env.observation()
for the obs keys: t, state, pos, vel, quat, omega, R, target, target_normal,
gate_index, goal, wind, battery, u_prev.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from drone_spec import CrazyflieParams, wrench_to_motor_forces

CONTROLLERS: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        CONTROLLERS[name] = cls
        return cls
    return deco


class Controller(ABC):
    # Default values for params; YAML entries override them.
    defaults: dict = {}

    def __init__(self, P: CrazyflieParams, world, params: dict | None = None, env=None):
        self.P, self.world, self.env = P, world, env
        unknown = set(params or {}) - set(self.defaults)
        if unknown:
            raise ValueError(f"{type(self).__name__}: unknown params {sorted(unknown)}; "
                             f"valid are {sorted(self.defaults)}")
        self.params = {**self.defaults, **(params or {})}

    def reset(self, obs: dict) -> None:
        """Called once after env.reset()."""

    @abstractmethod
    def compute(self, obs: dict) -> np.ndarray:
        """Return motor thrusts [f1, f2, f3, f4] in Newtons."""

    # helper
    def wrench_to_motors(self, thrust: float, torque) -> np.ndarray:
        return wrench_to_motor_forces(np.concatenate([[thrust], torque]), self.P)
