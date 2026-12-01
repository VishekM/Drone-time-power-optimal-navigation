"""Wind models.

A wind model returns the air velocity [m/s, world frame] at a point. The env
feeds (drone velocity - wind velocity) into the drag model, so wind pushes the
drone through aerodynamic drag. Turning off sim.use_drag also turns off wind.

To add a model: subclass WindModel, decorate it with @register("my_name"), and
set wind.model: my_name in the YAML. Extra values come in through wind.params.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import WindConfig

WIND_MODELS: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        WIND_MODELS[name] = cls
        return cls
    return deco


class WindModel(ABC):
    def __init__(self, cfg: WindConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(0)

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def step(self, dt: float) -> None:
        """Advance any internal random state by dt (called every physics step)."""

    @abstractmethod
    def velocity(self, pos: np.ndarray, t: float) -> np.ndarray:
        """Air velocity (3,) at world position pos and time t."""


@register("none")
class NoWind(WindModel):
    def velocity(self, pos, t):
        return np.zeros(3)


@register("constant")
class ConstantWind(WindModel):
    def velocity(self, pos, t):
        return np.asarray(self.cfg.mean, dtype=float)


@register("ou_gust")
class OUGustWind(WindModel):
    """Mean wind plus a 3D Ornstein-Uhlenbeck gust (time-correlated noise)."""

    def reset(self, rng):
        super().reset(rng)
        self.gust = np.zeros(3)

    def step(self, dt):
        dW = self.rng.normal(0.0, np.sqrt(dt), size=3)
        self.gust += -self.cfg.theta * self.gust * dt + self.cfg.sigma * dW

    def velocity(self, pos, t):
        return np.asarray(self.cfg.mean, dtype=float) + self.gust


def make_wind(cfg: WindConfig) -> WindModel:
    if cfg.model not in WIND_MODELS:
        raise ValueError(f"wind.model '{cfg.model}' unknown; available: {sorted(WIND_MODELS)}")
    return WIND_MODELS[cfg.model](cfg)
