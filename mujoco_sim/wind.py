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


@register("shear_field")
class ShearFieldWind(WindModel):
    """Spatially varying horizontal wind shear, ported from the 2D MPPI simulation
    (StochasticWindShearField in 2d_drone_racing_mppi_simulation.py).

    Horizontal wind (z wind is always 0) built from three parts:
      1. Shear layers: wx reverses sign across y = shear_y0, and a cross-draft
         band in wy, both scaled by shear_amp = base * (1 + 0.35 tanh(s)).
      2. A 3-state OU process [gx, gy, s] (sigma = wind.sigma, theta = wind.theta)
         that adds gusts to wx, wy and modulates the shear strength via s.
      3. Turbulence: N(0, turbulence_sigma) per axis, resampled every
         turbulence_dt seconds and held in between (the 2D sim drew it once per
         0.05 s step, so resampling at 500 Hz would average it away).
    wind.mean is added on top.
    """

    defaults = {
        "base_shear_strength": 3.6,      # m/s
        "shear_y0": 6.0,                 # y where wx changes sign (m)
        "shear_width": 2.6,              # tanh width of that layer (m)
        "eddy_amp": 0.85,                # wx eddy: eddy_amp * sin(0.55 y + 0.7 t)
        "crossdraft_ratio": 0.75,        # wy band amplitude as a fraction of shear_amp
        "crossdraft_x0": 5.5,            # centre of the wy band (m)
        "crossdraft_ripple": 0.65,       # wy ripple: -ripple * cos(0.5 x - 0.6 t)
        "turbulence_sigma": 0.35,        # m/s
        "turbulence_dt": 0.05,           # s
        "initial_gust": [0.4, -0.3, 0.0],
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        unknown = set(cfg.params) - set(self.defaults)
        if unknown:
            raise ValueError(f"wind.params: unknown keys {sorted(unknown)}; "
                             f"valid are {sorted(self.defaults)}")
        self.p = {**self.defaults, **cfg.params}

    def reset(self, rng):
        super().reset(rng)
        self.gust = np.asarray(self.p["initial_gust"], dtype=float).copy()
        self.turb = np.zeros(2)
        self._turb_timer = 0.0

    def step(self, dt):
        dW = self.rng.normal(0.0, np.sqrt(dt), size=3)
        self.gust += -self.cfg.theta * self.gust * dt + self.cfg.sigma * dW
        self._turb_timer -= dt
        if self._turb_timer <= 0.0:
            self.turb = self.rng.normal(0.0, self.p["turbulence_sigma"], size=2)
            self._turb_timer += self.p["turbulence_dt"]

    def velocity(self, pos, t):
        p = self.p
        x, y = float(pos[0]), float(pos[1])
        gx, gy, s = self.gust
        amp = p["base_shear_strength"] * (1.0 + 0.35 * np.tanh(s))
        wx = (amp * np.tanh((y - p["shear_y0"]) / p["shear_width"])
              + p["eddy_amp"] * np.sin(0.55 * y + 0.7 * t) + gx)
        wy = (p["crossdraft_ratio"] * amp * np.sin((x - p["crossdraft_x0"]) / 2.4) * np.cos(0.35 * y)
              - p["crossdraft_ripple"] * np.cos(0.5 * x - 0.6 * t) + gy)
        w = np.array([wx + self.turb[0], wy + self.turb[1], 0.0])
        return w + np.asarray(self.cfg.mean, dtype=float)


def make_wind(cfg: WindConfig) -> WindModel:
    if cfg.model not in WIND_MODELS:
        raise ValueError(f"wind.model '{cfg.model}' unknown; available: {sorted(WIND_MODELS)}")
    return WIND_MODELS[cfg.model](cfg)
