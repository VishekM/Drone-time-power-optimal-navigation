"""Wind models.

A wind model returns the air velocity [m/s, world frame] at a point. The env
feeds (drone velocity - wind velocity) into the drag model, so wind pushes the
drone through aerodynamic drag. Turning off sim.use_drag also turns off wind.

Configs pick a named preset (WIND_PRESETS: none | nominal | strong) with
wind.preset, and may override single fields or params on top. resolve_wind()
turns a WindConfig into the exact values used; run.py prints them and saves
them as wind.json, and the sweep records them per run.

To add a model: subclass WindModel, decorate it with @register("my_name"), and
set wind.model: my_name in the YAML. Extra values come in through wind.params.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import copy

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

    # Defaults = the "strong" preset. The "nominal" preset (WIND_PRESETS) holds the
    # original 2D values; the comment after each key gives that value.
    defaults = {
        "base_shear_strength": 6.0,      # m/s                            (nominal 3.6)
        "shear_y0": 6.0,                 # y where wx changes sign (m)    (nominal 6.0)
        "shear_width": 0.8,              # tanh width of that layer (m)   (nominal 2.6)
        "eddy_amp": 2.2,                 # wx eddy: eddy_amp * sin(0.55 y + 0.7 t)  (nominal 0.85)
        "crossdraft_ratio": 1.1,         # wy band amplitude / shear_amp  (nominal 0.75)
        "crossdraft_x0": 5.5,            # centre of the wy band (m)      (nominal 5.5)
        "crossdraft_ripple": 1.6,        # wy ripple: -ripple * cos(0.5 x - 0.6 t)  (nominal 0.65)
        "turbulence_sigma": 1.1,         # m/s                            (nominal 0.35)
        "turbulence_dt": 0.05,           # s                              (nominal 0.05)
        "initial_gust": [2.0, -1.5, 0.0],   # OU state [gx, gy, s] at t=0 (nominal [0.4, -0.3, 0.0])
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        unknown = set(cfg.params) - set(self.defaults)
        if unknown:
            raise ValueError(f"wind.params: unknown keys {sorted(unknown)}; "
                             f"valid are {sorted(self.defaults)}")
        self.p = {**self.defaults, **cfg.params}   # make_wind passes the resolved params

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


# ---------------------------------------------------------------- presets
# Each preset is a full wind description: model, mean, OU gust sigma/theta, and
# the model params. "nominal" is the original wind ported from the 2D sim
# (wind.py and configs as of commit 7dc97e7); "strong" is the stronger wind
# (narrower shear layer, bigger eddies/cross-draft, 3x turbulence).
WIND_PRESETS: dict[str, dict] = {
    "none": {"model": "none", "mean": [0.0, 0.0, 0.0], "sigma": 0.0, "theta": 1.0, "params": {}},
    "nominal": {
        "model": "shear_field", "mean": [0.0, 0.0, 0.0], "sigma": 1.15, "theta": 0.85,
        "params": {
            "base_shear_strength": 3.6, "shear_y0": 6.0, "shear_width": 2.6, "eddy_amp": 0.85,
            "crossdraft_ratio": 0.75, "crossdraft_x0": 5.5, "crossdraft_ripple": 0.65,
            "turbulence_sigma": 0.35, "turbulence_dt": 0.05, "initial_gust": [0.4, -0.3, 0.0],
        },
    },
    "strong": {
        "model": "shear_field", "mean": [0.0, 0.0, 0.0], "sigma": 1.15, "theta": 0.85,
        "params": copy.deepcopy(ShearFieldWind.defaults),
    },
}


def resolve_wind(cfg: WindConfig) -> dict:
    """The exact wind a WindConfig gives: preset values, overridden by any field set
    in the config. Returns a plain dict (JSON-serialisable) with preset, model,
    mean, sigma, theta and params (the model's full params, defaults filled in)."""
    if cfg.preset is not None and cfg.preset not in WIND_PRESETS:
        raise ValueError(f"wind.preset '{cfg.preset}' unknown; available: {sorted(WIND_PRESETS)}")
    pre = copy.deepcopy(WIND_PRESETS[cfg.preset]) if cfg.preset is not None else \
        {"model": "none", "mean": [0.0, 0.0, 0.0], "sigma": 0.0, "theta": 1.0, "params": {}}
    model = cfg.model if cfg.model is not None else pre["model"]
    if model not in WIND_MODELS:
        raise ValueError(f"wind.model '{model}' unknown; available: {sorted(WIND_MODELS)}")
    # The preset's params only describe the preset's own model.
    base = pre["params"] if model == pre["model"] else {}
    params = {**copy.deepcopy(getattr(WIND_MODELS[model], "defaults", {})), **base, **cfg.params}
    unknown = set(params) - set(getattr(WIND_MODELS[model], "defaults", params))
    if unknown:
        raise ValueError(f"wind.params: unknown keys {sorted(unknown)} for model {model}; "
                         f"valid are {sorted(getattr(WIND_MODELS[model], 'defaults', {}))}")
    return {
        "preset": cfg.preset,
        "model": model,
        "mean": [float(v) for v in (cfg.mean if cfg.mean is not None else pre["mean"])],
        "sigma": float(cfg.sigma if cfg.sigma is not None else pre["sigma"]),
        "theta": float(cfg.theta if cfg.theta is not None else pre["theta"]),
        "params": params,
    }


def format_wind(w: dict) -> str:
    """One-line description of a resolved wind, for run logs."""
    head = f"wind: preset={w['preset']} model={w['model']}"
    if w["model"] == "none":
        return head
    p = ", ".join(f"{k}={v}" for k, v in w["params"].items())
    return f"{head} mean={w['mean']} sigma={w['sigma']:g} theta={w['theta']:g}" + (f" | {p}" if p else "")


def make_wind(cfg: WindConfig) -> WindModel:
    w = resolve_wind(cfg)
    resolved = WindConfig(preset=w["preset"], model=w["model"], mean=w["mean"], sigma=w["sigma"],
                          theta=w["theta"], params=w["params"])
    model = WIND_MODELS[w["model"]](resolved)
    model.resolved = w
    return model
