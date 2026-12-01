"""Battery / power-consumption models.

The default model:
  1. Ideal induced power per rotor from momentum theory: f^1.5 / sqrt(2 rho A).
  2. Divided by figure_of_merit (rotor losses) and motor_efficiency (motor + ESC).
  3. Plus a constant avionics load.
  4. The battery is an open-circuit voltage curve (interpolated from ocv_curve)
     in series with r_internal_ohm. The load current I solves
     P_load = (V_oc - I R) I, and the energy drawn is V_oc * I * dt.

The default numbers in config.py are placeholders. Calibrate figure_of_merit
and motor_efficiency so that hover power matches what you measure on the drone.

To add a model: subclass BatteryModel, decorate it with @register("name"), and
set battery.model: name in the YAML.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from drone_spec import CrazyflieParams

from .config import BatteryConfig

BATTERY_MODELS: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        BATTERY_MODELS[name] = cls
        return cls
    return deco


class BatteryModel(ABC):
    def __init__(self, cfg: BatteryConfig, P: CrazyflieParams):
        self.cfg, self.P = cfg, P
        self.reset()

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def step(self, motor_forces: np.ndarray, dt: float) -> None: ...

    @abstractmethod
    def state(self) -> dict:
        """Must include at least soc, power_w and energy_j."""

    @property
    def empty(self) -> bool:
        return self.cfg.enabled and self.state()["soc"] <= self.cfg.cutoff_soc


@register("momentum_theory")
class MomentumTheoryBattery(BatteryModel):
    def reset(self):
        c = self.cfg
        curve = np.asarray(c.ocv_curve, dtype=float)
        order = np.argsort(curve[:, 0])
        self._soc_pts, self._v_pts = curve[order, 0], curve[order, 1]
        v_nom = c.num_cells * float(np.mean(self._v_pts))
        self.capacity_j = c.capacity_mah / 1000.0 * 3600.0 * v_nom
        self.soc = float(c.initial_soc)
        self.energy_j = 0.0
        self.power_w = self.current_a = 0.0
        self.voltage = self.ocv(self.soc)

    def ocv(self, soc: float) -> float:
        return self.cfg.num_cells * float(np.interp(soc, self._soc_pts, self._v_pts))

    def load_power(self, motor_forces: np.ndarray) -> float:
        c = self.cfg
        area = np.pi * c.rotor_radius_m ** 2
        f = np.clip(np.asarray(motor_forces, float), 0.0, None)
        p_ideal = np.sum(f ** 1.5) / np.sqrt(2.0 * c.air_density * area)
        return p_ideal / (c.figure_of_merit * c.motor_efficiency) + c.avionics_power_w

    def step(self, motor_forces, dt):
        c = self.cfg
        p_load = self.load_power(motor_forces)
        v_oc = self.ocv(self.soc)
        R = c.r_internal_ohm
        if R > 0:
            disc = max(v_oc ** 2 - 4.0 * R * p_load, 0.0)   # 0 -> battery can't supply the load
            current = (v_oc - np.sqrt(disc)) / (2.0 * R)
        else:
            current = p_load / v_oc
        self.current_a = current
        self.voltage = v_oc - current * R
        self.power_w = v_oc * current                        # load + I^2 R heating
        self.energy_j += self.power_w * dt
        self.soc = max(0.0, c.initial_soc - self.energy_j / self.capacity_j)

    def state(self):
        return {"soc": self.soc, "voltage": self.voltage, "current_a": self.current_a,
                "power_w": self.power_w, "energy_j": self.energy_j}


def make_battery(cfg: BatteryConfig, P: CrazyflieParams) -> BatteryModel:
    if cfg.model not in BATTERY_MODELS:
        raise ValueError(f"battery.model '{cfg.model}' unknown; available: {sorted(BATTERY_MODELS)}")
    return BATTERY_MODELS[cfg.model](cfg, P)
