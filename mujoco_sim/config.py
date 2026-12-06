"""Configuration schema.

Every section of the YAML file maps to one dataclass below. Unknown keys raise
an error so typos are caught instead of silently ignored. Anything you leave
out falls back to the defaults here (and, for the drone, to CrazyflieParams).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from drone_spec import CrazyflieParams


# ---------------------------------------------------------------------------
# Drone
# ---------------------------------------------------------------------------
@dataclass
class DroneConfig:
    # Overrides for any CrazyflieParams field (m, J, thrust_a2, c_yaw, arm,
    # K_aero, spin, ...). Empty -> Crazyflie 2.0 values from drone_spec.py.
    params: dict = field(default_factory=dict)
    # Radius of the sphere used for collision checking [m].
    collision_radius: float = 0.06

    def build_params(self) -> CrazyflieParams:
        valid = {f.name for f in dataclasses.fields(CrazyflieParams)}
        unknown = set(self.params) - valid
        if unknown:
            raise ValueError(
                f"drone.params: unknown keys {sorted(unknown)}; valid keys are {sorted(valid)}")
        kw = {}
        for key, val in self.params.items():
            if key in ("J", "K_aero"):
                arr = np.asarray(val, dtype=float)
                if arr.shape == (3,):
                    arr = np.diag(arr)          # allow a diagonal given as 3 numbers
                if arr.shape != (3, 3):
                    raise ValueError(f"drone.params.{key} must be 3 numbers or a 3x3 matrix")
                kw[key] = arr
            elif key == "spin":
                kw[key] = np.asarray(val, dtype=float).reshape(4)
            else:
                kw[key] = float(val)
        return CrazyflieParams(**kw)


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
@dataclass
class GateConfig:
    pos: list                      # centre of the opening [x, y, z] (m)
    yaw_deg: float = 0.0           # gate normal = (cos yaw, sin yaw, 0): fly through along +normal
    width: float = 0.5             # opening width (m)
    height: float = 0.5            # opening height (m)
    frame: float = 0.04            # frame bar thickness (m)
    name: str | None = None


@dataclass
class ObstacleConfig:
    type: str                      # box | cylinder | sphere | capsule | ellipsoid | prism
    pos: list                      # centre [x, y, z] (m)
    size: list                     # MuJoCo convention: box = half-sizes [hx, hy, hz],
                                   # cylinder/capsule = [radius, half_height], sphere = [radius],
                                   # prism = [half_height]
    euler_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    name: str | None = None
    # prism only: convex polygon [[x, y], ...] extruded along z by +-half_height.
    # Vertices are relative to pos, so with pos = [0, 0, z] they are world x, y.
    vertices: list | None = None


@dataclass
class WorldConfig:
    bounds_min: list = field(default_factory=lambda: [-1.0, -1.0, 0.0])
    bounds_max: list = field(default_factory=lambda: [5.0, 5.0, 3.0])
    start_pos: list = field(default_factory=lambda: [0.0, 0.0, 0.5])
    start_yaw_deg: float = 0.0
    goal_pos: list = field(default_factory=lambda: [4.0, 4.0, 1.0])
    goal_radius: float = 0.15
    floor: bool = True
    gates: list = field(default_factory=list)       # list[GateConfig]
    obstacles: list = field(default_factory=list)   # list[ObstacleConfig]


# ---------------------------------------------------------------------------
# Wind, battery, simulation, controller
# ---------------------------------------------------------------------------
@dataclass
class WindConfig:
    """Wind. `preset` picks a named wind from mujoco_sim/wind.py:WIND_PRESETS
    (none | nominal | strong). Any other field that is set overrides the preset;
    fields left as None come from the preset. See wind.resolve_wind."""
    preset: str | None = "strong"  # none | nominal | strong | None (no preset)
    model: str | None = None       # none | constant | ou_gust | shear_field; None -> preset's
    mean: list | None = None       # m/s, world frame, added on top; None -> preset's (0)
    sigma: float | None = None     # OU gust intensity (m/s per sqrt(s)); None -> preset's
    theta: float | None = None     # OU mean-reversion rate (1/s); None -> preset's
    params: dict = field(default_factory=dict)       # per-key overrides of the preset's params


@dataclass
class BatteryConfig:
    enabled: bool = True
    model: str = "momentum_theory"
    capacity_mah: float = 250.0
    num_cells: int = 1
    # Open-circuit voltage per cell vs state of charge: [[soc, volts], ...]
    ocv_curve: list = field(default_factory=lambda: [[0.0, 3.3], [1.0, 4.2]])
    r_internal_ohm: float = 0.1
    avionics_power_w: float = 0.3
    rotor_radius_m: float = 0.023
    air_density: float = 1.225
    figure_of_merit: float = 0.5   # rotor aerodynamic efficiency (ideal / actual power)
    motor_efficiency: float = 0.6  # motor + ESC electrical -> shaft efficiency
    initial_soc: float = 1.0
    cutoff_soc: float = 0.05       # episode ends below this
    params: dict = field(default_factory=dict)


@dataclass
class SimConfig:
    physics_dt: float = 0.002      # MuJoCo timestep (s)
    control_dt: float = 0.002      # controller period (s); must be a multiple of physics_dt
    duration: float = 20.0         # max episode length (s)
    use_drag: bool = True          # Förster rotor drag from drone_spec.py (also how wind acts)
    terminate_on_collision: bool = True
    integrator: str = "RK4"        # RK4 | Euler | implicit | implicitfast
    seed: int = 0
    viewer: bool = True
    realtime: bool = True
    output_dir: str = "runs"


@dataclass
class ControllerConfig:
    name: str = "geometric"
    params: dict = field(default_factory=dict)


@dataclass
class ManualConfig:
    """Keyboard flight (python -m mujoco_sim.manual)."""
    max_speed_xy: float = 1.0      # m/s with a movement key held
    max_speed_z: float = 0.6       # m/s climb / descend
    max_yaw_rate_deg: float = 90.0
    boost: float = 2.0             # speed multiplier while Shift is held
    vel_gain: float = 4.0          # velocity-tracking gain (1/s)
    hold_gain: float = 2.0         # position-hold gain when no key is held (1/s)
    max_tilt_deg: float = 35.0
    duration: float = 600.0        # replaces sim.duration in manual mode (s)
    camera_distance: float = 1.2   # chase camera distance (m)


@dataclass
class VisualConfig:
    """Viewer-only aids (python -m mujoco_sim.run and mujoco_sim.manual). Nothing here
    changes the physics: collision shapes, mass and inertia stay the real Crazyflie."""
    drone_scale: float = 6.0       # draw the drone this many times its real size
    beacon_radius: float = 0.3     # glowing sphere around the drone (m); 0 = off
    drone_rgba: list = field(default_factory=lambda: [1.0, 0.15, 0.6, 1.0])
    obstacle_alpha: float = 0.35   # obstacle transparency (1 = opaque)
    gate_colors: bool = True       # next gate green, later gates orange, passed gates grey
    drop_line: bool = True         # vertical line + floor shadow under the drone (shows height)
    trail_seconds: float = 30.0    # length of the flown-path trail (s); 0 = off
    show_target: bool = True       # marker on the current target (gate centre / goal)
    show_plan: bool = True         # controller's planned path, if it has one (MPPI)
    camera: str = "overview"       # starting view in mujoco_sim.run: overview | follow
    follow_distance: float = 2.5   # follow-camera distance (m)
    dashboard: bool = True         # live telemetry plots next to the viewer (and dashboard.png)
    dashboard_hz: float = 4.0      # live redraws per simulated second


@dataclass
class SweepConfig:
    """Parameter sweep (python -m mujoco_sim.sweep). Every value is run with every seed."""
    param: str = "w_energy"        # controller param name, or a dotted path like "wind.sigma"
    values: list = field(default_factory=lambda: [0.0, 10.0, 30.0, 100.0, 300.0, 1000.0])
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])   # wind + rollout seeds
    jobs: int = 0                  # parallel processes; 0 = all CPU cores


@dataclass
class Config:
    drone: DroneConfig = field(default_factory=DroneConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    manual: ManualConfig = field(default_factory=ManualConfig)
    visual: VisualConfig = field(default_factory=VisualConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _build(cls, data, where):
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(data).__name__}")
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}; valid keys are {sorted(valid)}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"{where}: {exc}") from None


def config_from_dict(raw: dict) -> Config:
    raw = dict(raw or {})
    sections = {f.name for f in dataclasses.fields(Config)}
    unknown = set(raw) - sections
    if unknown:
        raise ValueError(f"unknown top-level sections {sorted(unknown)}; valid are {sorted(sections)}")

    world_raw = dict(raw.get("world") or {})
    gates = [_build(GateConfig, g, f"world.gates[{i}]")
             for i, g in enumerate(world_raw.pop("gates", None) or [])]
    obstacles = [_build(ObstacleConfig, o, f"world.obstacles[{i}]")
                 for i, o in enumerate(world_raw.pop("obstacles", None) or [])]
    world = _build(WorldConfig, world_raw, "world")
    world.gates, world.obstacles = gates, obstacles

    cfg = Config(
        drone=_build(DroneConfig, raw.get("drone"), "drone"),
        world=world,
        wind=_build(WindConfig, raw.get("wind"), "wind"),
        battery=_build(BatteryConfig, raw.get("battery"), "battery"),
        sim=_build(SimConfig, raw.get("sim"), "sim"),
        controller=_build(ControllerConfig, raw.get("controller"), "controller"),
        manual=_build(ManualConfig, raw.get("manual"), "manual"),
        visual=_build(VisualConfig, raw.get("visual"), "visual"),
        sweep=_build(SweepConfig, raw.get("sweep"), "sweep"),
    )
    _validate(cfg)
    return cfg


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load_raw(path: Path, seen=()) -> dict:
    """YAML as a dict. "extends: other.yaml" (relative to this file) loads that file
    first; keys given here override it, nested sections key by key."""
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"config extends loop: {path}")
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    base = raw.pop("extends", None)
    if base:
        raw = _merge(_load_raw(path.parent / base, (*seen, path)), raw)
    return raw


def load_config(path: str | Path) -> Config:
    return config_from_dict(_load_raw(Path(path)))


def _validate(cfg: Config) -> None:
    s = cfg.sim
    ratio = s.control_dt / s.physics_dt
    if s.physics_dt <= 0 or abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
        raise ValueError("sim.control_dt must be a positive integer multiple of sim.physics_dt")
    for name in ("bounds_min", "bounds_max", "start_pos", "goal_pos"):
        if len(getattr(cfg.world, name)) != 3:
            raise ValueError(f"world.{name} must have 3 numbers")
    for i, g in enumerate(cfg.world.gates):
        if len(g.pos) != 3:
            raise ValueError(f"world.gates[{i}].pos must have 3 numbers")
    for i, o in enumerate(cfg.world.obstacles):
        if o.type not in ("box", "cylinder", "sphere", "capsule", "ellipsoid", "prism"):
            raise ValueError(f"world.obstacles[{i}].type '{o.type}' is not supported")
        if len(o.pos) != 3:
            raise ValueError(f"world.obstacles[{i}].pos must have 3 numbers")
        if o.type == "prism":
            v = np.asarray(o.vertices if o.vertices is not None else [], dtype=float)
            if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
                raise ValueError(f"world.obstacles[{i}]: prism needs vertices [[x, y], ...] (3 or more)")
            if len(o.size) != 1 or o.size[0] <= 0:
                raise ValueError(f"world.obstacles[{i}]: prism size must be [half_height]")
        elif o.vertices is not None:
            raise ValueError(f"world.obstacles[{i}]: vertices is only used by type prism")
