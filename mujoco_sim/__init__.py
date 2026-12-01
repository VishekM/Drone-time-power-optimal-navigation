"""MuJoCo simulation framework for time/energy-optimal quadrotor navigation.

Layout
------
config.py         YAML config schema (drone overrides, world, wind, battery, sim)
model_builder.py  Generates the MJCF model (drone + gates + obstacles) from a config
env.py            DroneEnv: reset/step loop, drag + wind forces, gates, collisions
wind.py           Pluggable wind models
battery.py        Pluggable battery / power-consumption models
controllers/      Controller interface, a baseline controller and a template
logger.py         Records a run, saves .npz + summary .json, plots
run.py            Command-line entry point
validate.py       Checks MuJoCo dynamics against drone_spec.py
"""

import sys
from pathlib import Path

# drone_spec.py lives at the repo root; make it importable from anywhere.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from .config import Config, load_config  # noqa: E402
from .env import DroneEnv  # noqa: E402

__all__ = ["Config", "load_config", "DroneEnv"]
