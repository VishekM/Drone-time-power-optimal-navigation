from .base import CONTROLLERS, Controller, register
from . import cem, dwa, geometric, icem, minsnap, mppi, template, tube_mppi  # noqa: F401  (registers the built-in controllers)


def make_controller(name: str, P, world, params=None, env=None) -> Controller:
    if name not in CONTROLLERS:
        raise ValueError(f"controller '{name}' unknown; available: {sorted(CONTROLLERS)}")
    return CONTROLLERS[name](P, world, params, env)


__all__ = ["CONTROLLERS", "Controller", "register", "make_controller"]
