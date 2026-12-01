"""Copy this file to add your own controller (MPPI, LQR, min-snap + LQR, CEM, ...).

1. Copy it to controllers/my_controller.py and rename the class.
2. Change the @register name and the defaults.
3. Import the module in controllers/__init__.py.
4. Set controller.name: my_controller in your YAML.

Useful things inside a controller:
  self.P                   CrazyflieParams (m, J, f_max, mixer, ...)
  self.world               gates, obstacles, goal for planning
  self.env.model           MuJoCo model, for sampling-based rollouts, e.g.
                           data = mujoco.MjData(self.env.model) then mj_step,
                           or mujoco.rollout for batched rollouts
  drone_spec.rk4_step      a fast analytical model for MPC predictions
  drone_spec.dynamics      x_dot = f(x, u) for linearising (LQR)
"""

from __future__ import annotations

import numpy as np

from drone_spec import hover_input

from .base import Controller, register


@register("template")
class TemplateController(Controller):
    defaults = {
        "horizon": 50,      # TODO: your parameters here
        "num_samples": 256,
    }

    def reset(self, obs):
        # TODO: precompute gains, a reference trajectory, warm starts, ...
        self.u_hover = hover_input(self.P)

    def compute(self, obs):
        # TODO: replace with your control law. Must return 4 motor thrusts [N].
        return self.u_hover
