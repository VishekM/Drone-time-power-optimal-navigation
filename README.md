# Drone-time-power-optimal-navigation
Time- and energy-optimal quadrotor navigation through obstacles. Compares MPPI and LQR-based control against sampling-based MPC, using realistic Crazyflie 2.0 dynamics and actuator limits. Built in Python, with MuJoCo simulation and hardware testing as later goals.

## MuJoCo simulation (`mujoco_sim/`)

A config-driven MuJoCo simulation of the Crazyflie 2.0 model in `drone_spec.py`.
The drone, course, wind, battery and controller are all set in one YAML file.

```bash
pip install -r requirements.txt
python -m mujoco_sim.validate                          # MuJoCo dynamics vs drone_spec.py
python -m mujoco_sim.run --config configs/default.yaml # opens the MuJoCo viewer
python -m mujoco_sim.run --no-viewer                   # headless; saves runs/<time>_<controller>/
python -m mujoco_sim.run --dump-xml model.xml          # inspect the generated MJCF
python -m mujoco_sim.manual                            # fly it yourself with the keyboard
```

**Entering your values:** copy `configs/default.yaml` and edit it. The `PLACEHOLDER` entries (course, battery
electrical values) are examples only. Under `drone.params` you can override any `CrazyflieParams` field; anything
you leave out keeps the `drone_spec.py` value. Unknown keys raise an error so typos are caught.

| File | What it does |
|---|---|
| `mujoco_sim/config.py` | Config schema and defaults |
| `mujoco_sim/model_builder.py` | Generates the MJCF: drone (4 thrust actuators that reproduce the `drone_spec` mixer), gates, obstacles |
| `mujoco_sim/env.py` | `DroneEnv`: `reset()` / `step(u)`, Förster drag + wind, gate passing, collisions, termination |
| `mujoco_sim/wind.py` | `none`, `constant`, `ou_gust`; add your own with `@register` |
| `mujoco_sim/battery.py` | Momentum-theory power + OCV/internal-resistance battery; add your own with `@register` |
| `mujoco_sim/controllers/` | `Controller` interface, `geometric` baseline, `template.py` to copy for MPPI / LQR / etc. |
| `mujoco_sim/manual.py` | Keyboard flight: W/S/A/D move, arrows climb + yaw, Shift boost, Space brake, R reset, C camera. Assisted velocity mode with position hold; speeds in the `manual:` config section |
| `mujoco_sim/logger.py` | Saves `run.npz`, `run_summary.json` (time, energy, gates, collisions) and `run.png` |

State and inputs use the same conventions as `drone_spec.py`: `x = [p, v, q(wxyz), omega_body]`,
`u = [f1, f2, f3, f4]` motor thrusts in N.
