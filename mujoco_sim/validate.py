"""Check that the MuJoCo model matches drone_spec.py.

Runs the same open-loop motor inputs through MuJoCo and drone_spec.rk4_step
in empty space (no wind, obstacles or floor) and compares the states.

    python -m mujoco_sim.validate [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse

import numpy as np

from drone_spec import hover_input, hover_state, motor_forces_to_wrench, rk4_step

from . import DroneEnv, load_config
from .config import Config


def compare(cfg: Config, inputs: np.ndarray, use_drag: bool) -> np.ndarray:
    cfg.sim.use_drag = use_drag
    cfg.sim.terminate_on_collision = False
    cfg.sim.duration = 1e9
    cfg.wind.model = "none"
    cfg.battery.enabled = False
    cfg.world.floor = False
    cfg.world.gates, cfg.world.obstacles = [], []
    cfg.world.bounds_min, cfg.world.bounds_max = [-1e3] * 3, [1e3] * 3
    cfg.world.start_pos, cfg.world.start_yaw_deg = [0.0, 0.0, 1.0], 0.0

    env = DroneEnv(cfg)
    env.reset()
    x_ref = hover_state((0.0, 0.0, 1.0))
    errs = []
    for u in inputs:
        env.step(u)
        for _ in range(env.n_substeps):
            x_ref = rk4_step(x_ref, u, env.physics_dt, env.P, use_drag=use_drag)
        x = env.get_state()
        errs.append([np.linalg.norm(x[0:3] - x_ref[0:3]),
                     np.linalg.norm(x[3:6] - x_ref[3:6]),
                     1.0 - abs(float(x[6:10] @ x_ref[6:10])),
                     np.linalg.norm(x[10:13] - x_ref[10:13])])
    return np.asarray(errs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=1.0)
    args = ap.parse_args(argv)

    base = load_config(args.config) if args.config else Config()
    P = base.drone.build_params()
    n = int(round(args.seconds / base.sim.control_dt))
    t = np.arange(n) * base.sim.control_dt
    rng = np.random.default_rng(0)

    # Hover + small smooth differential thrust so every axis gets excited
    u0 = hover_input(P)
    wiggle = 0.03 * P.f_hover * np.sin(2 * np.pi * np.outer(t, [1.0, 1.7, 2.3, 2.9]) + rng.uniform(0, 6, 4))
    inputs = np.clip(u0 + wiggle, 0, P.f_max)

    w = motor_forces_to_wrench(inputs[0], P)
    print(f"first input wrench [T, tx, ty, tz] = {np.array2string(w, precision=6)}")
    ok = True
    for drag in (False, True):
        cfg = load_config(args.config) if args.config else Config()
        e = compare(cfg, inputs, drag)
        print(f"drag={str(drag):5s} after {args.seconds:.1f}s: |dp|={e[-1, 0]:.2e} m  |dv|={e[-1, 1]:.2e} m/s  "
              f"quat err={e[-1, 2]:.2e}  |dw|={e[-1, 3]:.2e} rad/s")
        ok &= e[-1, 0] < 1e-3
    print("PASS: MuJoCo matches drone_spec.py" if ok else "FAIL: MuJoCo and drone_spec.py disagree")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
