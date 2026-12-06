"""Run one episode.

    python -m mujoco_sim.run --config configs/default.yaml
    python -m mujoco_sim.run --config configs/default.yaml --no-viewer --controller template
    python -m mujoco_sim.run --config configs/default.yaml --dump-xml model.xml
    python -m mujoco_sim.run --config configs/cem.yaml --wind none     # same run, no wind
    python -m mujoco_sim.run --config configs/cem.yaml --wind nominal  # the original 2D wind
    python -m mujoco_sim.run --config configs/cem.yaml --mcu-latency   # planner on an MCU (100 MFLOPS)

Writes runs/<timestamp>_<controller>/ with run.npz, run_summary.json, run.png,
dashboard.png (telemetry figure; shown live next to the viewer when visual.dashboard
is on), wind.json (the resolved wind actually used) and metrics.json (benchmark
metrics, see mujoco_sim/metrics.py).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from . import DroneEnv, load_config
from .metrics import MetricsRecorder
from .wind import WIND_MODELS, WIND_PRESETS, format_wind, resolve_wind
from .controllers import make_controller
from .logger import EpisodeLogger
from .visuals import SceneDecorator, follow_camera, overview_camera


def set_wind(cfg, name: str) -> None:
    """Apply a --wind value: a preset name (none | nominal | strong) selects that
    preset; a bare model name (constant | ou_gust | shear_field) overrides the model."""
    if name in WIND_PRESETS:
        cfg.wind.preset, cfg.wind.model = name, None
    elif name in WIND_MODELS:
        cfg.wind.model = name
    else:
        raise ValueError(f"--wind {name!r}: not a preset {sorted(WIND_PRESETS)} or model {sorted(WIND_MODELS)}")


def run_episode(env, controller, logger, viewer=None, realtime=False, decor=None, dash=None, metrics=None,
                verbose=True):
    obs = env.reset()
    tic = time.perf_counter()
    controller.reset(obs)
    if metrics is not None:
        metrics.on_reset(time.perf_counter() - tic)
    if decor is not None:
        decor.reset()
    while not env.done:
        tic = time.perf_counter()
        if metrics is not None:
            metrics.before_compute()
        u = controller.compute(obs)
        if metrics is not None:
            metrics.after_compute(obs)
        obs, info = env.step(u)
        if metrics is not None:
            metrics.after_step(obs)
        logger.record(obs, u, info)
        if dash is not None:
            dash.update(obs, info)
        if verbose:
            for e in info["events"]:
                print(f"  t={obs['t']:6.2f}s  {e}")
        if viewer is not None:
            if not viewer.is_running():
                break
            if decor is not None:
                decor.update(obs, controller)
                with viewer.lock():
                    decor.draw(viewer.user_scn, clear=True)
            viewer.sync()
            if realtime:
                time.sleep(max(0.0, env.control_dt - (time.perf_counter() - tic)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--controller", help="override controller.name")
    ap.add_argument("--duration", type=float, help="override sim.duration (s)")
    ap.add_argument("--seed", type=int, help="override sim.seed")
    ap.add_argument("--wind", choices=sorted(set(WIND_PRESETS) | set(WIND_MODELS)),
                    help="wind preset (none | nominal | strong), or a bare model name to "
                         "override wind.model (constant uses wind.mean)")
    ap.add_argument("--mcu-latency", nargs="?", const=-1.0, type=float, metavar="MFLOPS",
                    help="simulate compute latency: each replan becomes available after its estimated "
                         "STM32H743 solve time (mujoco_sim/mcu.py), at --mcu-mflops (or MFLOPS given here)")
    ap.add_argument("--mcu-mflops", type=float, default=100.0,
                    help="sustained MCU throughput for --mcu-latency (default 100, pessimistic)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--out", help="output directory (default: sim.output_dir/<timestamp>)")
    ap.add_argument("--dump-xml", help="write the generated MJCF here and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.controller:
        cfg.controller.name, cfg.controller.params = args.controller, {}
    if args.duration is not None:
        cfg.sim.duration = args.duration
    if args.seed is not None:
        cfg.sim.seed = args.seed
    if args.wind:
        set_wind(cfg, args.wind)
    if args.no_viewer:
        cfg.sim.viewer = False

    env = DroneEnv(cfg)
    if args.dump_xml:
        Path(args.dump_xml).write_text(env.xml)
        print(f"wrote {args.dump_xml}")
        return

    P = env.P
    print(f"drone: m={P.m * 1e3:.1f} g  f_max={P.f_max:.3f} N/motor  T/W={P.thrust_to_weight:.2f}")
    print(f"sim:   physics {1 / env.physics_dt:.0f} Hz, control {1 / env.control_dt:.0f} Hz, "
          f"{len(env.gate_centres)} gates, {len(cfg.world.obstacles)} obstacles")
    wind = resolve_wind(cfg.wind)
    print(format_wind(wind))

    controller = make_controller(cfg.controller.name, P, cfg.world, cfg.controller.params, env)
    if args.mcu_latency:
        from .mcu import LatencyModel
        if not hasattr(controller, "_compute_latency"):
            raise SystemExit(f"--mcu-latency: {cfg.controller.name} has no compute-latency support")
        controller.latency_model = LatencyModel(args.mcu_mflops if args.mcu_latency < 0 else args.mcu_latency)
        print(f"compute latency: {controller.latency_model} (replans wait for their estimated MCU solve time)")
    logger = EpisodeLogger()
    metrics = MetricsRecorder(env, controller)
    dash = None
    if cfg.visual.dashboard and not args.no_plot:
        from .dashboard import Dashboard
        dash = Dashboard(env, controller, live=cfg.sim.viewer, hz=cfg.visual.dashboard_hz)

    if cfg.sim.viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            decor = SceneDecorator(env, cfg.visual)
            with viewer.lock():
                if cfg.visual.camera == "follow":
                    follow_camera(viewer.cam, env, cfg.visual.follow_distance)
                else:
                    overview_camera(viewer.cam, cfg)
            run_episode(env, controller, logger, viewer, cfg.sim.realtime, decor, dash, metrics)
            if dash is not None:
                dash._redraw(final=True)
            print(f"episode ended: {env.termination}. Close the viewer window to finish.")
            while viewer.is_running():
                if dash is not None:
                    dash.pump()
                time.sleep(0.05)
    else:
        run_episode(env, controller, logger, dash=dash, metrics=metrics)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or Path(cfg.sim.output_dir) / f"{stamp}_{cfg.controller.name}")
    logger.save(out, env)
    with open(out / "wind.json", "w") as fh:
        json.dump(wind, fh, indent=2)
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics.summary(logger.summary(env)), fh, indent=2)
    if dash is not None:
        dash.save(out / "dashboard.png")      # before logger.plot, which switches matplotlib to Agg
        dash.close()
    if not args.no_plot:
        logger.plot(env, out / "run.png")
    summary = logger.summary(env)
    summary.pop("events")
    print(json.dumps(summary, indent=2))
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
