"""Fly the drone yourself with the keyboard.

    python -m mujoco_sim.manual [--config configs/default.yaml]

Assisted ("velocity") mode: keys set a velocity relative to the drone's
heading, and the geometric attitude controller turns that into motor thrusts.
Release every key and the drone stops and holds its position, wind included.
All the physics (drag, wind, battery, collisions, gates) is the same as in
mujoco_sim.run. Speeds and gains come from the `manual:` section of the config.

    W / S            forward / back
    A / D            left / right
    Up / Down        climb / descend
    Left / Right     yaw left / right   (Q / E also work)
    Shift (hold)     boost
    Space (hold)     brake and hold position
    R  reset    C  change camera    P  pause    H  hide help    Esc  quit
    Mouse: scroll to zoom, drag to orbit the camera

Each finished flight (crash, goal, reset or quit) is saved to
runs/<time>_manual/ with the same log, summary and plot as mujoco_sim.run.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import glfw
import mujoco
import numpy as np

from . import DroneEnv, load_config
from .config import Config, ManualConfig
from .controllers.geometric import GeometricController
from .logger import EpisodeLogger

NO_INPUT = {"fwd": 0, "right": 0, "up": 0, "yaw": 0, "boost": False, "brake": False}


# ---------------------------------------------------------------------------
# Pilot: key state -> motor thrusts (no window needed, so it can be tested)
# ---------------------------------------------------------------------------
class ManualPilot:
    def __init__(self, env: DroneEnv, mcfg: ManualConfig):
        self.m = mcfg
        self.att = GeometricController(env.P, env.cfg.world, {"max_tilt_deg": mcfg.max_tilt_deg})
        self.start_yaw = np.deg2rad(env.cfg.world.start_yaw_deg)

    def reset(self, obs):
        self.att.reset(obs)
        self.yaw = self.start_yaw
        self.hold_xy = obs["pos"][:2].copy()
        self.hold_z = float(obs["pos"][2])

    def compute(self, obs, cmd: dict, dt: float) -> np.ndarray:
        m = self.m
        pos, vel = obs["pos"], obs["vel"]
        boost = m.boost if cmd["boost"] else 1.0
        self.yaw += cmd["yaw"] * np.deg2rad(m.max_yaw_rate_deg) * dt
        fwd = np.array([np.cos(self.yaw), np.sin(self.yaw)])
        left = np.array([-np.sin(self.yaw), np.cos(self.yaw)])

        if cmd["brake"]:
            self.hold_xy, self.hold_z = None, None   # stop, then latch wherever it settles

        # Horizontal: key -> velocity; no key -> stop, then hold the spot
        if (cmd["fwd"] or cmd["right"]) and not cmd["brake"]:
            v_xy = m.max_speed_xy * boost * (cmd["fwd"] * fwd - cmd["right"] * left)
            self.hold_xy = None
        else:
            if self.hold_xy is None and np.linalg.norm(vel[:2]) < 0.15:
                self.hold_xy = pos[:2].copy()
            v_xy = np.zeros(2) if self.hold_xy is None else m.hold_gain * (self.hold_xy - pos[:2])
            n = np.linalg.norm(v_xy)
            if n > m.max_speed_xy:
                v_xy *= m.max_speed_xy / n

        # Vertical
        if cmd["up"] and not cmd["brake"]:
            v_z = m.max_speed_z * boost * cmd["up"]
            self.hold_z = None
        else:
            if self.hold_z is None and abs(vel[2]) < 0.1:
                self.hold_z = float(pos[2])
            v_z = 0.0 if self.hold_z is None else float(np.clip(
                m.hold_gain * (self.hold_z - pos[2]), -m.max_speed_z, m.max_speed_z))

        v_cmd = np.array([v_xy[0], v_xy[1], v_z])
        return self.att.track_acceleration(m.vel_gain * (v_cmd - vel), self.yaw, obs)


# ---------------------------------------------------------------------------
# Window, camera, HUD
# ---------------------------------------------------------------------------
CAMERAS = ["chase", "orbit", "overview", "fpv"]
HELP = ("W/S  A/D\nUp/Down\nLeft/Right, Q/E\nShift\nSpace\nR  C  P  H  Esc",
        "forward/back  left/right\nclimb/descend\nyaw\nboost\nbrake + hold\nreset camera pause help quit")


class FlightApp:
    def __init__(self, cfg: Config, visible: bool = True, script=None, fixed_dt: float | None = None,
                 save: bool = True, out_root: str | None = None):
        cfg.sim.duration = cfg.manual.duration
        self.cfg = cfg
        self.env = DroneEnv(cfg)
        self.pilot = ManualPilot(self.env, cfg.manual)
        self.script, self.fixed_dt, self.save = script, fixed_dt, save
        self.out_root = Path(out_root or cfg.sim.output_dir)
        self.paused, self.show_help, self.cam_mode = False, True, 0
        self.flights = 0
        self._drag = None

        if not glfw.init():
            raise RuntimeError("could not initialise GLFW (is a display available?)")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
        self.window = glfw.create_window(1280, 720, "Drone manual flight", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not open a window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1 if visible else 0)

        m = self.env.model
        self.scn = mujoco.MjvScene(m, maxgeom=10000)
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self.ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.cam_ids = {name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
                        for name in ("overview", "fpv")}
        self.cam.distance, self.cam.elevation = cfg.manual.camera_distance, -20.0

        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_scroll_callback(self.window, self._on_scroll)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor)
        self.reset()

    # ---------------------------------------------------------------- flight
    def reset(self):
        self._finish_flight()
        self.obs = self.env.reset()
        self.pilot.reset(self.obs)
        self.logger = EpisodeLogger()
        self.trail = [self.obs["pos"].copy()]
        self.saved = False
        self.message = ""

    def _finish_flight(self):
        """Save the current flight once, if anything was flown."""
        if getattr(self, "saved", True) or len(self.logger.rows["t"]) < 50:
            return
        self.saved = True
        self.flights += 1
        summary = self.logger.summary(self.env)
        summary.pop("events")
        print(json.dumps(summary, indent=2))
        if self.save:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = self.out_root / f"{stamp}_manual"
            self.logger.save(out, self.env)
            self.logger.plot(self.env, out / "run.png")
            print(f"saved to {out}/")

    def keys(self) -> dict:
        if self.script is not None:
            return {**NO_INPUT, **self.script(self.env.time)}
        k = lambda *codes: any(glfw.get_key(self.window, c) == glfw.PRESS for c in codes)  # noqa: E731
        return {
            "fwd": int(k(glfw.KEY_W)) - int(k(glfw.KEY_S)),
            "right": int(k(glfw.KEY_D)) - int(k(glfw.KEY_A)),
            "up": int(k(glfw.KEY_UP)) - int(k(glfw.KEY_DOWN)),
            "yaw": int(k(glfw.KEY_LEFT, glfw.KEY_Q)) - int(k(glfw.KEY_RIGHT, glfw.KEY_E)),
            "boost": k(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT),
            "brake": k(glfw.KEY_SPACE),
        }

    def advance(self, wall_dt: float):
        """Step the sim to keep pace with wall-clock time."""
        if self.paused or self.env.done:
            return
        target = self.env.time + min(wall_dt, 0.05)
        while self.env.time < target - 1e-9 and not self.env.done:
            u = self.pilot.compute(self.obs, self.keys(), self.env.control_dt)
            self.obs, info = self.env.step(u)
            self.logger.record(self.obs, u, info)
            for e in info["events"]:
                print(f"  t={self.obs['t']:6.2f}s  {e}")
            if np.linalg.norm(self.obs["pos"] - self.trail[-1]) > 0.02:
                self.trail = (self.trail + [self.obs["pos"].copy()])[-800:]
        if self.env.done:
            reason = self.env.termination
            self.message = ("GOAL!" if reason == "goal" else f"CRASHED ({reason})") + "  -  press R"
            print(self.message)
            self._finish_flight()

    # ---------------------------------------------------------------- render
    def _update_camera(self):
        mode = CAMERAS[self.cam_mode]
        if mode in ("chase", "orbit"):
            self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self.cam.trackbodyid = self.env.body_id
            if mode == "chase":
                self.cam.azimuth = np.rad2deg(self.pilot.yaw)
        else:
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = self.cam_ids[mode]

    def _add_geom(self, gtype, size, pos, rgba, frm=None, to=None):
        if self.scn.ngeom >= self.scn.maxgeom:
            return
        g = self.scn.geoms[self.scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).flatten(), np.asarray(rgba, np.float32))
        if frm is not None:
            mujoco.mjv_connector(g, gtype, size[0], np.asarray(frm, float), np.asarray(to, float))
        self.scn.ngeom += 1

    def render(self):
        w, h = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, w, h)
        self._update_camera()
        mujoco.mjv_updateScene(self.env.model, self.env.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        for a, b in zip(self.trail[:-1], self.trail[1:]):
            self._add_geom(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.004, 0, 0], a, [0.1, 0.4, 1.0, 0.8], a, b)
        if not self.env.done:
            self._add_geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0.03, 0.03], self.obs["target"],
                           [0.1, 1.0, 0.3, 0.6])
        mujoco.mjr_render(viewport, self.scn, self.ctx)

        o, b = self.obs, self.obs["battery"]
        status = "PAUSED" if self.paused else ("done" if self.env.done else "flying")
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
            "Time\nSpeed\nAltitude\nGates\nBattery\nPower\nEnergy\nWind\nCamera\nStatus",
            f"{o['t']:.1f} s\n{np.linalg.norm(o['vel']):.2f} m/s\n{o['pos'][2]:.2f} m\n"
            f"{o['gate_index']}/{o['num_gates']}\n{100 * b['soc']:.1f} %\n{b['power_w']:.2f} W\n"
            f"{b['energy_j']:.1f} J\n{np.linalg.norm(o['wind']):.2f} m/s\n{CAMERAS[self.cam_mode]}\n{status}",
            self.ctx)
        if self.show_help:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, HELP[0], HELP[1], self.ctx)
        if self.message:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOP,
                               viewport, self.message, "", self.ctx)
        glfw.swap_buffers(self.window)

    # ---------------------------------------------------------------- input
    def _on_key(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_R:
            self.reset()
        elif key == glfw.KEY_C:
            self.cam_mode = (self.cam_mode + 1) % len(CAMERAS)
        elif key == glfw.KEY_P:
            self.paused = not self.paused
        elif key == glfw.KEY_H:
            self.show_help = not self.show_help

    def _on_scroll(self, window, dx, dy):
        self.cam.distance = float(np.clip(self.cam.distance * 0.9 ** dy, 0.2, 30.0))

    def _on_mouse_button(self, window, button, action, mods):
        self._drag = glfw.get_cursor_pos(window) if action == glfw.PRESS else None

    def _on_cursor(self, window, x, y):
        if self._drag is None:
            return
        dx, dy = x - self._drag[0], y - self._drag[1]
        self._drag = (x, y)
        if CAMERAS[self.cam_mode] == "orbit":
            self.cam.azimuth -= 0.3 * dx
        self.cam.elevation = float(np.clip(self.cam.elevation - 0.3 * dy, -89, 89))

    # ---------------------------------------------------------------- loop
    def run(self, max_frames: int | None = None):
        last, frames = time.perf_counter(), 0
        try:
            while not glfw.window_should_close(self.window):
                glfw.poll_events()
                now = time.perf_counter()
                self.advance(self.fixed_dt if self.fixed_dt else now - last)
                last = now
                self.render()
                frames += 1
                if max_frames and frames >= max_frames:
                    break
        finally:
            self._finish_flight()
            self.ctx.free()
            glfw.terminate()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--no-save", action="store_true", help="don't save flight logs")
    args = ap.parse_args(argv)
    print(__doc__.split("Each finished")[0])
    FlightApp(load_config(args.config), save=not args.no_save).run()


if __name__ == "__main__":
    main()
