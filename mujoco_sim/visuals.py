"""Viewer aids drawn on top of the MuJoCo scene (visual only, no physics).

Used by mujoco_sim.run (passive viewer, via viewer.user_scn) and mujoco_sim.manual
(its own scene). Settings come from the `visual:` section of the config:

  - beacon: translucent glowing sphere around the drone, so it shows from far away
  - drop line + floor shadow: shows the drone's height above the floor
  - trail: the path flown over the last trail_seconds, fading with age
  - target marker: the current gate centre or the goal
  - plan: the controller's planned path, if it exposes one (MPPI: plan_traj)
  - gate colours: next gate green, later gates orange, passed gates grey
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from .config import VisualConfig
from .model_builder import gate_geom_name

GATE_NEXT = np.array([0.1, 0.95, 0.3, 1.0], np.float32)
GATE_LATER = np.array([1.0, 0.55, 0.0, 1.0], np.float32)
GATE_DONE = np.array([0.5, 0.5, 0.5, 0.3], np.float32)

TRAIL_DT = 0.05          # s between trail points


class SceneDecorator:
    def __init__(self, env, vcfg: VisualConfig):
        self.env, self.v = env, vcfg
        m = env.model
        self.gate_geoms = [
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gate_geom_name(i, part))
             for part in ("top", "bottom", "left", "right")]
            for i in range(len(env.cfg.world.gates))]
        self.floor_z = float(env.cfg.world.bounds_min[2])
        n = max(1, int(vcfg.trail_seconds / TRAIL_DT))
        self.trail = deque(maxlen=n)
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        self.trail.clear()
        self._last_t = -np.inf
        self._gate_index = None
        self.plan = None
        self.pos = self.env.position
        self.target = None

    def update(self, obs: dict, controller=None) -> None:
        """Call once per control step with the latest observation."""
        self.pos = obs["pos"].copy()
        self.target = None if self.env.done else obs["target"].copy()
        if self.v.trail_seconds > 0 and obs["t"] - self._last_t >= TRAIL_DT:
            self.trail.append(self.pos)
            self._last_t = obs["t"]
        if self.v.show_plan and controller is not None:
            plan = getattr(controller, "plan_traj", None)
            self.plan = None if plan is None else np.asarray(plan)
        if self.v.gate_colors and obs["gate_index"] != self._gate_index:
            self._gate_index = obs["gate_index"]
            for i, geoms in enumerate(self.gate_geoms):
                rgba = GATE_DONE if i < self._gate_index else GATE_NEXT if i == self._gate_index else GATE_LATER
                for g in geoms:
                    self.env.model.geom_rgba[g] = rgba

    # ---------------------------------------------------------------- draw
    def draw(self, scn: mujoco.MjvScene, clear: bool = False) -> None:
        """Add the aids to scn. clear=True empties it first (for viewer.user_scn)."""
        if clear:
            scn.ngeom = 0
        v, p = self.v, self.pos

        # trail, fading from old (faint) to new (solid)
        pts = list(self.trail) + [p]
        n = len(pts) - 1
        for i in range(n):
            a = 0.15 + 0.75 * (i + 1) / n
            self._line(scn, pts[i], pts[i + 1], 0.025, [0.1, 0.5, 1.0, a])

        # planned path
        if self.plan is not None and len(self.plan) > 1:
            for a, b in zip(self.plan[:-1], self.plan[1:]):
                self._line(scn, a, b, 0.012, [1.0, 0.9, 0.1, 0.9])

        # height: drop line and floor shadow
        if v.drop_line:
            ground = np.array([p[0], p[1], self.floor_z + 0.002])
            self._line(scn, ground, p, 0.006, [1.0, 0.15, 0.6, 0.6])
            self._geom(scn, mujoco.mjtGeom.mjGEOM_ELLIPSOID, [0.2, 0.2, 0.002], ground, [0.1, 0.1, 0.1, 0.5])

        # target marker
        if v.show_target and self.target is not None:
            self._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.07] * 3, self.target, [0.1, 1.0, 0.3, 0.7])

        # beacon around the drone (drawn last so it sits on top of the trail)
        if v.beacon_radius > 0:
            g = self._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [v.beacon_radius] * 3, p, [1.0, 0.15, 0.6, 0.35])
            if g is not None:
                g.emission = 0.6                          # glows regardless of lighting

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _geom(scn, gtype, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                            np.eye(3).flatten(), np.asarray(rgba, np.float32))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1
        return g

    @classmethod
    def _line(cls, scn, a, b, width, rgba):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if np.linalg.norm(b - a) < 1e-6:
            return
        g = cls._geom(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [width, 0, 0], a, rgba)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)


def overview_camera(cam, cfg) -> None:
    """Point a free camera at the whole arena from a high corner."""
    lo, hi = np.asarray(cfg.world.bounds_min, float), np.asarray(cfg.world.bounds_max, float)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]]   # floor centre
    cam.distance = 0.95 * float(np.linalg.norm(hi - lo))
    cam.azimuth, cam.elevation = 90.0, -60.0       # square-on from the low-y side


def follow_camera(cam, env, distance: float = 2.5) -> None:
    """Chase the drone."""
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.body_id
    cam.distance, cam.elevation = distance, -25.0
