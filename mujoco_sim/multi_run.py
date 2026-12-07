"""Multi-drone "ghost race": several controllers fly the same course at once.

    python -m mujoco_sim.multi_run --config configs/multi_race.yaml
    python -m mujoco_sim.multi_run --config configs/multi_race.yaml --no-viewer --record race.mp4
    python -m mujoco_sim.multi_run --config configs/multi_race_free.yaml --seed 3 --out runs/race3

The multi config lists the drones, each with its own single-drone config:

    drones:
      - {config: configs/tube_mppi_mcu.yaml, label: Tube-MPPI, color: [0.2, 0.8, 0.3, 1]}
      - {config: configs/cem_mcu.yaml, label: CEM, latency: off}    # per-drone override
    wind: {preset: strong}       # ONE wind field for all drones (replaces each config's wind)
    seed: 0                      # wind seed and every controller's sampling seed
    latency: mcu                 # mcu (simulated STM32H743 solve time) | off
    mcu_mflops: 100

The world, airframe and physics settings must be the same in every drone config
(checked); controller, battery and time limit come from each drone's config. The
drones do not interact and share one wind field (mujoco_sim/multi_env.py), so each
drone flies exactly what its single-drone run (same config, wind, seed) flies.

Writes <out>/ with results.csv (one row per drone, same columns as the sweep's
results.csv, plus label and finish_rank), summary.csv (per drone: the main
metrics), finish_order.csv, trajectories.png (top view of all paths),
trajectories.npz, wind.json, meta.json, and with --record the video (MP4 if
imageio-ffmpeg is installed, otherwise an animated WebP next to the requested path).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import _load_raw, _merge, config_from_dict

DEFAULT_COLORS = [[0.12, 0.47, 0.71, 1], [1.0, 0.5, 0.05, 1], [0.17, 0.63, 0.17, 1], [0.84, 0.15, 0.16, 1],
                  [0.58, 0.4, 0.74, 1], [0.55, 0.34, 0.29, 1], [0.89, 0.47, 0.76, 1], [0.5, 0.5, 0.5, 1]]


# ---------------------------------------------------------------- config
def load_multi(path, seed=None, latency=None, mflops=None, wind=None):
    """Returns (base_cfg, drones, meta). drones: list of dicts with cfg, label, color,
    config (path), latency (MFLOPS or None)."""
    path = Path(path)
    raw = _load_raw(path)
    seed = int(raw.get("seed", 0) if seed is None else seed)
    lat_default = (latency or raw.get("latency", "off"))
    mf_default = float(mflops if mflops is not None else raw.get("mcu_mflops", 100.0))
    wind_raw = raw.get("wind", {"preset": "strong"})
    if wind is not None:
        wind_raw = {"preset": wind}
    drones = []
    for i, d in enumerate(raw["drones"]):
        cpath = Path(d["config"])
        if not cpath.is_absolute() and not cpath.exists():
            cpath = path.parent / cpath
        r = _load_raw(cpath)
        r["wind"] = dict(wind_raw)                     # one shared wind for every drone
        r["sim"] = _merge(r.get("sim", {}), {"seed": seed, "viewer": False, "realtime": False})
        if "duration" in raw:
            r["sim"]["duration"] = float(raw["duration"])
        cfg = config_from_dict(r)
        lat = d.get("latency", lat_default) if latency is None else latency
        mf = float(d.get("mcu_mflops", mf_default)) if mflops is None else float(mflops)
        drones.append({"cfg": cfg, "config": str(d["config"]), "label": d.get("label", cfg.controller.name),
                       "color": d.get("color", DEFAULT_COLORS[i % len(DEFAULT_COLORS)]),
                       "latency": mf if lat == "mcu" else None})
    base = drones[0]["cfg"]
    return base, drones, {"seed": seed, "wind": wind_raw, "latency": lat_default, "mcu_mflops": mf_default}


def make_controllers(env, drones, seed):
    from .controllers import CONTROLLERS, make_controller
    from .mcu import LatencyModel
    ctrls = []
    for slot, d in zip(env.drones, drones):
        cfg = d["cfg"]
        params = dict(cfg.controller.params)
        if "seed" in getattr(CONTROLLERS[cfg.controller.name], "defaults", {}):
            params["seed"] = int(seed)
        c = make_controller(cfg.controller.name, env.P, cfg.world, params, slot)   # plans on the static world
        if d["latency"]:
            if not hasattr(c, "_compute_latency"):
                raise ValueError(f"{d['label']}: {cfg.controller.name} has no compute-latency support")
            c.latency_model = LatencyModel(d["latency"])
        ctrls.append(c)
    return ctrls


# ---------------------------------------------------------------- visuals
TRAIL_DT = 0.05


class MultiDecor:
    """Per drone: trail, beacon, label, and a marker at its current gate (in its colour)."""

    def __init__(self, env, trail_seconds=30.0, beacon=0.25):
        self.env, self.beacon = env, beacon
        self.labels = True                                   # name tags above the drones
        self.trails = [deque(maxlen=max(1, int(trail_seconds / TRAIL_DT))) for _ in env.drones]
        self._last_t = -np.inf

    def update(self):
        t = self.env.time
        if t - self._last_t >= TRAIL_DT:
            for d, tr in zip(self.env.drones, self.trails):
                if not d.done or not tr or np.linalg.norm(tr[-1] - d.position) > 1e-6:
                    tr.append(d.position)
            self._last_t = t

    def draw(self, scn, clear=False):
        import mujoco
        from .visuals import SceneDecorator as SD
        if clear:
            scn.ngeom = 0
        n = len(self.env.drones)
        for k, (d, tr) in enumerate(zip(self.env.drones, self.trails)):
            col = list(d.rgba[:3])
            pts = list(tr) + [d.position]
            for i in range(len(pts) - 1):
                SD._line(scn, pts[i], pts[i + 1], 0.02, col + [0.25 + 0.6 * (i + 1) / len(pts)])
            if not d.done:                                   # its current gate / the goal
                tgt = d.gate_centres[d.gate_index] if d.gate_index < len(d.gate_centres) else d.goal
                lat = d.gate_laterals[d.gate_index] if d.gate_index < len(d.gate_centres) else np.array([1, 0, 0])
                p = tgt + lat * 0.12 * (k - (n - 1) / 2) + np.array([0, 0, 0.62])
                SD._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.06] * 3, p, col + [0.95])
            alpha = 0.35 if not d.done else 0.12
            g = SD._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [self.beacon] * 3, d.position, col + [alpha])
            if g is not None:
                g.emission = 0.5
            if not self.labels:
                continue
            g = SD._geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.001] * 3,     # labels stacked by drone
                         d.position + [0, 0, 0.3 + 0.16 * k], col + [0.0])
            if g is not None:
                g.label = d.label + ("" if not d.done else (" (done)" if d.termination == "goal" else " (out)"))


def leaderboard(env, finish):
    """Rows (label, status text) sorted: finished by time, then racing by gates, then out."""
    rows = []
    for d in env.drones:
        g = f"{d.gate_index}/{len(d.gate_centres)}"
        if d.termination == "goal":
            key, st = (0, finish[d.index], 0), f"FINISH {finish[d.index]:6.2f} s"
        elif d.done:
            key, st = (2, -d.gate_index, 0), f"OUT {d.termination.replace('collision:', 'hit ').replace('obstacle:', '')}"
        else:
            key, st = (1, -d.gate_index, 0), f"gates {g}  {env.time:5.1f} s"
        rows.append((key, d.label, st, d))
    rows.sort(key=lambda r: r[0])
    return rows


# ---------------------------------------------------------------- recording
class Recorder:
    def __init__(self, env, cfg, path, fps=30, width=1280, height=720):
        import mujoco
        from .visuals import overview_camera
        self.env, self.path, self.fps = env, Path(path), fps
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        overview_camera(self.cam, cfg)
        self.frames, self.next_t = [], 0.0
        from PIL import ImageFont
        try:
            from matplotlib import font_manager
            self.font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 18)
            self.font_b = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 18)
        except (ImportError, OSError):
            self.font = self.font_b = ImageFont.load_default()

    def maybe_capture(self, decor, finish, force=False):
        if self.env.time + 1e-9 < self.next_t and not force:
            return
        self.next_t += 1.0 / self.fps
        r = self.renderer
        r.update_scene(self.env.data, self.cam)
        decor.draw(r.scene)
        img = r.render()
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")
        rows = leaderboard(self.env, finish)
        x0, y0, lh = 14, 12, 27
        dr.rectangle([x0 - 8, y0 - 6, x0 + 470, y0 + lh * (len(rows) + 1) + 4], fill=(0, 0, 0, 155))
        dr.text((x0, y0), f"t = {self.env.time:5.2f} s", fill=(255, 255, 255, 255), font=self.font_b)
        for i, (_, lab, st, d) in enumerate(rows, start=1):
            c = tuple(int(255 * v) for v in d.rgba[:3]) + (255,)
            dr.rectangle([x0, y0 + lh * i + 4, x0 + 14, y0 + lh * i + 18], fill=c)
            dr.text((x0 + 22, y0 + lh * i), f"{i}. {lab}", fill=(255, 255, 255, 255), font=self.font_b)
            dr.text((x0 + 200, y0 + lh * i), st, fill=(235, 235, 235, 255), font=self.font)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        self.frames.append(buf.getvalue())

    def close(self, hold_s=1.5):
        from PIL import Image
        self.frames += [self.frames[-1]] * int(hold_s * self.fps)
        frames = (Image.open(io.BytesIO(b)).convert("RGB") for b in self.frames)
        try:
            import imageio.v2 as imageio
            with imageio.get_writer(self.path, fps=self.fps, codec="libx264", quality=8) as w:
                for f in frames:
                    w.append_data(np.asarray(f))
            return self.path
        except ImportError:
            out = self.path.with_suffix(".webp")
            first = next(frames)
            first.save(out, save_all=True, append_images=frames, duration=round(1000 / self.fps), loop=0,
                       quality=80, method=4)
            print(f"  (imageio-ffmpeg is not installed, so the video is an animated WebP: {out}; "
                  f"pip install imageio imageio-ffmpeg for MP4)")
            return out


class Snapshot:
    """One still at race time t, for print: the overview render cropped to the course (x pixel range
    `crop`) with the leaderboard in a white side panel, its text font_px tall, so that it stays
    legible with the image printed `print_width_in` wide (font_px 58 -> ~8.4 pt at 3.5 in). No name
    tags (the panel's colours identify the drones). Saved as PNG and as PDF (the same raster,
    embedded), with dpi metadata so that both come out print_width_in wide."""

    def __init__(self, env, cfg, t, path, width=1280, height=720, crop=(150, 1130), font_px=58,
                 print_width_in=3.5):
        import mujoco
        from .visuals import overview_camera
        self.env, self.t, self.path, self.crop, self.fpx = env, float(t), Path(path), crop, font_px
        self.print_w = print_width_in
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        overview_camera(self.cam, cfg)
        self.stop = False
        from PIL import ImageFont
        from matplotlib import font_manager
        self.font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), font_px)
        self.font_b = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), font_px)

    def maybe_capture(self, decor, finish, force=False):
        if self.stop or (self.env.time + 1e-9 < self.t and not force):
            return
        from PIL import Image, ImageDraw
        decor.labels = False
        r = self.renderer
        r.update_scene(self.env.data, self.cam)
        decor.draw(r.scene)
        img = Image.fromarray(r.render())
        if self.crop:
            img = img.crop((self.crop[0], 0, self.crop[1], img.height))
        rows = leaderboard(self.env, finish)
        f, lh = self.fpx, int(self.fpx * 1.32)
        name_w = max(int(self.font_b.getlength(f"{i}. {lab}")) for i, (_, lab, _, _) in enumerate(rows, 1))
        gate_w = int(max(self.font.getlength("gates"), self.font.getlength("4/4")))
        pad, sw = int(0.5 * f), int(0.7 * f)
        pw = pad + sw + int(0.35 * f) + name_w + int(0.6 * f) + gate_w + pad
        im = Image.new("RGB", (img.width + pw, img.height), "white")
        im.paste(img, (0, 0))
        dr = ImageDraw.Draw(im)
        x0 = img.width + pad
        y = int(0.45 * f)
        dr.text((x0, y), f"t = {self.env.time:.2f} s", fill="black", font=self.font_b)
        y += int(lh * 1.25)
        xg = x0 + sw + int(0.35 * f) + name_w + int(0.6 * f)
        dr.text((xg, y), "gates", fill=(70, 70, 70), font=self.font, anchor="la")
        y += lh
        ng = len(self.env.drones[0].gate_centres)
        for i, (_, lab, _, d) in enumerate(rows, 1):
            c = tuple(int(255 * v) for v in d.rgba[:3])
            dr.rectangle([x0, y + int(0.18 * f), x0 + sw, y + int(0.18 * f) + sw], fill=c)
            dr.text((x0 + sw + int(0.35 * f), y), f"{i}. {lab}", fill="black", font=self.font_b)
            dr.text((xg, y), f"{d.gate_index}/{ng}", fill="black", font=self.font)
            y += lh
        self.path.parent.mkdir(parents=True, exist_ok=True)
        dpi = im.width / self.print_w
        im.save(self.path.with_suffix(".png"), dpi=(dpi, dpi))
        im.save(self.path.with_suffix(".pdf"), "PDF", resolution=dpi)
        self.font_pt = self.fpx / dpi * 72
        self.stop = True
        print(f"snapshot at t = {self.env.time:.3f} s: {self.path.with_suffix('.png')} (+ .pdf), {im.size[0]}x{im.size[1]} px, "
              f"text {self.font_pt:.1f} pt at {self.print_w:g} in wide")


# ---------------------------------------------------------------- loop
def run_race(env, ctrls, metrics, loggers, viewer=None, decor=None, recorder=None, realtime=False):
    """All drones, lock-step. Returns {index: finish time} and wall-clock seconds."""
    obs = env.reset()
    for c, m, o in zip(ctrls, metrics, obs):
        tic = time.perf_counter()
        c.reset(o)
        m.on_reset(time.perf_counter() - tic)
    finish = {}
    wall = time.perf_counter()
    while not env.all_done:
        tic = time.perf_counter()
        us = {}
        for i in env.active:
            metrics[i].before_compute()
            us[i] = ctrls[i].compute(obs[i])
            metrics[i].after_compute(obs[i])
        obs, infos = env.step(us)
        for i, info in infos.items():
            metrics[i].after_step(obs[i])
            loggers[i].record(obs[i], us[i], info)
            if info["done"]:
                d = env.drones[i]
                finish[i] = d.time
                print(f"  t={d.time:6.2f}s  {d.label}: {d.termination}  (gates {d.gate_index}/{len(d.gate_centres)})")
        if decor is not None:
            decor.update()
        if recorder is not None:
            recorder.maybe_capture(decor, finish)
            if getattr(recorder, "stop", False):
                break
        if viewer is not None:
            if not viewer.is_running():
                break
            with viewer.lock():
                decor.draw(viewer.user_scn, clear=True)
                rows = leaderboard(env, finish)
                import mujoco
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  f"t = {env.time:5.2f} s\n" + "\n".join(f"{k}. {lab}" for k, (_, lab, _, _)
                                                                        in enumerate(rows, 1)),
                                  "\n" + "\n".join(st for _, _, st, _ in rows)))
            viewer.sync()
            if realtime:
                time.sleep(max(0.0, env.control_dt - (time.perf_counter() - tic)))
    if recorder is not None:
        recorder.maybe_capture(decor, finish, force=True)
    return finish, time.perf_counter() - wall


# ---------------------------------------------------------------- outputs
def result_rows(env, drones, ctrls, metrics, loggers, seed, finish):
    from .sweep import variant_name
    from .wind import resolve_wind
    w = resolve_wind(env.cfg.wind)
    wp = w["params"]
    order = sorted([i for i in finish if env.drones[i].termination == "goal"], key=lambda i: finish[i])
    rank = {i: k + 1 for k, i in enumerate(order)}
    rows = []
    for i, (slot, d, c, m, lg) in enumerate(zip(env.drones, drones, ctrls, metrics, loggers)):
        met = m.summary(lg.summary(slot))
        rows.append({"label": d["label"], "finish_rank": rank.get(i, ""),
                     "variant": variant_name(d["config"], d["cfg"].controller.name, d["latency"]),
                     "controller": d["cfg"].controller.name, "config": d["config"],
                     "wind": w["preset"] or w["model"], "latency_mflops": d["latency"] or 0.0,
                     "value": None, "seed": seed, **met,
                     "wind_model": w["model"], "wind_sigma": w["sigma"], "wind_theta": w["theta"],
                     "wind_base_shear_strength": wp.get("base_shear_strength", float("nan")),
                     "wind_turbulence_sigma": wp.get("turbulence_sigma", float("nan")),
                     "wind_shear_width": wp.get("shear_width", float("nan"))})
    return rows


def _write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader(); wr.writerows(rows)


def draw_course(ax, cfg, slot, gate_color="tab:orange", gate_labels=True):
    """Top-down course: obstacles, gates (from an env or drone slot), start and goal."""
    import matplotlib.pyplot as plt
    for o in cfg.world.obstacles:
        if o.type == "prism":
            patch = plt.Polygon(np.asarray(o.vertices, float) + np.asarray(o.pos[:2], float), closed=True,
                                color="0.65", alpha=0.7)
        elif o.type in ("cylinder", "sphere", "capsule"):
            patch = plt.Circle(o.pos[:2], o.size[0], color="0.65", alpha=0.7)
        else:
            patch = plt.Rectangle((o.pos[0] - o.size[0], o.pos[1] - o.size[1]), 2 * o.size[0], 2 * o.size[1],
                                  color="0.65", alpha=0.7)
        ax.add_patch(patch)
    for k, (c, lat, h) in enumerate(zip(slot.gate_centres, slot.gate_laterals, slot.gate_half)):
        ends = np.array([c - lat * h[0], c + lat * h[0]])
        ax.plot(ends[:, 0], ends[:, 1], color=gate_color, lw=5, solid_capstyle="butt", zorder=3)
        if gate_labels:
            ax.annotate(f"G{k}", c[:2], textcoords="offset points", xytext=(6, 6), fontsize=10)
    ax.plot(*cfg.world.start_pos[:2], "ko", ms=8, label="start")
    ax.add_patch(plt.Circle(cfg.world.goal_pos[:2], cfg.world.goal_radius, color="tab:green", alpha=0.4))


def plot_trajectories(env, loggers, rows, path, title=""):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    cfg = env.cfg
    fig, ax = plt.subplots(figsize=(9, 9))
    draw_course(ax, cfg, env.drones[0])
    for d, lg, r in zip(env.drones, loggers, rows):
        x = lg.arrays()["state"][:, :3]
        st = (f"{r['time_s']:.2f} s" if r["success"] else r["termination"].replace("collision:", "hit "))
        ax.plot(x[:, 0], x[:, 1], color=d.rgba[:3], lw=1.6, alpha=0.9, label=f"{d.label}: {st}", zorder=4)
        if not r["success"]:
            ax.plot(x[-1, 0], x[-1, 1], "x", color=d.rgba[:3], ms=13, mew=3, zorder=5)
    lo, hi = cfg.world.bounds_min, cfg.world.bounds_max
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title(title, fontsize=10)
    ax.grid(True, ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(out, env, drones, ctrls, metrics, loggers, meta, finish, wall_s, title=""):
    from .wind import resolve_wind
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = result_rows(env, drones, ctrls, metrics, loggers, meta["seed"], finish)
    _write_csv(out / "results.csv", rows)
    keys = ("label", "variant", "termination", "success", "finish_rank", "time_s", "energy_j", "mean_power_w",
            "gates_passed", "gates_missed_first_pass", "min_clearance_obstacle_m", "min_clearance_gate_m",
            "path_length_m", "max_speed_mps", "mcu_ms_pess_mean", "latency_ms_mean", "plan_age_ms_mean")
    _write_csv(out / "summary.csv", [{k: r.get(k, "") for k in keys} for r in rows])
    fin = sorted([r for r in rows if r["success"]], key=lambda r: r["time_s"])
    best = fin[0]["time_s"] if fin else float("nan")
    order = [{"rank": k + 1, "label": r["label"], "variant": r["variant"], "time_s": r["time_s"],
              "gap_s": r["time_s"] - best, "energy_j": r["energy_j"]} for k, r in enumerate(fin)]
    order += [{"rank": "DNF", "label": r["label"], "variant": r["variant"], "time_s": r["time_s"],
               "gap_s": "", "energy_j": r["energy_j"], "termination": r["termination"],
               "gates_passed": r["gates_passed"]}
              for r in sorted([r for r in rows if not r["success"]], key=lambda r: (-r["gates_passed"], -r["time_s"]))]
    _write_csv(out / "finish_order.csv", order)
    np.savez_compressed(out / "trajectories.npz", **{f"{d.label}": lg.arrays()["state"][:, :3]
                                                    for d, lg in zip(env.drones, loggers)},
                        t=loggers[0].arrays()["t"])
    with open(out / "wind.json", "w") as fh:
        json.dump(resolve_wind(env.cfg.wind), fh, indent=2)
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        rev = ""
    with open(out / "meta.json", "w") as fh:
        json.dump({**meta, "drones": [{k: d[k] for k in ("label", "config", "color", "latency")} for d in drones],
                   "wall_s": wall_s, "git_commit": rev, "date": datetime.now().isoformat(timespec="seconds")},
                  fh, indent=2)
    plot_trajectories(env, loggers, rows, out / "trajectories.png", title)
    return rows, order


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/multi_race.yaml")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--wind", help="wind preset for all drones (overrides the multi config)")
    ap.add_argument("--latency", choices=["off", "mcu"], help="override every drone's latency setting")
    ap.add_argument("--mcu-mflops", type=float, help="MCU throughput for latency mcu (default 100)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--realtime", action="store_true", help="pace the viewer at real time")
    ap.add_argument("--record", help="render the overview camera to this video (30 fps)")
    ap.add_argument("--out", help="output directory (default runs/<timestamp>_multi)")
    ap.add_argument("--snapshot", nargs=2, metavar=("T", "PATH"),
                    help="headless: render one print still at race time T to PATH (.png and .pdf) and stop "
                         "(no other outputs)")
    args = ap.parse_args(argv)

    from .logger import EpisodeLogger
    from .metrics import MetricsRecorder
    from .multi_env import MultiDroneEnv
    from .wind import format_wind, resolve_wind

    base, drones, meta = load_multi(args.config, args.seed, args.latency, args.mcu_mflops, args.wind)
    env = MultiDroneEnv(base, [d["cfg"] for d in drones], [d["label"] for d in drones],
                        [d["color"] for d in drones])
    print(f"{len(drones)} drones, seed {meta['seed']}, " + format_wind(resolve_wind(base.wind)))
    for d in drones:
        print(f"  {d['label']:<14s} {d['config']:<30s} latency: "
              + (f"MCU {d['latency']:g} MFLOPS" if d["latency"] else "off"))
    ctrls = make_controllers(env, drones, meta["seed"])
    metrics = [MetricsRecorder(slot, c) for slot, c in zip(env.drones, ctrls)]
    loggers = [EpisodeLogger() for _ in drones]
    decor = MultiDecor(env, base.visual.trail_seconds)
    rec = Recorder(env, base, args.record) if args.record else None
    if args.snapshot:
        snap = Snapshot(env, base, float(args.snapshot[0]), args.snapshot[1])
        run_race(env, ctrls, metrics, loggers, decor=decor, recorder=snap)
        return

    if args.no_viewer:
        finish, wall = run_race(env, ctrls, metrics, loggers, decor=decor, recorder=rec)
    else:
        import mujoco
        import mujoco.viewer
        from .visuals import overview_camera
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            with viewer.lock():
                overview_camera(viewer.cam, base)
            finish, wall = run_race(env, ctrls, metrics, loggers, viewer, decor, rec, args.realtime)
            print("race over. Close the viewer window to finish.")
            while viewer.is_running():
                time.sleep(0.05)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out or Path(base.sim.output_dir) / f"{stamp}_multi")
    lat = "off" if all(d["latency"] is None for d in drones) else f"MCU {meta['mcu_mflops']:g} MFLOPS"
    title = (f"{Path(args.config).stem}: {len(drones)} drones, wind {resolve_wind(base.wind)['preset']}, "
             f"seed {meta['seed']}, latency {lat}")
    rows, order = write_outputs(out, env, drones, ctrls, metrics, loggers, meta, finish, wall, title)
    if rec is not None:
        vid = rec.close()
        print(f"video: {vid}")
    print(f"\n{'rank':<5s} {'drone':<14s} {'time (s)':>9s} {'gap':>7s} {'energy':>8s}  result")
    for o in order:
        gap = f"{o['gap_s']:+.2f}" if o["gap_s"] != "" else ""
        print(f"{str(o['rank']):<5s} {o['label']:<14s} {o['time_s']:9.2f} {gap:>7s} {o['energy_j']:8.1f}  "
              + (o.get("termination", "goal") or ""))
    print(f"\nwall clock {wall:.1f} s; saved to {out}/")


if __name__ == "__main__":
    main()
