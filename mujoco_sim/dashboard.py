"""Telemetry dashboard, modelled on the 2D MPPI simulation's figure.

Left:  top-down map (wind field, obstacles, gates with heights, flown path
       coloured by altitude, planned path and sampled rollouts (MPPI, DWA), drone, velocity and
       wind arrows, HUD), and an altitude-vs-time panel with the gate heights.
Right: velocity, acceleration, wind (true and estimated) and battery
       (state of charge and power) against time, with gate passes marked.

Live mode opens a matplotlib window next to the MuJoCo viewer and redraws it
visual.dashboard_hz times per simulated second. Either way, save() writes the
final figure (mujoco_sim.run saves it as dashboard.png in the run folder).
"""

from __future__ import annotations

import numpy as np

SAMPLE_DT = 0.05          # s between recorded samples (as the 2D sim's step)

C = {"x": "#3182ce", "y": "#38a169", "z": "#805ad5", "mag": "#1a202c", "plan": "#dd6b20",
     "samples": "#63b3ed", "wind_x": "#00a3c4", "wind_y": "#d69e2e", "est": "#718096",
     "soc": "#2f855a", "power": "#c53030", "pred": "#ed8936", "obst": "#4a5568",
     "gate_next": "#22c55e", "gate_later": "#f59e0b", "gate_done": "#a0aec0", "cursor": "#dd6b20"}


class Dashboard:
    def __init__(self, env, controller=None, live: bool = False, hz: float = 4.0):
        import matplotlib
        if live:
            matplotlib.use("TkAgg", force=True)
        else:
            matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        self.plt = plt
        self.env, self.ctrl, self.live = env, controller, live
        self.draw_dt = 1.0 / max(hz, 0.1)
        self.cfg = env.cfg
        self.rows: dict[str, list] = {k: [] for k in (
            "t", "pos", "vel", "acc", "wind", "wind_est", "soc", "power", "energy", "voltage",
            "clear", "pred_power")}
        self.gate_events: list[tuple[float, str]] = []
        self._last_sample = -np.inf
        self._last_draw = -np.inf
        self._prev_vel = None
        self._build()
        if live:
            plt.ion()
            plt.show(block=False)
            self._redraw()

    # ---------------------------------------------------------------- record
    def record(self, obs: dict, info: dict | None = None) -> None:
        t = obs["t"]
        for e in (info or {}).get("events", []):
            if e.endswith("_passed"):
                k = int(e[4:].split("_")[0])
                self.gate_events.append((t, f"CP{k + 1}"))
        if t - self._last_sample < SAMPLE_DT - 1e-9:
            return
        v = obs["vel"].copy()
        acc = np.zeros(3) if self._prev_vel is None else (v - self._prev_vel) / max(t - self._last_sample, 1e-6)
        self._prev_vel, self._last_sample = v, t
        b = obs["battery"]
        r = self.rows
        r["t"].append(t); r["pos"].append(obs["pos"].copy()); r["vel"].append(v); r["acc"].append(acc)
        r["wind"].append(obs["wind"].copy())
        r["wind_est"].append(np.asarray(getattr(self.ctrl, "wind_est", np.full(3, np.nan)), float).copy())
        r["soc"].append(100.0 * b["soc"]); r["power"].append(b["power_w"])
        r["energy"].append(b["energy_j"]); r["voltage"].append(b["voltage"])
        r["clear"].append(self._clearance(obs["pos"]))
        pp = getattr(self.ctrl, "plan_power", None)
        r["pred_power"].append(float(pp[0]) if pp is not None and len(pp) else np.nan)

    def update(self, obs: dict, info: dict | None = None) -> None:
        """record() + redraw in live mode when due."""
        self.record(obs, info)
        if self.live and obs["t"] - self._last_draw >= self.draw_dt:
            self._last_draw = obs["t"]
            self._redraw()

    def pump(self) -> None:
        """Keep a live window responsive while nothing else is happening."""
        if self.live and self.plt.fignum_exists(self.fig.number):
            self.fig.canvas.flush_events()

    def save(self, path) -> None:
        self._redraw(final=True)
        self.fig.savefig(path, dpi=110)

    def close(self) -> None:
        self.plt.close(self.fig)

    # ------------------------------------------------------------- figure
    def _build(self):
        import matplotlib.patches as mpatches
        from matplotlib.collections import LineCollection
        plt, w = self.plt, self.cfg.world
        fig = plt.figure(figsize=(16.5, 9.8))
        gs = fig.add_gridspec(4, 2, width_ratios=[1.2, 1.0], height_ratios=[1, 1, 1, 1],
                              hspace=0.5, wspace=0.22, left=0.05, right=0.94, top=0.94, bottom=0.06)
        ax = fig.add_subplot(gs[0:3, 0])
        ax_alt = fig.add_subplot(gs[3, 0])
        ax_vel = fig.add_subplot(gs[0, 1])
        ax_acc = fig.add_subplot(gs[1, 1], sharex=ax_vel)
        ax_wind = fig.add_subplot(gs[2, 1], sharex=ax_vel)
        ax_bat = fig.add_subplot(gs[3, 1], sharex=ax_vel)
        ax_pwr = ax_bat.twinx()
        self.fig, self.ax, self.ax_alt = fig, ax, ax_alt
        self.ax_vel, self.ax_acc, self.ax_wind, self.ax_bat, self.ax_pwr = ax_vel, ax_acc, ax_wind, ax_bat, ax_pwr
        name = type(self.ctrl).__name__ if self.ctrl is not None else "controller"
        w_e = getattr(self.ctrl, "params", {}).get("w_energy", None) if self.ctrl is not None else None
        fig.suptitle(f"3D drone race: {name}" + (f"  (w_energy = {w_e:g})" if w_e is not None else ""),
                     fontsize=13, fontweight="bold")

        lo, hi = np.asarray(w.bounds_min, float), np.asarray(w.bounds_max, float)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title("Top view (path coloured by altitude)", fontsize=10.5, fontweight="bold")
        ax.grid(True, ls="--", alpha=0.35)

        # wind field (sampled at the race height)
        g = np.linspace(lo[0] + 0.5, hi[0] - 0.5, 13), np.linspace(lo[1] + 0.5, hi[1] - 0.5, 13)
        self.gx, self.gy = np.meshgrid(*g)
        self.quiver = ax.quiver(self.gx, self.gy, np.zeros_like(self.gx), np.zeros_like(self.gy),
                                np.zeros_like(self.gx), cmap="cool", clim=(0, 5.5), alpha=0.45,
                                scale=45.0, width=0.003, zorder=1)
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        div = make_axes_locatable(ax)
        cax_alt = div.append_axes("right", size="2.5%", pad=0.08)
        cax_wind = div.append_axes("right", size="2.5%", pad=0.55)
        cb = fig.colorbar(self.quiver, cax=cax_wind)
        cb.set_label("wind speed (m/s)", fontsize=9)

        for o in w.obstacles:
            if o.type == "prism":
                patch = mpatches.Polygon(np.asarray(o.vertices, float) + np.asarray(o.pos[:2], float), closed=True)
            elif o.type in ("cylinder", "sphere", "capsule"):
                patch = mpatches.Circle(o.pos[:2], o.size[0])
            else:
                patch = mpatches.Rectangle((o.pos[0] - o.size[0], o.pos[1] - o.size[1]), 2 * o.size[0], 2 * o.size[1])
            patch.set(facecolor=C["obst"], edgecolor="#1a202c", lw=1.4, alpha=0.85, zorder=3)
            ax.add_patch(patch)

        self.gate_lines = []
        for k, (c, lat, h) in enumerate(zip(self.env.gate_centres, self.env.gate_laterals, self.env.gate_half)):
            ends = np.array([c - lat * h[0], c + lat * h[0]])
            ln, = ax.plot(ends[:, 0], ends[:, 1], lw=5, solid_capstyle="round", zorder=4)
            self.gate_lines.append(ln)
            n = self.env.gate_normals[k]
            ax.annotate("", xy=c[:2] + 0.45 * n[:2], xytext=c[:2], zorder=4,
                        arrowprops=dict(arrowstyle="->", color="#744210", lw=1.2))
            ax.text(c[0], c[1] + 0.55, f"CP{k + 1}\nz={c[2]:.2f}", ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold", color="#744210", zorder=6)

        sp = np.asarray(w.start_pos, float)
        ax.plot(sp[0], sp[1], "gs", ms=10, label="start", zorder=5)
        ax.add_patch(mpatches.Circle(w.goal_pos[:2], w.goal_radius, facecolor="#48bb78", edgecolor="#22543d",
                                     alpha=0.35, zorder=2))
        ax.plot(w.goal_pos[0], w.goal_pos[1], "r*", ms=15, label="goal", zorder=5)

        self.sample_lines = [ax.plot([], [], color=C["samples"], alpha=0.2, lw=0.9, zorder=3)[0] for _ in range(25)]
        self.path_lc = LineCollection([], cmap="viridis", lw=2.6, zorder=4)
        self.path_lc.set_clim(lo[2], hi[2])
        ax.add_collection(self.path_lc)
        cb2 = fig.colorbar(self.path_lc, cax=cax_alt)
        cb2.set_label("altitude z (m)", fontsize=9)
        self.plan_line, = ax.plot([], [], color=C["plan"], lw=2.2, label="planned path", zorder=5)
        self.drone_dot, = ax.plot([], [], "o", color="#e11d74", ms=10, mec="white", mew=1.6, label="drone", zorder=7)
        self.vel_q = ax.quiver([0], [0], [0], [0], color="#2b6cb0", scale=22, width=0.005, zorder=6)
        self.wind_q = ax.quiver([0], [0], [0], [0], color="#00a3c4", scale=22, width=0.005, zorder=6)
        self.hud = ax.text(0.015, 0.985, "", transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
                           family="monospace", zorder=8,
                           bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e0", alpha=0.92))
        ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

        # altitude
        ax_alt.set_title("Altitude", fontsize=10.5, fontweight="bold")
        ax_alt.set_ylim(lo[2], hi[2]); ax_alt.set_ylabel("z (m)"); ax_alt.set_xlabel("time (s)")
        ax_alt.grid(True, ls="--", alpha=0.4)
        groups: list[list] = []                          # merge labels of gates at ~the same height
        for k, c in sorted(enumerate(self.env.gate_centres), key=lambda kc: kc[1][2]):
            ax_alt.axhline(c[2], color=C["gate_later"], ls=":", lw=1.0)
            if groups and c[2] - groups[-1][0] < 0.1:
                groups[-1][1].append(k)
            else:
                groups.append([c[2], [k]])
        for z, ks in groups:
            ax_alt.text(0.0, z, " " + ", ".join(f"CP{k + 1}" for k in sorted(ks)), color="#744210",
                        fontsize=7.5, va="bottom")
        self.z_line, = ax_alt.plot([], [], color=C["z"], lw=1.8, label="z")
        self.alt_cursor = ax_alt.axvline(0, color=C["cursor"], lw=1.1, alpha=0.8)

        P = self.ctrl.params if hasattr(self.ctrl, "params") else {}
        v_max = float(P.get("v_max", 5.0))
        ax_vel.set_title("Velocity", fontsize=10.5, fontweight="bold"); ax_vel.set_ylabel("m/s")
        ax_vel.axhline(v_max, color=C["est"], ls=":", lw=1.1, label=f"v_max {v_max:g}")
        self.v_lines = [ax_vel.plot([], [], color=C[k], lw=1.4, label=f"v{k}")[0] for k in "xyz"]
        self.v_lines.append(ax_vel.plot([], [], color=C["mag"], lw=1.9, label="|v|")[0])
        ax_vel.set_ylim(-v_max * 1.2, v_max * 1.35)

        a_max = float(P.get("a_max", 8.0))
        ax_acc.set_title("Acceleration (realized)", fontsize=10.5, fontweight="bold"); ax_acc.set_ylabel("m/s²")
        for sgn in (1, -1):
            ax_acc.axhline(sgn * a_max, color=C["est"], ls=":", lw=1.1, label=f"±a_max {a_max:g}" if sgn > 0 else None)
        self.a_lines = [ax_acc.plot([], [], color=c, lw=1.3, label=f"a{k}")[0]
                        for k, c in zip("xyz", ("#e53e3e", "#805ad5", "#38a169"))]
        self.a_lines.append(ax_acc.plot([], [], color=C["mag"], lw=1.8, label="|a|")[0])
        ax_acc.set_ylim(-a_max * 1.4, a_max * 1.6)

        ax_wind.set_title("Wind at the drone", fontsize=10.5, fontweight="bold"); ax_wind.set_ylabel("m/s")
        self.w_lines = [ax_wind.plot([], [], color=C["wind_x"], lw=1.3, label="wx")[0],
                        ax_wind.plot([], [], color=C["wind_y"], lw=1.3, label="wy")[0],
                        ax_wind.plot([], [], color=C["mag"], lw=1.8, label="|w| true")[0],
                        ax_wind.plot([], [], color=C["est"], lw=1.4, ls="--", label="|w| estimated")[0]]
        ax_wind.set_ylim(-7, 8)

        ax_bat.set_title("Battery: state of charge & power", fontsize=10.5, fontweight="bold")
        ax_bat.set_xlabel("time (s)")
        ax_bat.set_ylabel("SoC (%)", color=C["soc"]); ax_bat.tick_params(axis="y", labelcolor=C["soc"])
        ax_pwr.set_ylabel("power (W)", color=C["power"]); ax_pwr.tick_params(axis="y", labelcolor=C["power"])
        self.soc_line, = ax_bat.plot([], [], color=C["soc"], lw=2.0, label="SoC")
        self.pwr_line, = ax_pwr.plot([], [], color=C["power"], lw=1.2, alpha=0.85, label="power (measured)")
        self.pred_line, = ax_pwr.plot([], [], color=C["pred"], lw=1.2, ls="--", alpha=0.9, label="power (planner predicted)")
        ax_bat.legend([self.soc_line, self.pwr_line, self.pred_line],
                      ["SoC", "power (measured)", "power (planner predicted)"], loc="lower left", fontsize=7.6, ncol=3)

        self.cursors = []
        for a in (ax_vel, ax_acc, ax_wind, ax_bat):
            a.grid(True, ls="--", alpha=0.4)
            self.cursors.append(a.axvline(0, color=C["cursor"], lw=1.1, alpha=0.8))
            if a is not ax_bat:
                a.legend(loc="lower left", ncol=5, fontsize=7.6, framealpha=0.9)
        self._marked = 0

    # ------------------------------------------------------------- redraw
    def _redraw(self, final: bool = False):
        r = self.rows
        if not r["t"]:
            if self.live:
                self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()
            return
        t = np.asarray(r["t"]); pos = np.asarray(r["pos"]); vel = np.asarray(r["vel"])
        acc = np.asarray(r["acc"]); wind = np.asarray(r["wind"]); west = np.asarray(r["wind_est"])
        tn = t[-1]
        t_hi = tn if final else max(5.0, tn * 1.15)
        for a in (self.ax_vel, self.ax_alt):
            a.set_xlim(0, max(t_hi, 1e-3))

        # map
        wg = np.array([[self.env.wind.velocity(np.array([x, y, pos[-1, 2]]), tn)[:2]
                        for x, y in zip(rx, ry)] for rx, ry in zip(self.gx, self.gy)])
        self.quiver.set_UVC(wg[..., 0], wg[..., 1], np.linalg.norm(wg, axis=-1))
        if len(pos) > 1:
            seg = np.stack([pos[:-1, :2], pos[1:, :2]], axis=1)
            self.path_lc.set_segments(seg)
            self.path_lc.set_array(0.5 * (pos[:-1, 2] + pos[1:, 2]))
        plan = getattr(self.ctrl, "plan_traj", None)
        samples = getattr(self.ctrl, "sample_trajs", None)
        show_live = not (final and self.env.done)
        if plan is not None and show_live:
            self.plan_line.set_data(plan[:, 0], plan[:, 1])
        else:
            self.plan_line.set_data([], [])
        for i, ln in enumerate(self.sample_lines):
            if samples is not None and i < len(samples) and show_live:
                ln.set_data(samples[i][:, 0], samples[i][:, 1])
            else:
                ln.set_data([], [])
        p, v, wd = pos[-1], vel[-1], wind[-1]
        self.drone_dot.set_data([p[0]], [p[1]])
        self.vel_q.set_offsets([p[:2]]); self.vel_q.set_UVC([v[0]], [v[1]])
        self.wind_q.set_offsets([p[:2]]); self.wind_q.set_UVC([wd[0]], [wd[1]])
        gi = self.env.gate_index
        for k, ln in enumerate(self.gate_lines):
            ln.set_color(C["gate_done"] if k < gi else C["gate_next"] if k == gi else C["gate_later"])
        n_g = len(self.gate_lines)
        target = f"CP{gi + 1}" if gi < n_g else "GOAL"
        status = self.env.termination or "flying"
        self.hud.set_text(
            f"time      {tn:6.2f} s   [{status}]\n"
            f"speed     {np.linalg.norm(v):5.2f} m/s\n"
            f"accel     {np.linalg.norm(acc[-1]):5.2f} m/s²\n"
            f"altitude  {p[2]:5.2f} m\n"
            f"wind      {np.linalg.norm(wd):5.2f} m/s ({wd[0]:+.1f}, {wd[1]:+.1f})\n"
            f"battery   {r['soc'][-1]:5.1f} % ({r['voltage'][-1]:.2f} V, {r['power'][-1]:.1f} W)\n"
            f"energy    {r['energy'][-1]:6.1f} J\n"
            f"clearance {r['clear'][-1]:5.2f} m\n"
            f"target    {target} ({min(gi, n_g)}/{n_g} gates)")

        # time series
        self.z_line.set_data(t, pos[:, 2])
        for i, ln in enumerate(self.v_lines[:3]):
            ln.set_data(t, vel[:, i])
        self.v_lines[3].set_data(t, np.linalg.norm(vel, axis=1))
        for i, ln in enumerate(self.a_lines[:3]):
            ln.set_data(t, acc[:, i])
        self.a_lines[3].set_data(t, np.linalg.norm(acc, axis=1))
        self.w_lines[0].set_data(t, wind[:, 0]); self.w_lines[1].set_data(t, wind[:, 1])
        self.w_lines[2].set_data(t, np.linalg.norm(wind, axis=1))
        self.w_lines[3].set_data(t, np.linalg.norm(west, axis=1))
        soc, pw = np.asarray(r["soc"]), np.asarray(r["power"])
        self.soc_line.set_data(t, soc); self.pwr_line.set_data(t, pw)
        self.pred_line.set_data(t, np.asarray(r["pred_power"]))
        self.ax_bat.set_ylim(max(0.0, soc.min() - 0.5), 100.2)
        self.ax_pwr.set_ylim(0, max(10.0, np.nanmax(pw) * 1.15))
        for cur in self.cursors + [self.alt_cursor]:
            cur.set_xdata([tn, tn])

        # gate pass markers
        for tg, label in self.gate_events[self._marked:]:
            for a in (self.ax_vel, self.ax_acc, self.ax_wind, self.ax_bat, self.ax_alt):
                a.axvline(tg, color="#38a169", ls="--", lw=1.0, alpha=0.6)
            self.ax_vel.text(tg, self.ax_vel.get_ylim()[1] * 0.98, label, fontsize=7.5, color="#276749",
                             ha="center", va="top", fontweight="bold")
        self._marked = len(self.gate_events)

        if self.live:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

    def _clearance(self, p) -> float:
        shapes = getattr(self.ctrl, "obstacles", None)
        if not shapes:
            return float("nan")
        d = min(float(s.sdf(p[None])[0]) for s in shapes)
        return d - self.cfg.drone.collision_radius
