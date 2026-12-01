"""Records an episode and computes the time / energy metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class EpisodeLogger:
    def __init__(self):
        self.rows = {k: [] for k in ("t", "state", "u", "wind", "soc", "power_w", "energy_j",
                                     "gate_index")}
        self.events: list[tuple[float, str]] = []

    def record(self, obs: dict, u: np.ndarray, info: dict | None = None) -> None:
        b = obs["battery"]
        self.rows["t"].append(obs["t"])
        self.rows["state"].append(obs["state"])
        self.rows["u"].append(np.asarray(u, float))
        self.rows["wind"].append(obs["wind"])
        self.rows["soc"].append(b["soc"])
        self.rows["power_w"].append(b["power_w"])
        self.rows["energy_j"].append(b["energy_j"])
        self.rows["gate_index"].append(obs["gate_index"])
        for e in (info or {}).get("events", []):
            self.events.append((obs["t"], e))

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.rows.items()}

    def summary(self, env) -> dict:
        a = self.arrays()
        pos = a["state"][:, 0:3] if len(a["t"]) else np.zeros((0, 3))
        speed = np.linalg.norm(a["state"][:, 3:6], axis=1) if len(a["t"]) else np.zeros(0)
        return {
            "termination": env.termination,
            "success": env.termination == "goal",
            "time_s": float(env.time),
            "energy_j": float(env.battery.state()["energy_j"]),
            "final_soc": float(env.battery.state()["soc"]),
            "gates_passed": int(env.gate_index),
            "num_gates": len(env.gate_centres),
            "path_length_m": float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))),
            "max_speed_mps": float(speed.max()) if speed.size else 0.0,
            "mean_power_w": float(np.mean(a["power_w"])) if len(a["t"]) else 0.0,
            "collisions": list(env.collisions),
            "events": [{"t": round(t, 4), "event": e} for t, e in self.events],
        }

    def save(self, out_dir: str | Path, env, name: str = "run") -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"{name}.npz", **self.arrays())
        with open(out / f"{name}_summary.json", "w") as fh:
            json.dump(self.summary(env), fh, indent=2)
        return out

    def plot(self, env, path: str | Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        a = self.arrays()
        if not len(a["t"]):
            return
        t, x = a["t"], a["state"]
        fig, ax = plt.subplots(2, 2, figsize=(12, 9))

        top = ax[0, 0]
        top.plot(x[:, 0], x[:, 1], lw=1.5, label="path")
        top.plot(*env.cfg.world.start_pos[:2], "bo", label="start")
        top.plot(*env.goal[:2], "g*", ms=14, label="goal")
        for k, (c, lat, h) in enumerate(zip(env.gate_centres, env.gate_laterals, env.gate_half)):
            ends = np.array([c - lat * h[0], c + lat * h[0]])
            top.plot(ends[:, 0], ends[:, 1], color="tab:orange", lw=4)
            top.annotate(f"G{k}", c[:2], textcoords="offset points", xytext=(4, 4))
        for o in env.cfg.world.obstacles:
            if o.type == "prism":
                patch = plt.Polygon(np.asarray(o.vertices, float) + np.asarray(o.pos[:2], float),
                                    closed=True, color="0.6", alpha=0.6)
            elif o.type in ("cylinder", "sphere", "capsule"):
                patch = plt.Circle(o.pos[:2], o.size[0], color="0.6", alpha=0.6)
            else:
                patch = plt.Rectangle((o.pos[0] - o.size[0], o.pos[1] - o.size[1]),
                                      2 * o.size[0], 2 * o.size[1], color="0.6", alpha=0.6)
            top.add_patch(patch)
        top.set(xlabel="x (m)", ylabel="y (m)", title="Top view (obstacle yaw not drawn)")
        top.set_aspect("equal")
        top.legend(loc="best", fontsize=8)

        ax[0, 1].plot(t, x[:, 0:3])
        ax[0, 1].plot(t, np.linalg.norm(x[:, 3:6], axis=1), "k--")
        ax[0, 1].legend(["x", "y", "z", "|v|"], fontsize=8)
        ax[0, 1].set(xlabel="t (s)", title="Position (m) and speed (m/s)")

        ax[1, 0].plot(t, a["u"])
        ax[1, 0].axhline(env.P.f_max, color="k", ls=":")
        ax[1, 0].legend(["f1", "f2", "f3", "f4", "f_max"], fontsize=8)
        ax[1, 0].set(xlabel="t (s)", ylabel="N", title="Motor thrusts")

        ax[1, 1].plot(t, a["power_w"], label="power (W)")
        ax2 = ax[1, 1].twinx()
        ax2.plot(t, 100 * a["soc"], color="tab:red", label="SoC (%)")
        ax[1, 1].set(xlabel="t (s)", title="Battery")
        ax[1, 1].legend(loc="lower left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)

        s = self.summary(env)
        fig.suptitle(f"{s['termination']} | t = {s['time_s']:.2f} s | E = {s['energy_j']:.1f} J | "
                     f"gates {s['gates_passed']}/{s['num_gates']}")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
