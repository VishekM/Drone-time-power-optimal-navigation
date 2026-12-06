"""Cross-check of the hand-counted FLOPs in mujoco_sim/mcu.py.

    python -m mujoco_sim.opcount --config configs/default.yaml

Runs the controllers' real numpy code on object arrays of CountingFloat, a float
that counts every arithmetic operation it takes part in (numpy calls the Python
operators element by element for object arrays). Weights as in mcu.py
(divide = sqrt = 4, exp = 10, rest 1). Checked:
  - each shape's exact SDF on one point            vs mcu.sdf_cost
  - _step, predicted_power, _reached, cost-to-go   vs the per-step constants
  - one full rollout (_rollout_cost, 2 samples, full horizon, from a state
    mid-course): counted operations vs mcu's formula evaluated with the same
    call's counters (bounding-box tests, exact SDFs). MPPI, CEM, iCEM and
    Tube-MPPI share this rollout; DWA's arc loop (command, walls) and the
    min-snap LQR step are hand-counted only.
numpy's code differs from a C port in places (it evaluates both sides of
np.where, it cannot fuse operations), so agreement within ~25 % is expected.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from . import mcu

COUNT = {"add": 0, "div": 0, "sqrt": 0, "exp": 0}


def _reset():
    for k in COUNT:
        COUNT[k] = 0


def _weighted():
    return mcu.fe(COUNT["add"], div=COUNT["div"], sqrt=COUNT["sqrt"], exp=COUNT["exp"])


def _v(x):
    return x.v if isinstance(x, CF) else float(x)


class CF:
    """Counting float."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = float(v)

    def _bin(self, o, f, kind="add"):
        COUNT[kind] += 1
        return CF(f(self.v, _v(o)))

    __add__ = lambda s, o: s._bin(o, lambda a, b: a + b)            # noqa: E731
    __radd__ = lambda s, o: s._bin(o, lambda a, b: b + a)           # noqa: E731
    __sub__ = lambda s, o: s._bin(o, lambda a, b: a - b)            # noqa: E731
    __rsub__ = lambda s, o: s._bin(o, lambda a, b: b - a)           # noqa: E731
    __mul__ = lambda s, o: s._bin(o, lambda a, b: a * b)            # noqa: E731
    __rmul__ = lambda s, o: s._bin(o, lambda a, b: b * a)           # noqa: E731
    __truediv__ = lambda s, o: s._bin(o, lambda a, b: a / b, "div")       # noqa: E731
    __rtruediv__ = lambda s, o: s._bin(o, lambda a, b: b / a, "div")      # noqa: E731

    def __pow__(self, e):
        e = _v(e)
        if e == 2:
            COUNT["add"] += 1
        elif e == 4:
            COUNT["add"] += 2
        elif e == 0.5:
            COUNT["sqrt"] += 1
        elif e == 1.5:
            COUNT["add"] += 1; COUNT["sqrt"] += 1
        else:
            COUNT["exp"] += 2
        return CF(self.v ** e)

    def __neg__(self):
        COUNT["add"] += 1
        return CF(-self.v)

    def __pos__(self):
        return self

    def __abs__(self):
        COUNT["add"] += 1
        return CF(abs(self.v))

    def _cmp(self, o, f):
        COUNT["add"] += 1
        return f(self.v, _v(o))

    __lt__ = lambda s, o: s._cmp(o, lambda a, b: a < b)     # noqa: E731
    __le__ = lambda s, o: s._cmp(o, lambda a, b: a <= b)    # noqa: E731
    __gt__ = lambda s, o: s._cmp(o, lambda a, b: a > b)     # noqa: E731
    __ge__ = lambda s, o: s._cmp(o, lambda a, b: a >= b)    # noqa: E731

    def __eq__(self, o):
        return self.v == _v(o)

    def __hash__(self):
        return hash(self.v)

    def __float__(self):
        return self.v

    def __int__(self):
        return int(self.v)

    def __index__(self):
        return int(self.v)

    def __floor__(self):
        COUNT["add"] += 1
        return CF(math.floor(self.v))

    def floor(self):
        return self.__floor__()

    def rint(self):
        COUNT["add"] += 1
        return CF(round(self.v))

    def sqrt(self):
        COUNT["sqrt"] += 1
        return CF(math.sqrt(self.v))

    def exp(self):
        COUNT["exp"] += 1
        return CF(math.exp(self.v))

    def conjugate(self):
        return self

    @property
    def real(self):
        return self

    def __repr__(self):
        return f"CF({self.v:g})"


def cf(a):
    a = np.asarray(a, float)
    out = np.empty(a.shape, object)
    out.ravel()[:] = [CF(x) for x in a.ravel()]
    return out


class _NumpyCF:
    """numpy, except that zeros() without a dtype returns a CountingFloat array."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def zeros(shape, dtype=None):
        return cf(np.zeros(shape)) if dtype is None else np.zeros(shape, dtype)

    class linalg:                          # noqa: N801
        @staticmethod
        def norm(x, *a, **kw):
            x = np.asarray(x)
            if x.dtype == object:          # np.maximum(q, 0.0) can leave plain floats
                x = np.vectorize(lambda e: e if isinstance(e, CF) else CF(e), otypes=[object])(x)
            return np.linalg.norm(x, *a, **kw)

        def __getattr__(self, name):
            return getattr(np.linalg, name)


def _count(fn, *a):
    _reset()
    fn(*a)
    return _weighted()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--t", type=float, default=3.0, help="sim time of the test state (s)")
    ap.add_argument("--wind", default="strong")
    args = ap.parse_args(argv)

    from . import DroneEnv
    from .config import load_config
    from .controllers import make_controller
    from .run import set_wind

    cfg = load_config(args.config)
    cfg.sim.viewer, cfg.sim.realtime = False, False
    set_wind(cfg, args.wind)
    env = DroneEnv(cfg)
    ctrl = make_controller(cfg.controller.name, env.P, cfg.world, cfg.controller.params, env)
    obs = env.reset()
    ctrl.reset(obs)
    while obs["t"] < args.t and not env.done:            # fly to a state mid-course
        obs, _ = env.step(ctrl.compute(obs))
    pos, vel = obs["pos"], obs["vel"]
    print(f"{cfg.controller.name}: state at t={obs['t']:.2f}s pos={np.round(pos, 2)} vel={np.round(vel, 2)}")

    print("\nexact SDF, one point:          counted   mcu.py")
    for s in ctrl.shapes:
        c = _count(s.sdf, cf(pos[None]))
        print(f"  {s.name:<18s} {c:16.0f} {mcu.sdf_cost(s):8.0f}")

    K = 1
    P0, V0, A0 = cf(pos[None]), cf(vel[None]), cf(np.zeros((1, 3)))
    u, w = cf(ctrl.U[:1]), cf(ctrl.wind_est[None])
    idx = np.full(K, ctrl.active)
    rows = [("_step", lambda: ctrl._step(P0, V0, A0, u, w), mcu.OPS["step"]),
            ("predicted_power", lambda: ctrl.predicted_power(A0), mcu.OPS["power"] - 2),
            ("_reached(with_miss)", lambda: ctrl._reached(P0, P0 + cf(vel[None]) * 0.05, idx, True),
             mcu.OPS["reached"] - 4),
            ("cost-to-go", lambda: ctrl._cost_to_go(P0, idx),
             mcu.OPS["ctg_geodesic"] if ctrl.params["cost_to_go"] == "geodesic" else mcu.OPS["ctg_euclid"])]
    print("\nper sample-step blocks:        counted   mcu.py")
    for name, fn, ref in rows:
        print(f"  {name:<22s} {_count(fn):12.0f} {ref:8.0f}")

    if mcu.kind(ctrl) not in ("mppi", "tube_mppi", "cem", "icem"):
        print("\nfull rollout: not applicable (this controller has its own rollout loop; its "
              "command / wall terms are hand-counted only)")
        return
    # One full rollout, 2 samples.
    K, T = 2, ctrl.T
    rng = np.random.default_rng(0)
    Up = ctrl._clip_u(ctrl.U[None] + rng.normal(0, ctrl.sigma, size=(K, T, 3)))
    winds = ctrl.wind_est + rng.normal(0, 1.0, size=(K, T, 3))
    c0 = mcu.snapshot(ctrl)
    import sys
    mods = [sys.modules[n] for n in ("mujoco_sim.controllers.mppi", "mujoco_sim.controllers.tube_mppi")]
    saved = [m.np for m in mods]
    for m in mods:                         # float accumulators (np.zeros(K)) become counting arrays
        m.np = _NumpyCF()
    try:
        _reset()
        ctrl._rollout_cost(cf(pos), cf(vel), cf(np.zeros(3)), cf(Up), cf(winds))
        counted = _weighted()
    finally:
        for m, o in zip(mods, saved):
            m.np = o
    d = mcu.delta(c0, mcu.snapshot(ctrl))
    kind = mcu.kind(ctrl)
    ctg = mcu.OPS["ctg_geodesic"] if ctrl.params["cost_to_go"] == "geodesic" else mcu.OPS["ctg_euclid"]
    if kind == "tube_mppi":
        n_obs = len(ctrl.obstacles)
        obs_c = mcu.OPS["obs_base_tube"] + n_obs * mcu.OPS["obs_post_tube_obstacle"] \
            + (len(ctrl.shapes) - n_obs) * mcu.OPS["obs_post_tube_gate"]
    else:
        obs_c = mcu.OPS["obs_base_mppi"] + len(ctrl.shapes) * mcu.OPS["obs_post_mppi"]
    roll = mcu.OPS["step"] + mcu.OPS["power"] + mcu.OPS["reached"] + ctg + mcu.OPS["stage"] + obs_c + 2
    sdf = np.array([mcu.sdf_cost(s) for s in ctrl.shapes])
    model = K * T * roll + K * mcu.OPS["terminal"] + d["pts"].sum() * mcu.OPS["aabb"] + d["exact"] @ sdf
    if kind == "tube_mppi":
        model += d["exact"][len(ctrl.obstacles):].sum() * mcu.OPS["band_penalty_tube_gate"]
    else:
        model += d["exact"].sum() * mcu.OPS["band_penalty_mppi"]
    print(f"\nfull rollout, K={K}, T={T}: counted {counted:,.0f}  mcu.py {model:,.0f}  "
          f"(model / counted = {model / counted:.2f}; exact SDF points {int(d['exact'].sum())}, "
          f"box tests {int(d['pts'].sum())})")


if __name__ == "__main__":
    main()
