"""The DEI combined case, defined once, with the spacing constraint enforced.

`scripts/run_dei_single_neighbor.py` produced the OMAE layouts with plain ADAM
and only a polygon projection - the 3D minimum spacing the paper states in
Eq. 9 was never applied, and 100% of the A=0.04 layouts violate it. Everything
here goes through `scheduled_sgd_solve`, which carries a real spacing penalty,
so both the tuning stage and the production stage solve the same constrained
problem.

Import this from both, never redefine the case in a runner.
"""

import jax
jax.config.update("jax_enable_x64", True)

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_dei_single_neighbor as dei
from scheduled_sgd import scheduled_sgd_solve

from pixwake import WakeSimulation
from pixwake.deficit.gaussian import TurboGaussianDeficit
from pixwake.superposition import SquaredSum

D = float(dei.TARGET_ROTOR_DIAMETER)          # 240 m
N_TARGET = int(dei.TARGET_N_TURBINES)         # 66
MIN_SPACING_D = 3.0                           # paper Eq. 9, "three in this case study"
TI = 0.06


def boundary_ccw():
    """The design domain: convex hull of the tender zone, wound CCW.

    Deliberately the hull, not the raw polygon. The tender zone is slightly
    non-convex, and the solver's boundary penalty takes the convex half-plane
    path, which needs a convex CCW polygon (fed the raw CW hexagon it reports
    every turbine as outside and collapses the layout).

    The hull is 2.7% larger in area than the tender zone (362.9 vs 353.4 km^2),
    so this is a marginally more permissive site than the lease. Anything that
    draws or checks these layouts must use THIS polygon - measuring them against
    the raw hexagon reports ~6% of turbines as out of bounds when they are
    simply in the hull's extra sliver.
    """
    raw = np.asarray(dei.load_target_boundary()).T        # (n_vertices, 2)
    return raw[ConvexHull(raw).vertices]


def outside_distance(x, y, poly=None):
    """Distance beyond the design domain for each turbine (0 when inside)."""
    from matplotlib.path import Path as MplPath
    poly = boundary_ccw() if poly is None else poly
    pts = np.column_stack([np.asarray(x), np.asarray(y)])
    inside = MplPath(poly).contains_points(pts)
    d = None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
        dd = np.hypot(*(pts - (a + t[:, None] * ab)).T)
        d = dd if d is None else np.minimum(d, dd)
    return np.where(inside, 0.0, d)


def load_case(a_param, n_bins=24):
    """Simulation, wind rose and neighbour turbines for the combined case."""
    wd_ts, ws_ts = dei.load_wind_data()
    wd, ws, weights = dei.compute_binned_wind_rose(wd_ts, ws_ts, n_bins=n_bins)
    sim = WakeSimulation(dei.create_dei_turbine(),
                         TurboGaussianDeficit(A=a_param, superposition=SquaredSum()))

    xs, ys = [], []
    for i in range(1, dei.N_NEIGHBOR_FARMS + 1):
        xn, yn = dei.load_neighbor_layout(i)
        if xn is not None:
            xs.append(np.asarray(xn))
            ys.append(np.asarray(yn))
    nx, ny = np.concatenate(xs), np.concatenate(ys)

    return dict(sim=sim, wd=jnp.asarray(wd), ws=jnp.asarray(ws),
                weights=jnp.asarray(weights),
                nx=jnp.asarray(nx), ny=jnp.asarray(ny),
                boundary=jnp.asarray(boundary_ccw()),
                boundary_np=boundary_ccw())


def make_aep(case, with_neighbors):
    """AEP of the 66 target turbines in GWh, neighbours optionally present."""
    sim, wd, ws, w = case["sim"], case["wd"], case["ws"], case["weights"]
    nx, ny = case["nx"], case["ny"]

    def aep(x, y):
        if with_neighbors:
            xa = jnp.concatenate([x, nx])
            ya = jnp.concatenate([y, ny])
        else:
            xa, ya = x, y
        power = sim(xa, ya, ws_amb=ws, wd_amb=wd, ti_amb=TI).power()
        return jnp.sum(power[:, :len(x)] * w[:, None]) * 8760 / 1e6

    return aep


def random_start(seed, boundary_np):
    """Uniform random layout inside the polygon, matching the OMAE sampling."""
    from matplotlib.path import Path as MplPath
    poly = MplPath(boundary_np)
    rng = np.random.default_rng(seed)
    lo, hi = boundary_np.min(axis=0), boundary_np.max(axis=0)
    pts = []
    while len(pts) < N_TARGET:
        cand = rng.uniform(lo, hi, size=(N_TARGET * 3, 2))
        pts.extend(cand[poly.contains_points(cand)].tolist())
    pts = np.array(pts[:N_TARGET])
    return jnp.asarray(pts[:, 0]), jnp.asarray(pts[:, 1])


def solve(case, aep_fn, x0, y0, schedule_apply, total_iter, lr_init):
    """One constrained solve: 3D spacing plus the convex design domain."""
    return scheduled_sgd_solve(
        lambda x, y: -aep_fn(x, y), x0, y0, case["boundary"],
        MIN_SPACING_D * D, schedule_apply, total_iter, lr_init,
        convex_boundary=True)


def spacing_report(x, y):
    """(closest pair in D, number of pairs violating the constraint)."""
    x = np.asarray(x); y = np.asarray(y)
    d = np.sqrt(np.where(np.eye(len(x)),
                         np.inf,
                         (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2))
    iu = np.triu_indices(len(x), 1)
    return float(d.min() / D), int((d[iu] < MIN_SPACING_D * D).sum())
