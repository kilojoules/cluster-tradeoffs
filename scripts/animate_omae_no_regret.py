"""Animation: the Danish Energy Island cluster yields no design regret.

Two layouts of the SAME target farm are optimised simultaneously and drawn on
top of one another:

  blue  "designed blind"    - optimised as if no neighbours will ever be built
  red   "designed informed" - optimised with all 9 neighbouring farms present

They start from the same layout and visibly diverge into different
arrangements. Both are then scored with the neighbours present. The point of
the animation is that the two counters land on the same number: knowing about
the neighbours in advance bought nothing at this site.

Geometry is real: the 10 Danish Energy Island tender zones and the neighbouring
farms' smart-start layouts, taken from the OMAE study's data.

    pixi run python scripts/animate_omae_no_regret.py --frames 120 --iters 600

Outputs paper_v3/figures/omae_no_regret.mp4 (and a .png of the final frame).
"""

import jax
jax.config.update("jax_enable_x64", True)

import argparse
import json
from functools import partial
from pathlib import Path

import h5py
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_regret_cross_section as cs

from pixwake import WakeSimulation
from pixwake.deficit.gaussian import TurboGaussianDeficit
from pixwake.superposition import SquaredSum

print = partial(print, flush=True)

D = 240.0
OOD = Path("/Users/julianquick/Out-Of-Distribution-Surrogate-Modeling-of-Neighboring-Wind-Farms")
BOUNDS = Path("analysis/dei_cluster_boundaries.json")
TARGET_NAME = "dk0w_tender_3"      # the farm paper_v3 also uses as its target
FIGDIR = Path("paper_v3/figures")

BLUE, RED = "#2E6FB7", "#C8382E"


def load_cluster():
    """Real tender-zone polygons plus the neighbours' smart-start layouts."""
    zones = json.load(open(BOUNDS))
    target = next(z for z in zones if z["name"] == TARGET_NAME)
    others = [z for z in zones if z["name"] != TARGET_NAME]

    tgt_poly = np.column_stack([target["x"], target["y"]])
    cx, cy = tgt_poly[:, 0].mean(), tgt_poly[:, 1].mean()

    # neighbour turbines: seed 0, turbine type 0, farms 1..9 of all_layouts.h5
    nbr_xy = []
    with h5py.File(OOD / "all_layouts.h5", "r") as f:
        for i in range(1, 10):
            lay = np.array(f[f"farm{i}_t0_s0"]["layout"])   # (2, n)
            nbr_xy.append(lay.T)
    nbr = np.vstack(nbr_xy)

    other_polys = [np.column_stack([z["x"], z["y"]]) for z in others]
    # recentre everything on the target so the sim works in local coordinates
    tgt_poly -= [cx, cy]
    nbr -= [cx, cy]
    other_polys = [p - [cx, cy] for p in other_polys]
    return tgt_poly, nbr, other_polys


def sgd_trajectory(objective, x0, y0, boundary, min_spacing, n_iter, lr,
                   alpha=1.0, record_every=1):
    """Plain penalised ADAM, recording the layout at every step.

    Deliberately simple and self-contained: the production solver returns only
    the final layout, and here we want the path.
    """
    from pixwake.optim.boundary import containment_penalty

    bnd = jnp.asarray(boundary)

    def penalised(x, y):
        aep = -objective(x, y)
        pen_b = containment_penalty(x, y, bnd)
        d2 = ((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2)
        d2 = d2 + jnp.eye(len(x)) * 1e12
        viol = jnp.maximum(0.0, min_spacing ** 2 - d2)
        pen_s = jnp.sum(viol) / (min_spacing ** 2)
        return -aep + alpha * (pen_b + pen_s)

    grad = jax.jit(jax.grad(penalised, argnums=(0, 1)))
    x, y = jnp.asarray(x0), jnp.asarray(y0)
    mx = my = vx = vy = jnp.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8
    frames = []
    for t in range(1, n_iter + 1):
        gx, gy = grad(x, y)
        mx = b1 * mx + (1 - b1) * gx
        my = b1 * my + (1 - b1) * gy
        vx = b2 * vx + (1 - b2) * gx ** 2
        vy = b2 * vy + (1 - b2) * gy ** 2
        mhx, mhy = mx / (1 - b1 ** t), my / (1 - b1 ** t)
        vhx, vhy = vx / (1 - b2 ** t), vy / (1 - b2 ** t)
        step = lr * (1.0 if t < n_iter * 0.6 else 0.25)
        x = x - step * mhx / (jnp.sqrt(vhx) + eps)
        y = y - step * mhy / (jnp.sqrt(vhy) + eps)
        if t % record_every == 0 or t == 1:
            frames.append((np.array(x), np.array(y)))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--n-target", type=int, default=66)
    ap.add_argument("--lr", type=float, default=40.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", type=str, default="paper_v3/figures/omae_no_regret.mp4")
    args = ap.parse_args()

    tgt_poly, nbr, other_polys = load_cluster()
    print(f"cluster: target {len(tgt_poly)}-vertex zone, "
          f"{len(nbr)} neighbour turbines across {len(other_polys)} farms")

    wd, ws, weights = cs.load_wind_data()
    turbine = cs.create_dei_turbine()
    sim = WakeSimulation(turbine, TurboGaussianDeficit(A=0.04, superposition=SquaredSum()))
    TI = 0.06
    nx, ny = jnp.asarray(nbr[:, 0]), jnp.asarray(nbr[:, 1])

    n_t = args.n_target
    init_x, init_y = cs.generate_target_grid(tgt_poly, n_t, spacing=4 * D)

    def aep_alone(x, y):
        return cs.compute_aep(sim, x, y, ws, wd, weights, TI)

    def aep_with(x, y):
        return cs.compute_aep(sim, x, y, ws, wd, weights, TI,
                              neighbor_x=nx, neighbor_y=ny)

    rec = max(1, args.iters // args.frames)
    print("optimising 'designed blind' (no neighbours in the objective)...")
    blind = sgd_trajectory(aep_alone, init_x, init_y, tgt_poly, 4 * D,
                           args.iters, args.lr, record_every=rec)
    print("optimising 'designed informed' (neighbours present)...")
    informed = sgd_trajectory(aep_with, init_x, init_y, tgt_poly, 4 * D,
                              args.iters, args.lr, record_every=rec)
    n_f = min(len(blind), len(informed))
    blind, informed = blind[:n_f], informed[:n_f]

    # score every recorded frame with the neighbours present - the only fair yardstick
    print(f"scoring {n_f} frames of each trajectory with neighbours present...")
    score_b = np.array([float(aep_with(jnp.asarray(a), jnp.asarray(b))) for a, b in blind])
    score_i = np.array([float(aep_with(jnp.asarray(a), jnp.asarray(b))) for a, b in informed])
    regret = score_i - score_b
    print(f"final: blind {score_b[-1]:.1f} GWh   informed {score_i[-1]:.1f} GWh   "
          f"regret {regret[-1]:+.2f} GWh ({100*regret[-1]/score_i[-1]:+.3f}% of AEP)")

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1, 1],
                          wspace=0.16, hspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    ax_a = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[1, 1])

    for p in other_polys:
        ax.add_patch(MplPolygon(p / 1000, closed=True, facecolor="0.85",
                                edgecolor="0.55", lw=0.8, zorder=1))
    ax.add_patch(MplPolygon(tgt_poly / 1000, closed=True, facecolor="none",
                            edgecolor="k", lw=1.8, zorder=4))
    ax.plot(nbr[:, 0] / 1000, nbr[:, 1] / 1000, ".", color="0.45", ms=2.2,
            zorder=2, label="neighbouring farms (9)")

    sc_b, = ax.plot([], [], "o", mfc="none", mec=BLUE, mew=1.5, ms=6,
                    zorder=6, label="designed blind")
    sc_i, = ax.plot([], [], "o", mfc="none", mec=RED, mew=1.5, ms=6,
                    zorder=6, label="designed informed")
    allx = np.concatenate([nbr[:, 0], tgt_poly[:, 0]]) / 1000
    ally = np.concatenate([nbr[:, 1], tgt_poly[:, 1]]) / 1000
    m = 4
    ax.set_xlim(allx.min() - m, allx.max() + m)
    ax.set_ylim(ally.min() - m, ally.max() + m)
    ax.set_aspect("equal")
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.93)
    ttl = ax.set_title("", fontsize=12, fontweight="bold")

    it = np.arange(n_f) * rec
    ax_a.plot(it, score_b, color=BLUE, lw=2, label="designed blind")
    ax_a.plot(it, score_i, color=RED, lw=2, label="designed informed")
    pb, = ax_a.plot([], [], "o", color=BLUE, ms=7)
    pi, = ax_a.plot([], [], "o", color=RED, ms=7)
    ax_a.set_ylabel("AEP with neighbours\npresent (GWh)")
    ax_a.grid(alpha=0.3)
    ax_a.legend(fontsize=8, loc="lower right")
    ax_a.set_title("Both scored the same way", fontsize=10)

    ax_r.axhline(0, color="k", lw=1)
    ax_r.plot(it, regret, color="0.25", lw=2)
    pr, = ax_r.plot([], [], "o", color="0.15", ms=7)
    ax_r.set_xlabel("optimisation step")
    ax_r.set_ylabel("design regret (GWh)")
    ax_r.grid(alpha=0.3)
    span = max(2.0, float(np.abs(regret).max()) * 1.6)
    ax_r.set_ylim(-span, span)
    txt = ax_r.text(0.5, 0.88, "", transform=ax_r.transAxes, ha="center",
                    fontsize=13, fontweight="bold")

    fig.suptitle("Danish Energy Island: designing blind costs nothing here",
                 fontsize=14.5, fontweight="bold", y=0.975)

    def update(k):
        bx, by = blind[k]
        ix, iy = informed[k]
        sc_b.set_data(bx / 1000, by / 1000)
        sc_i.set_data(ix / 1000, iy / 1000)
        ttl.set_text(f"step {it[k]:4d}   —   two designs of the same farm")
        pb.set_data([it[k]], [score_b[k]])
        pi.set_data([it[k]], [score_i[k]])
        pr.set_data([it[k]], [regret[k]])
        txt.set_text(f"regret {regret[k]:+.2f} GWh   "
                     f"({100*regret[k]/score_i[k]:+.3f}% of AEP)")
        return sc_b, sc_i, pb, pi, pr, ttl, txt

    print("rendering...")
    anim = animation.FuncAnimation(fig, update, frames=n_f, interval=1000 / args.fps,
                                   blit=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=animation.FFMpegWriter(fps=args.fps, bitrate=3200))
    update(n_f - 1)
    fig.savefig(str(out.with_suffix(".png")), dpi=170, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
