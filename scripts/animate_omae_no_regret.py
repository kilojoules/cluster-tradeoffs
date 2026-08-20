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
    # The tender zones are stored clockwise and are not all convex, but the
    # solver's boundary penalty takes the convex half-plane path and assumes CCW
    # winding - fed a CW polygon it reports every turbine as outside. Take the
    # convex hull (whose 2-D vertices are CCW), matching how the paper's runner
    # prepares the same zone in run_regret_cross_section.py.
    from scipy.spatial import ConvexHull
    tgt_poly = tgt_poly[ConvexHull(tgt_poly).vertices]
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


def sgd_trajectory(aep_fn, x0, y0, boundary, min_spacing, n_iter, lr,
                   record_every=1):
    """Run the paper's own solver one step at a time, recording the layout.

    ``topfarm_sgd_solve`` hides its iterations inside a ``lax.while_loop`` and
    returns only the converged layout, but the animation needs the path. This
    drives the same ``_sgd_step`` with the same state and settings, so the
    trajectory is the one the study's optimiser actually walks.
    """
    from dataclasses import replace as dc_replace

    from pixwake.optim.sgd import (
        SGDSettings, _compute_mid_bisection, _init_sgd_state, _sgd_step,
        boundary_penalty, spacing_penalty,
    )

    settings = SGDSettings(learning_rate=lr, max_iter=n_iter,
                           additional_constant_lr_iterations=0, tol=0.0)
    settings = dc_replace(settings, mid=_compute_mid_bisection(
        learning_rate=settings.learning_rate,
        gamma_min=settings.gamma_min_factor,
        max_iter=settings.max_iter,
        lower=settings.bisect_lower, upper=settings.bisect_upper))

    bnd = jnp.asarray(boundary)
    rho = settings.ks_rho

    def neg_aep(x, y):
        return -aep_fn(x, y)

    def penalty(x, y):
        return (settings.boundary_weight * boundary_penalty(x, y, bnd, rho)
                + settings.spacing_weight * spacing_penalty(x, y, min_spacing, rho))

    grad_obj = jax.jit(jax.grad(neg_aep, argnums=(0, 1)))
    grad_con = jax.jit(jax.grad(penalty, argnums=(0, 1)))
    step = jax.jit(partial(_sgd_step, settings=settings))

    x, y = jnp.asarray(x0), jnp.asarray(y0)

    # A polygon wound the wrong way makes every turbine read as out of bounds,
    # which the optimiser "fixes" by collapsing the layout onto a point. Catch
    # that here rather than in the animation.
    pen0 = float(boundary_penalty(x, y, bnd, rho))
    if pen0 > 1.0:
        raise ValueError(
            f"initial layout scores boundary penalty {pen0:.3g} but was built "
            "inside the polygon - check the boundary winding is CCW")

    gx, gy = grad_obj(x, y)
    state = _init_sgd_state(x, y, gx, gy, settings)

    frames = [(np.array(x), np.array(y))]
    for t in range(1, n_iter + 1):
        gox, goy = grad_obj(x, y)
        gcx, gcy = grad_con(x, y)
        x, y, state = step(x, y, state, gox, goy, gcx, gcy)
        if t % record_every == 0 or t == n_iter:
            frames.append((np.array(x), np.array(y)))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--n-target", type=int, default=66)
    ap.add_argument("--lr", type=float, default=50.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--fm-res", type=int, default=0,
                    help="wake-field backdrop resolution per axis; 0 disables. "
                         "Needs >=400 to resolve individual wakes over this "
                         "140 km domain - below that they alias into stripes, "
                         "and each frame costs ~14 s to compute.")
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
    # the blind layout scored in the world it was designed for: no neighbours.
    # The gap to score_b is the wake loss the neighbours impose no matter what.
    alone_b = np.array([float(aep_alone(jnp.asarray(a), jnp.asarray(b))) for a, b in blind])
    wake_loss = alone_b - score_b
    regret = score_i - score_b
    print(f"final: blind {score_b[-1]:.1f} GWh   informed {score_i[-1]:.1f} GWh")
    print(f"  neighbour wake loss {wake_loss[-1]:.1f} GWh "
          f"({100*wake_loss[-1]/alone_b[-1]:.2f}% of stand-alone AEP)")
    print(f"  design regret       {regret[-1]:+.1f} GWh "
          f"({100*regret[-1]/score_i[-1]:+.3f}% of AEP, "
          f"{100*regret[-1]/wake_loss[-1]:.1f}% of the loss)")
    shift = np.hypot(blind[-1][0] - informed[-1][0], blind[-1][1] - informed[-1][1])
    print(f"  layouts differ by {shift.mean()/D:.1f}D mean, {shift.max()/D:.1f}D max")

    # Wake field for the single heaviest sector of the DEI rose, recomputed as
    # the informed layout moves. It is a backdrop, not part of the objective -
    # the AEP numbers above are the full 24-sector rose.
    fields = None
    if args.fm_res > 0:
        j = int(np.argmax(np.array(weights)))
        fm_wd, fm_ws = float(np.array(wd)[j]), float(np.array(ws)[j])
        gx = jnp.linspace(float(min(nbr[:, 0].min(), tgt_poly[:, 0].min())),
                          float(max(nbr[:, 0].max(), tgt_poly[:, 0].max())), args.fm_res)
        gy = jnp.linspace(float(min(nbr[:, 1].min(), tgt_poly[:, 1].min())),
                          float(max(nbr[:, 1].max(), tgt_poly[:, 1].max())), args.fm_res)
        GX, GY = jnp.meshgrid(gx, gy)
        print(f"computing {n_f} wake fields at {fm_wd:.0f} deg, {fm_ws:.1f} m/s "
              f"({args.fm_res}x{args.fm_res})...")
        fields = []
        for a, b in informed:
            u, _ = sim.flow_map(jnp.concatenate([jnp.asarray(a), nx]),
                                jnp.concatenate([jnp.asarray(b), ny]),
                                GX.ravel(), GY.ravel(),
                                ws=fm_ws, wd=fm_wd, ti=TI)
            fields.append(np.array(u).reshape(args.fm_res, args.fm_res))
        fm_lo = float(min(f.min() for f in fields))

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1],
                          height_ratios=[1.15, 1, 1], wspace=0.2, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    axz = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1])
    ax_r = fig.add_subplot(gs[2, 1])

    mesh = None
    if fields is not None:
        mesh = ax.pcolormesh(np.array(GX) / 1000, np.array(GY) / 1000, fields[0],
                             cmap="bone", vmin=fm_lo, vmax=fm_ws,
                             shading="auto", zorder=0)
        cb = fig.colorbar(mesh, ax=ax, orientation="horizontal",
                          fraction=0.035, pad=0.09)
        cb.set_label(f"wind speed (m/s), {fm_wd:.0f}$\\degree$ sector", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    face = "none" if fields is not None else "0.85"
    for p in other_polys:
        ax.add_patch(MplPolygon(p / 1000, closed=True, facecolor=face,
                                edgecolor="0.55", lw=0.8, zorder=1))
    # free stream renders near-white under "bone", so keep the annotations dark
    ax.add_patch(MplPolygon(tgt_poly / 1000, closed=True, facecolor="none",
                            edgecolor="k", lw=1.8, zorder=4))
    ax.plot(nbr[:, 0] / 1000, nbr[:, 1] / 1000, ".",
            color="#F2C14E" if fields is not None else "0.45", ms=2.4,
            zorder=2, label="neighbouring farms (9)")
    if fields is not None:
        # arrow points downwind: meteorological wd is the direction wind comes FROM
        th = np.deg2rad(270.0 - fm_wd)
        ax.annotate("", xy=(0.30, 0.972), xytext=(0.30 - 0.11 * np.cos(th),
                    0.972 - 0.11 * np.sin(th)), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color="#1A1A1A", lw=2.2))
        ax.text(0.31, 0.952, f"wind {fm_wd:.0f}$\\degree$", transform=ax.transAxes,
                color="#1A1A1A", fontsize=9, va="top", fontweight="bold")

    # Both runs start from the same layout and are stepped in lockstep, so
    # turbine i in one is turbine i in the other - index pairing is exact here
    # and the links show how far knowing about the neighbours moved each machine.
    from matplotlib.collections import LineCollection
    links = LineCollection([], colors="0.35", linewidths=0.9, zorder=5)
    ax.add_collection(links)
    sc_b, = ax.plot([], [], "o", mfc=BLUE, mec="white", mew=0.6, ms=5.5,
                    zorder=6, label="designed blind")
    sc_i, = ax.plot([], [], "o", mfc="none", mec=RED, mew=1.6, ms=8,
                    zorder=7, label="designed informed")
    # At cluster scale the two designs sit on top of one another (they differ by
    # well under a rotor diameter), so this panel carries the actual comparison.
    axz.add_patch(MplPolygon(tgt_poly / 1000, closed=True, facecolor="white",
                             edgecolor="k", lw=1.4, zorder=1))
    linksz = LineCollection([], colors="0.35", linewidths=0.9, zorder=5)
    axz.add_collection(linksz)
    sc_bz, = axz.plot([], [], "o", mfc=BLUE, mec="white", mew=0.6, ms=4.5, zorder=6)
    sc_iz, = axz.plot([], [], "o", mfc="none", mec=RED, mew=1.4, ms=7, zorder=7)
    zm = 1.5
    axz.set_xlim(tgt_poly[:, 0].min() / 1000 - zm, tgt_poly[:, 0].max() / 1000 + zm)
    axz.set_ylim(tgt_poly[:, 1].min() / 1000 - zm, tgt_poly[:, 1].max() / 1000 + zm)
    axz.set_aspect("equal")
    axz.set_xticks([]); axz.set_yticks([])
    axz.set_facecolor("#F4F6F8")
    for s in axz.spines.values():
        s.set_edgecolor("0.4")
    axz.set_title("the two designs, up close", fontsize=10, pad=4)
    txt_z = axz.text(0.5, -0.055, "", transform=axz.transAxes, ha="center",
                     va="top", fontsize=8.5, color="0.25")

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

    # The point of the animation lives in this panel: the neighbours take a
    # large bite out of AEP, and designing around them wins back almost none of
    # it. Drawn on one shared axis so the two bars are directly comparable.
    bars = ax_r.barh([1, 0], [0, 0], height=0.55,
                     color=["0.55", RED], edgecolor="k", lw=0.8)
    ax_r.set_yticks([1, 0])
    ax_r.set_yticklabels(["wake loss from\nneighbours",
                          "recovered by\ndesigning informed"], fontsize=9)
    ax_r.set_xlim(0, wake_loss.max() * 1.62)
    ax_r.set_xlabel("GWh / year")
    ax_r.grid(alpha=0.3, axis="x")
    ax_r.set_title("Unavoidable loss vs recoverable regret", fontsize=10)
    lbl = [ax_r.text(0, 1, "", va="center", fontsize=10, fontweight="bold"),
           ax_r.text(0, 0, "", va="center", fontsize=10, fontweight="bold")]

    fig.suptitle(
        f"Danish Energy Island: neighbours cost {100*wake_loss[-1]/alone_b[-1]:.1f}% of AEP, "
        f"designing for them wins back {100*regret[-1]/score_i[-1]:.1f}%",
        fontsize=14, fontweight="bold", y=0.975)

    pad = wake_loss.max() * 0.012

    def update(k):
        bx, by = blind[k]
        ix, iy = informed[k]
        sc_b.set_data(bx / 1000, by / 1000)
        sc_i.set_data(ix / 1000, iy / 1000)
        if mesh is not None:
            mesh.set_array(fields[k].ravel())
        segs = [[(a / 1000, b / 1000), (c / 1000, d / 1000)]
                for a, b, c, d in zip(bx, by, ix, iy)]
        links.set_segments(segs)
        linksz.set_segments(segs)
        sc_bz.set_data(bx / 1000, by / 1000)
        sc_iz.set_data(ix / 1000, iy / 1000)
        sep = np.hypot(bx - ix, by - iy)
        txt_z.set_text(f"mean separation {sep.mean()/D:.2f}D, "
                       f"max {sep.max()/D:.2f}D")
        ttl.set_text(f"step {it[k]:4d}   —   two designs of the same farm")
        pb.set_data([it[k]], [score_b[k]])
        pi.set_data([it[k]], [score_i[k]])
        for bar, val in zip(bars, (wake_loss[k], max(regret[k], 0.0))):
            bar.set_width(val)
        lbl[0].set_position((wake_loss[k] + pad, 1))
        lbl[0].set_text(f"{wake_loss[k]:.0f} GWh  "
                        f"({100*wake_loss[k]/alone_b[k]:.1f}%)")
        lbl[1].set_position((max(regret[k], 0.0) + pad, 0))
        lbl[1].set_text(f"{regret[k]:.0f} GWh  "
                        f"({100*regret[k]/score_i[k]:.2f}%)")
        return (sc_b, sc_i, links, sc_bz, sc_iz, linksz, txt_z, pb, pi, ttl,
                *bars, *lbl)

    print("rendering...")
    # hold the converged state so the final numbers stay readable on screen
    seq = list(range(n_f)) + [n_f - 1] * (3 * args.fps)
    anim = animation.FuncAnimation(fig, update, frames=seq,
                                   interval=1000 / args.fps, blit=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out), writer=animation.FFMpegWriter(fps=args.fps, bitrate=3200))
    update(n_f - 1)
    fig.savefig(str(out.with_suffix(".png")), dpi=170, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
