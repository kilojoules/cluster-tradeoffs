"""Animation: 400 random starts converging on a single dominant layout.

Flashes through every optimized layout in seed order, the way the multistart
actually ran, and tracks the running best under each objective:

  blue   best liberal      = max AEP with no neighbours   (argmax aep_absent)
  red    best conservative = max AEP with neighbours      (argmax aep_present)

Regret is the pooled quantity from the OMAE paper: both champions are scored
with neighbours present, ignoring which optimizer produced which layout. It is
>= 0 by construction, and it lands on zero here because a single layout wins
both objectives.

    pixi run python scripts/animate_omae_multistart.py --A 0.04

Outputs paper_v3/figures/omae_multistart_A<A>.mp4 (and a .png of the last frame).
"""

import argparse
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.lines import Line2D

print = partial(print, flush=True)

NEIGHBOR_FILE = Path("re_precomputed_layouts.h5")
BLUE, RED, GREY = "#2E6FB7", "#C8382E", "#9AA3AB"
ORANGE_HEX = "#E8871A"

_RAW_ZONE = np.array([
    706694.3923283464, 6224158.532895836,
    703972.0844905999, 6226906.597455995,
    702624.6334635273, 6253853.5386425415,
    712771.6248419734, 6257704.934445341,
    715639.3355871611, 6260664.6846508905,
    721593.2420745814, 6257906.998015941,
]).reshape((-1, 2))


def design_domain(hull: bool):
    """Polygon the layouts were actually optimized inside.

    The spacing-enforced rerun uses the convex hull of the tender zone, because
    the solver's boundary penalty needs a convex polygon. Drawing the raw
    hexagon underneath those layouts makes ~6% of turbines look out of bounds
    when they are in the hull's extra sliver, so the figure must show whichever
    polygon the run was constrained by.
    """
    if not hull:
        return _RAW_ZONE
    from scipy.spatial import ConvexHull
    return _RAW_ZONE[ConvexHull(_RAW_ZONE).vertices]


BOUNDARY = _RAW_ZONE


def load_neighbors():
    xs, ys = [], []
    with h5py.File(NEIGHBOR_FILE, "r") as f:
        for i in range(1, 10):
            key = f"farm{i}_t5_s0"
            if key in f:
                lay = f[key]["layout"][:]
                xs.append(lay[0])
                ys.append(lay[1])
    return np.concatenate(xs), np.concatenate(ys)


def load_run(path):
    """Every layout in the order the multistart produced them (by seed)."""
    recs = []
    n_bad = 0
    with h5py.File(path, "r") as f:
        for k in f:
            if not k.startswith("layout_"):
                continue
            try:
                g = f[k]
                recs.append(dict(
                    strategy=str(g.attrs["strategy"]),
                    seed=int(g.attrs["seed"]),
                    absent=float(g.attrs["aep_absent"]),
                    present=float(g.attrs["aep_present"]),
                    x=np.array(g["x"][:]), y=np.array(g["y"][:]),
                ))
            except Exception:
                # a couple of groups in the A=0.08 file have unreadable headers
                n_bad += 1
    if n_bad:
        print(f"skipped {n_bad} unreadable layout group(s)")
    recs.sort(key=lambda r: (r["seed"], r["strategy"] != "liberal"))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", default="0.04")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--stride", type=int, default=1,
                    help="draw every Nth layout (2 halves the runtime)")
    ap.add_argument("--spacing-D", type=float, default=3.0,
                    help="minimum spacing in rotor diameters, drawn as a dashed "
                         "circle of radius spacing/2 per turbine (tangent circles "
                         "= exactly at the spacing). Defaults to the 3D the OMAE "
                         "paper states in Eq. 9; the runs did not enforce it, so "
                         "overlapping (red) circles are constraint violations.")
    ap.add_argument("--pool", default=None,
                    help="merged layouts_combined.h5 to animate; defaults to the "
                         "original OMAE pool for this A")
    ap.add_argument("--hull-boundary", action="store_true",
                    help="draw the convex hull of the tender zone - the domain "
                         "the spacing-enforced rerun optimized inside. Without "
                         "this the raw hexagon is drawn, which is right for the "
                         "original OMAE pool.")
    ap.add_argument("--show-rings", action="store_true",
                    help="draw the spacing circles on the running champion; off "
                         "by default because every layout here is feasible and "
                         "66 dashed circles bury the layouts underneath")
    ap.add_argument("--subtitle", default=None,
                    help="line under the title, e.g. which AEP metric applies")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    recs = load_run(Path(args.pool or f"analysis/dei_A{args.A}/layouts_combined.h5"))
    recs = recs[::args.stride]
    n = len(recs)
    absent = np.array([r["absent"] for r in recs])
    present = np.array([r["present"] for r in recs])

    # running champions under each objective, over the pooled sequence
    best_lib_i = np.zeros(n, int)
    best_con_i = np.zeros(n, int)
    bl = bc = 0
    for k in range(n):
        if absent[k] > absent[bl]:
            bl = k
        if present[k] > present[bc]:
            bc = k
        best_lib_i[k], best_con_i[k] = bl, bc
    # both champions scored with neighbours present
    regret = present[best_con_i] - present[best_lib_i]
    # expressed against the best achievable AEP with no neighbours, so the
    # number reads as "this much of the stand-alone resource is recoverable by
    # designing for the neighbours"
    regret_pct = 100.0 * regret / absent[best_lib_i]

    print(f"A={args.A}: {n} layouts")
    print(f"  final liberal champion  : seed {recs[best_lib_i[-1]]['seed']} "
          f"({recs[best_lib_i[-1]]['strategy']}) absent {absent[best_lib_i[-1]]:.1f}")
    print(f"  final conservative champ: seed {recs[best_con_i[-1]]['seed']} "
          f"({recs[best_con_i[-1]]['strategy']}) present {present[best_con_i[-1]]:.1f}")
    print(f"  final regret {regret_pct[-1]:.3f}% of stand-alone AEP "
          f"({regret[-1]:.2f} GWh); "
          f"same layout wins both: {best_lib_i[-1] == best_con_i[-1]}")

    nx, ny = load_neighbors()
    bnd = design_domain(args.hull_boundary)
    poly = np.vstack([bnd, bnd[:1]])

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.25, 1],
                          wspace=0.22, hspace=0.30,
                          left=0.055, right=0.95, top=0.955, bottom=0.075)
    ax_m = fig.add_subplot(gs[:, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[1, 1])

    # ---- map ----
    ax_m.plot(poly[:, 0] / 1e3, poly[:, 1] / 1e3, "k-", lw=1.6, zorder=3)
    ax_m.fill(poly[:, 0] / 1e3, poly[:, 1] / 1e3, color="0.5", alpha=0.05, zorder=1)
    ax_m.plot(nx / 1e3, ny / 1e3, "^", color=GREY, ms=3, alpha=0.55, zorder=2,
              label="neighbouring farms (9)")
    # The sequence alternates liberal and conservative layouts, so the current
    # start is drawn in its own strategy colour - otherwise there is no way to
    # tell which objective the flashing layout was optimized for. Both running
    # champions are shown, matching the two stars in the scatter.
    cur, = ax_m.plot([], [], "o", mfc="none", mec=BLUE, mew=0.8, ms=3.6,
                     alpha=0.42, zorder=4)
    champ, = ax_m.plot([], [], "o", mfc=BLUE, mec="k", mew=0.4, ms=5.2,
                       zorder=7, label="best blind (deployed)")
    champ_c, = ax_m.plot([], [], "s", mfc=ORANGE_HEX, mec="k", mew=0.4, ms=5.0,
                         zorder=6, label="best informed (deployed)")

    # Dashed circles of radius spacing/2: two turbines meet the reference
    # spacing exactly when their circles are tangent, so any overlap is a
    # violation. This study optimised AEP with only a polygon projection - no
    # spacing constraint - so the circles are a yardstick, not a constraint.
    from matplotlib.collections import EllipseCollection
    D_km = 240.0 / 1e3
    circ_d = args.spacing_D * D_km          # circle diameter = spacing
    rings = EllipseCollection(
        widths=circ_d, heights=circ_d, angles=0.0, units="xy",
        offsets=np.empty((0, 2)), offset_transform=ax_m.transData,
        facecolors="none", edgecolors=BLUE, linewidths=0.6,
        linestyles=(0, (3, 2)), alpha=0.55, zorder=5)
    if args.show_rings:
        ax_m.add_collection(rings)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("easting (km)")
    ax_m.set_ylabel("northing (km)")
    ax_m.grid(alpha=0.2)
    # Frame the target farm: the spacing circles are 720 m across and would be
    # sub-pixel at the 80 km scale of the whole cluster. Neighbouring farms
    # still show around the edges for context.
    mg = 2.0
    ax_m.set_xlim(bnd[:, 0].min() / 1e3 - mg, bnd[:, 0].max() / 1e3 + mg)
    ax_m.set_ylim(bnd[:, 1].min() / 1e3 - mg, bnd[:, 1].max() / 1e3 + mg)
    ax_m.legend(handles=[
        Line2D([], [], marker="^", lw=0, color=GREY, ms=5,
               label="neighbouring farms (9)"),
        Line2D([], [], marker="o", lw=0, mfc="none", mec="0.35", mew=0.9, ms=6,
               label="this start (colour = its objective)"),
        Line2D([], [], marker="o", lw=0, color=BLUE, ms=6, mec="k", mew=0.3,
               label="best blind (deployed)"),
        Line2D([], [], marker="s", lw=0, color=ORANGE_HEX, ms=6, mec="k", mew=0.3,
               label="best informed (deployed)")],
        loc="lower right", fontsize=7.5, framealpha=0.92)
    ax_m.set_title("Target farm: the two layouts you would deploy",
                   fontsize=11, fontweight="bold")
    txt_m = ax_m.text(0.015, 0.985, "", transform=ax_m.transAxes, ha="left",
                      va="top", fontsize=8.5, color="0.2", zorder=8,
                      family="monospace",
                      bbox=dict(fc="white", ec="0.75", alpha=0.92, pad=3))

    # ---- Pareto scatter ----
    # Colour by which optimizer produced the layout. Regret pooling stays
    # strategy-blind; this only shows whether the two populations separate,
    # which is the visual signature of a real design tradeoff.
    is_lib = np.array([r["strategy"] == "liberal" for r in recs])
    ax_p.scatter(absent[is_lib], present[is_lib], s=7, c=BLUE, alpha=0.13, zorder=1)
    ax_p.scatter(absent[~is_lib], present[~is_lib], s=7, c=RED, alpha=0.13, zorder=1)
    pt_colors = np.where(is_lib, BLUE, RED)
    sc_seen = ax_p.scatter([], [], s=12, c=[], zorder=2)
    pt_cur, = ax_p.plot([], [], "o", mfc="none", mec="k", mew=1.4, ms=9, zorder=4)
    # the two layouts a developer would actually deploy: best under each
    # objective. Orange rather than red so the champion is not confused with the
    # red cloud of conservative-optimized starts behind it.
    pt_win, = ax_p.plot([], [], "*", color=BLUE, ms=22, mec="k", mew=0.6, zorder=6,
                        label="deploy if designed blind")
    pt_win_c, = ax_p.plot([], [], "*", color=ORANGE_HEX, ms=22, mec="k", mew=0.6,
                          zorder=6, label="deploy if designed informed")
    ax_p.set_xlabel("AEP without neighbours (GWh)")
    ax_p.set_ylabel("AEP with neighbours (GWh)")
    ax_p.grid(alpha=0.3)
    ax_p.set_title("Every start, both evaluations", fontsize=10)
    ax_p.legend(handles=[
        Line2D([], [], marker="o", lw=0, color=BLUE, ms=6, alpha=0.6,
               label="designed blind"),
        Line2D([], [], marker="o", lw=0, color=RED, ms=6, alpha=0.6,
               label="designed informed"),
        Line2D([], [], marker="*", lw=0, color=BLUE, ms=13, mec="k", mew=0.5,
               label="best blind (deployed)"),
        Line2D([], [], marker="*", lw=0, color=ORANGE_HEX, ms=13, mec="k",
               mew=0.5, label="best informed (deployed)")],
        fontsize=7.5, loc="lower left", framealpha=0.9)

    # ---- running champions ----
    # The two objectives sit ~420 GWh apart, so a shared axis would flatten both
    # staircases into parallel lines. Give each its own scale.
    k_ax = np.arange(1, n + 1)
    ax_r2 = ax_r.twinx()
    l1, = ax_r.plot(k_ax, absent[best_lib_i], color=BLUE, lw=1.8,
                    label="best without neighbours")
    l2, = ax_r2.plot(k_ax, present[best_con_i], color=RED, lw=1.8,
                     label="best with neighbours")
    mk_l, = ax_r.plot([], [], "o", color=BLUE, ms=6)
    mk_c, = ax_r2.plot([], [], "o", color=RED, ms=6)
    ax_r.set_xlabel("optimization start")
    ax_r.set_ylabel("best without neighbours (GWh)", color=BLUE, fontsize=9)
    ax_r2.set_ylabel("best with neighbours (GWh)", color=RED, fontsize=9)
    ax_r.tick_params(axis="y", labelcolor=BLUE, labelsize=8)
    ax_r2.tick_params(axis="y", labelcolor=RED, labelsize=8)

    # Give both axes the same span in GWh, each centred on its own series. The
    # two objectives sit ~800 GWh apart so they cannot share one range, but
    # letting them autoscale independently means a 10 GWh step draws taller on
    # whichever axis happens to be zoomed in - here the red span was 180 GWh
    # against blue's 50, making the conservative staircase look 3.5x steeper
    # than it is. Equal spans make the two curves directly comparable.
    ya, yb = absent[best_lib_i], present[best_con_i]
    span = max(ya.max() - ya.min(), yb.max() - yb.min())
    span = max(span, 1e-6) * 1.30
    for axis, ys in ((ax_r, ya), (ax_r2, yb)):
        mid = 0.5 * (ys.max() + ys.min())
        axis.set_ylim(mid - span / 2, mid + span / 2)
    ax_r.grid(alpha=0.3)
    ax_r.legend(handles=[l1, l2], fontsize=8, loc="lower left")
    txt_r = ax_r.text(0.98, 0.06, "", transform=ax_r.transAxes, va="bottom",
                      ha="right", fontsize=10, fontweight="bold", zorder=6,
                      bbox=dict(fc="white", ec="0.7", alpha=0.9, pad=2.5))

    def update(k):
        r = recs[k]
        w = recs[best_lib_i[k]]
        cur.set_data(r["x"] / 1e3, r["y"] / 1e3)
        cur.set_markeredgecolor(BLUE if r["strategy"] == "liberal" else RED)
        champ.set_data(w["x"] / 1e3, w["y"] / 1e3)
        wc = recs[best_con_i[k]]
        champ_c.set_data(wc["x"] / 1e3, wc["y"] / 1e3)
        rings.set_offsets(np.column_stack([w["x"] / 1e3, w["y"] / 1e3]))
        dm = np.sqrt(np.where(np.eye(len(w["x"])), np.inf,
                              (w["x"][:, None] - w["x"][None, :]) ** 2
                              + (w["y"][:, None] - w["y"][None, :]) ** 2))
        viol = dm.min(axis=1) < args.spacing_D * 240.0
        rings.set_edgecolors(np.where(viol, RED, BLUE))
        # Fixed-width digits only, and no words that appear and vanish: the
        # title used to rewrite itself 25 times a second, which flickers badly.
        pass  # counter folded into the status box below
        n_bad = int((np.triu(dm, 1)[np.triu(np.ones_like(dm), 1) > 0]
                     < args.spacing_D * 240.0).sum())
        txt_m.set_text(
            f"start {k+1:>4d} / {n}   {r['strategy']:<12s}\n"
            f"closest pair {dm.min()/240.0:5.2f}D\n"
            f"violations  {n_bad:2d}  (limit {args.spacing_D:.0f}D)")
        sc_seen.set_offsets(np.column_stack([absent[:k+1], present[:k+1]]))
        sc_seen.set_color(list(pt_colors[:k+1]))
        pt_cur.set_data([absent[k]], [present[k]])
        pt_win.set_data([absent[best_lib_i[k]]], [present[best_lib_i[k]]])
        pt_win_c.set_data([absent[best_con_i[k]]], [present[best_con_i[k]]])
        mk_l.set_data([k + 1], [absent[best_lib_i[k]]])
        mk_c.set_data([k + 1], [present[best_con_i[k]]])
        txt_r.set_text(f"regret so far: {regret_pct[k]:.2f}%"
                       f"  ({regret[k]:.0f} GWh)")
        return (cur, champ, champ_c, rings, txt_m, sc_seen, pt_cur, pt_win,
                pt_win_c, mk_l, mk_c, txt_r)

    out = Path(args.out or f"paper_v3/figures/omae_multistart_A{args.A}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    seq = list(range(n)) + [n - 1] * (3 * args.fps)
    print(f"rendering {len(seq)} frames...")
    anim = animation.FuncAnimation(fig, update, frames=seq,
                                   interval=1000 / args.fps, blit=False)
    anim.save(str(out), writer=animation.FFMpegWriter(fps=args.fps, bitrate=3600))
    update(n - 1)
    fig.savefig(str(out.with_suffix(".png")), dpi=165, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
