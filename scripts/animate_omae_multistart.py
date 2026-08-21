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

BOUNDARY = np.array([
    706694.3923283464, 6224158.532895836,
    703972.0844905999, 6226906.597455995,
    702624.6334635273, 6253853.5386425415,
    712771.6248419734, 6257704.934445341,
    715639.3355871611, 6260664.6846508905,
    721593.2420745814, 6257906.998015941,
]).reshape((-1, 2))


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

    print(f"A={args.A}: {n} layouts")
    print(f"  final liberal champion  : seed {recs[best_lib_i[-1]]['seed']} "
          f"({recs[best_lib_i[-1]]['strategy']}) absent {absent[best_lib_i[-1]]:.1f}")
    print(f"  final conservative champ: seed {recs[best_con_i[-1]]['seed']} "
          f"({recs[best_con_i[-1]]['strategy']}) present {present[best_con_i[-1]]:.1f}")
    print(f"  final regret {regret[-1]:.2f} GWh; "
          f"same layout wins both: {best_lib_i[-1] == best_con_i[-1]}")

    nx, ny = load_neighbors()
    poly = np.vstack([BOUNDARY, BOUNDARY[:1]])

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.25, 1],
                          wspace=0.22, hspace=0.34)
    ax_m = fig.add_subplot(gs[:, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[1, 1])

    # ---- map ----
    ax_m.plot(poly[:, 0] / 1e3, poly[:, 1] / 1e3, "k-", lw=1.6, zorder=3)
    ax_m.fill(poly[:, 0] / 1e3, poly[:, 1] / 1e3, color="0.5", alpha=0.05, zorder=1)
    ax_m.plot(nx / 1e3, ny / 1e3, "^", color=GREY, ms=3, alpha=0.55, zorder=2,
              label="neighbouring farms (9)")
    cur, = ax_m.plot([], [], "o", mfc="none", mec="0.35", mew=0.7, ms=3.5,
                     zorder=4, label="this start")
    champ, = ax_m.plot([], [], "o", mfc=BLUE, mec="k", mew=0.25, ms=2.6,
                       zorder=6, label="best so far")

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
    ax_m.add_collection(rings)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("easting (km)")
    ax_m.set_ylabel("northing (km)")
    ax_m.grid(alpha=0.2)
    # Frame the target farm: the spacing circles are 720 m across and would be
    # sub-pixel at the 80 km scale of the whole cluster. Neighbouring farms
    # still show around the edges for context.
    mg = 2.0
    ax_m.set_xlim(BOUNDARY[:, 0].min() / 1e3 - mg, BOUNDARY[:, 0].max() / 1e3 + mg)
    ax_m.set_ylim(BOUNDARY[:, 1].min() / 1e3 - mg, BOUNDARY[:, 1].max() / 1e3 + mg)
    ax_m.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ttl_m = ax_m.set_title("", fontsize=11, fontweight="bold")
    txt_m = ax_m.text(0.015, 0.985, "", transform=ax_m.transAxes, ha="left",
                      va="top", fontsize=8.5, color="0.2", zorder=8,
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
    pt_win, = ax_p.plot([], [], "*", color=BLUE, ms=20, mec="k", mew=0.5, zorder=5)
    ax_p.set_xlabel("AEP without neighbours (GWh)")
    ax_p.set_ylabel("AEP with neighbours (GWh)")
    ax_p.grid(alpha=0.3)
    ax_p.set_title("Every start, both evaluations", fontsize=10)
    ax_p.legend(handles=[
        Line2D([], [], marker="o", lw=0, color=BLUE, ms=6, alpha=0.6,
               label="designed blind"),
        Line2D([], [], marker="o", lw=0, color=RED, ms=6, alpha=0.6,
               label="designed informed")],
        fontsize=8, loc="lower left", framealpha=0.9)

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
    ax_r.grid(alpha=0.3)
    ax_r.legend(handles=[l1, l2], fontsize=8, loc="lower left")
    txt_r = ax_r.text(0.98, 0.06, "", transform=ax_r.transAxes, va="bottom",
                      ha="right", fontsize=10, fontweight="bold", zorder=6,
                      bbox=dict(fc="white", ec="0.7", alpha=0.9, pad=2.5))

    sub = "" if args.stride == 1 else f" (every {args.stride}th shown)"
    # "one winner" is the OMAE outcome, not a given - say what actually happened
    tail = ("one winner" if best_lib_i[-1] == best_con_i[-1]
            else f"regret {regret[-1]:.1f} GWh")
    fig.suptitle(f"Danish Energy Island, A = {args.A}: "
                 f"{n} starts{sub}, {tail}",
                 fontsize=14, fontweight="bold", y=0.985)
    if args.subtitle:
        fig.text(0.5, 0.947, args.subtitle, ha="center", fontsize=9.5,
                 style="italic", color="0.3")

    def update(k):
        r = recs[k]
        w = recs[best_lib_i[k]]
        cur.set_data(r["x"] / 1e3, r["y"] / 1e3)
        champ.set_data(w["x"] / 1e3, w["y"] / 1e3)
        rings.set_offsets(np.column_stack([w["x"] / 1e3, w["y"] / 1e3]))
        dm = np.sqrt(np.where(np.eye(len(w["x"])), np.inf,
                              (w["x"][:, None] - w["x"][None, :]) ** 2
                              + (w["y"][:, None] - w["y"][None, :]) ** 2))
        viol = dm.min(axis=1) < args.spacing_D * 240.0
        rings.set_edgecolors(np.where(viol, RED, BLUE))
        new = " NEW BEST" if (k > 0 and best_lib_i[k] != best_lib_i[k - 1]) else ""
        ttl_m.set_text(f"start {k+1}/{n}   seed {r['seed']}   "
                       f"{r['strategy']}{new}")
        n_bad = int((np.triu(dm, 1)[np.triu(np.ones_like(dm), 1) > 0]
                     < args.spacing_D * 240.0).sum())
        txt_m.set_text(
            f"circles = {args.spacing_D:.0f}D minimum spacing (paper Eq. 9)\n"
            f"closest pair {dm.min()/240.0:.2f}D — "
            f"{n_bad} violating pair{'' if n_bad == 1 else 's'}")
        sc_seen.set_offsets(np.column_stack([absent[:k+1], present[:k+1]]))
        sc_seen.set_color(list(pt_colors[:k+1]))
        pt_cur.set_data([absent[k]], [present[k]])
        pt_win.set_data([absent[best_lib_i[k]]], [present[best_lib_i[k]]])
        mk_l.set_data([k + 1], [absent[best_lib_i[k]]])
        mk_c.set_data([k + 1], [present[best_con_i[k]]])
        txt_r.set_text(f"regret so far: {regret[k]:.2f} GWh")
        return (cur, champ, rings, ttl_m, txt_m, sc_seen, pt_cur, pt_win,
                mk_l, mk_c, txt_r)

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
