"""Animate the ring sweep: n identical-copy farms around the target.

Pure replay of analysis/ring_regret_*/ - the geometry is deterministic given the
recorded bearings and realized gaps, so nothing is simulated here. Each farm is
the liberal layout translated to its ring position.

The point the animation makes: from n=1 to n=4 the farms sit at the nominal
gap and regret climbs. At n=5 they no longer fit, the whole ring is pushed
outward by the inter-neighbour packing constraint, and regret drops - so the
falling limb is distance, not crowding.

    pixi run python scripts/animate_ring_regret.py --case a0.9_f1.0_d2

Outputs paper_v3/figures/ring_regret_<case>.mp4 (and a .png of the last frame).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import glob
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon as MplPolygon

import run_regret_cross_section as cs
import run_ring_regret as rr

D = cs.D
BLUE, RED, GREY = "#2E6FB7", "#C8382E", "#9AA3AB"


def load_case(base, case):
    """Merge the chunked job dirs for one case into a single ring list."""
    rings, head = {}, None
    for fp in sorted(glob.glob(f"{base}/{case}_n*/results.json")):
        d = json.load(open(fp))
        head = head or d
        for r in d["rings"]:
            rings[r["n_farms"]] = r
    if not rings:
        raise SystemExit(f"no results for {case} under {base}")
    return head, [rings[n] for n in sorted(rings)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="analysis/ring_regret_tp_funwake")
    ap.add_argument("--case", default="a0.9_f1.0_d2")
    ap.add_argument("--hold", type=float, default=1.6, help="seconds per n")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    head, rings = load_case(args.base, args.case)
    lib = np.column_stack([head["liberal_x"], head["liberal_y"]])
    poly = cs.boundary_np
    base_bearing = head["base_bearing_deg"]
    gap_m = head["nominal_gap_D"] * D
    min_nb = head["min_neighbor_gap_D"] * D

    ns = [r["n_farms"] for r in rings]
    reg = np.array([r["regret_pct"] for r in rings])
    mult = np.array([r["separation_multiplier"] for r in rings])
    print(f"{args.case}: n={ns}")
    print(f"  regret% {np.round(reg,2)}")
    print(f"  sep_mult {np.round(mult,2)}")

    # Reconstruct each ring's farm positions from the recorded parameters.
    layouts, displacements = [], []
    for r in rings:
        # Take the UNSCALED ring (min_neighbor_gap 0 => multiplier 1) and apply
        # the multiplier the run recorded. Re-deriving it here converged lower
        # than the run's bisection (n=8: 2.79 vs 2.93), which drew the farms
        # closer than they were simulated and made them overlap.
        _, offs, dirs, _, _ = rr.ring_offsets(r["n_farms"], base_bearing, gap_m,
                                              min_neighbor_gap_m=0.0)
        m = float(r["separation_multiplier"])
        disp = [np.asarray(d) * o * m for o, d in zip(offs, dirs)]
        layouts.append([lib + v for v in disp])
        displacements.append(disp)

        # A ring drawn with overlapping farms is wrong on its face - check it.
        polys = [cs.boundary_np + v for v in disp]
        gaps = [cs.compute_boundary_gap(polys[a], polys[b])
                for a in range(len(polys)) for b in range(a + 1, len(polys))]
        worst = min(gaps) if gaps else float("inf")
        flag = "" if worst >= min_nb - 1.0 else f"  <-- OVERLAP (need {min_nb/D:.0f}D)"
        print(f"  n={r['n_farms']}: mult {m:.2f}  min farm-farm gap "
              f"{worst/D:6.2f}D{flag}")

    allpts = np.vstack([lib] + [f for L in layouts for f in L])
    pad = 3000.0
    xlim = (allpts[:, 0].min() - pad, allpts[:, 0].max() + pad)
    ylim = (allpts[:, 1].min() - pad, allpts[:, 1].max() + pad)

    fig = plt.figure(figsize=(13.5, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.2,
                          left=0.05, right=0.97, top=0.95, bottom=0.10)
    ax = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    ax.add_patch(MplPolygon(poly / 1e3, closed=True, facecolor="#EAF0F7",
                            edgecolor="k", lw=2.0, zorder=3))
    ax.plot(lib[:, 0] / 1e3, lib[:, 1] / 1e3, "o", color=BLUE, ms=4.5,
            mec="k", mew=0.3, zorder=4, label="target farm")
    nb_dots, = ax.plot([], [], "o", color=RED, ms=3.4, mec="k", mew=0.2,
                       zorder=2, label="neighbouring farms")
    nb_polys = []
    ax.set_aspect("equal")
    ax.set_xlim(np.array(xlim) / 1e3)
    ax.set_ylim(np.array(ylim) / 1e3)
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.93)
    txt = ax.text(0.015, 0.985, "", transform=ax.transAxes, va="top", ha="left",
                  fontsize=11, family="monospace", zorder=9,
                  bbox=dict(fc="white", ec="0.7", alpha=0.94, pad=4))

    ax_r.plot(ns, reg, "-", color="0.75", lw=2.0, zorder=1)
    pts_ok, = ax_r.plot([], [], "o", color=RED, ms=11, mec="k", mew=0.6, zorder=3)
    pts_pushed, = ax_r.plot([], [], "o", mfc="white", mec=RED, mew=2.4, ms=11,
                            zorder=3)
    ax_r.axvspan(4.5, max(ns) + 0.5, color="0.5", alpha=0.10, zorder=0)
    ax_r.set_xlim(0.5, max(ns) + 0.5)
    ax_r.set_ylim(0, reg.max() * 1.18)
    ax_r.set_xticks(ns)
    ax_r.set_xlabel("number of neighbouring farms")
    ax_r.set_ylabel("design regret (% of AEP)")
    ax_r.grid(alpha=0.3)

    hold = max(1, int(args.hold * args.fps))
    seq = [i for i in range(len(rings)) for _ in range(hold)]
    seq += [len(rings) - 1] * (2 * args.fps)

    def update(fi):
        i = seq[fi]
        r = rings[i]
        for p in nb_polys:
            p.remove()
        nb_polys.clear()
        for v in displacements[i]:
            p = MplPolygon((cs.boundary_np + v) / 1e3, closed=True,
                           facecolor="#FBEAE8", edgecolor=RED,
                           lw=1.2, alpha=0.85, zorder=1)
            ax.add_patch(p)
            nb_polys.append(p)
        pts = np.vstack(layouts[i])
        nb_dots.set_data(pts[:, 0] / 1e3, pts[:, 1] / 1e3)

        pushed = mult[:i + 1] > 1.0
        xs = np.array(ns[:i + 1], float)
        ax_r_ok = ~pushed
        pts_ok.set_data(xs[ax_r_ok], reg[:i + 1][ax_r_ok])
        pts_pushed.set_data(xs[pushed], reg[:i + 1][pushed])

        gap_txt = (f"gap {r['nominal_gap_D']:.0f}D (nominal)"
                   if r["separation_multiplier"] == 1.0
                   else f"gap forced to {r['nominal_gap_D']*r['separation_multiplier']:.0f}D")
        txt.set_text(f"n = {r['n_farms']}\n"
                     f"regret {r['regret_pct']:5.2f}%\n"
                     f"{gap_txt}")
        return (nb_dots, pts_ok, pts_pushed, txt, *nb_polys)

    out = Path(args.out or f"paper_v3/figures/ring_regret_{args.case}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"rendering {len(seq)} frames...")
    anim = animation.FuncAnimation(fig, update, frames=len(seq),
                                   interval=1000 / args.fps, blit=False)
    anim.save(str(out), writer=animation.FFMpegWriter(fps=args.fps, bitrate=3400))
    update(len(seq) - 1)
    fig.savefig(str(out.with_suffix(".png")), dpi=170, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
