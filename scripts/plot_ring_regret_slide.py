"""Presentation version of the ring-regret figure's lower-left panel.

That panel is TurboPark pooled regret vs the number of neighbouring farms. In
the paper the three wind roses are named in the legend as "a=0.9, f=1.0" etc,
which means nothing to an audience seeing it for the first time. Here each
legend entry is the rose itself, drawn as a polar plot, so the shape of the
resource is read directly off the legend.

    pixi run python scripts/plot_ring_regret_slide.py

Outputs paper_v3/figures/ring_regret_slide.png (and .pdf for vector import).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# rose key -> (colour, how to build it)
# Order here sets the legend order top-to-bottom. Colours are bound per entry,
# so reordering the legend never re-colours a curve.
ROSES = [
    ("a0.9_f1.0", "#C8382E", "concentrated,\nunidirectional"),
    ("dei", "#2E6FB7", "DEI site"),
    ("a0.5_f0.0", "#2E8B57", "moderate,\nbidirectional"),
]
DISTS = {2: ("-", "2D gap"), 10: ("--", "10D gap")}
BASE = "analysis/ring_regret_tp_funwake"      # TurboPark = lower row


def load(base):
    series = defaultdict(dict)
    for fp in sorted(glob.glob(f"{base}/*/results.json")):
        d = json.load(open(fp))
        key = fp.split("/")[-2].rsplit("_n", 1)[0]
        for r in d["rings"]:
            series[key][r["n_farms"]] = r
    return series


def rose_wd_freq(key, n_sectors=24):
    """(directions, frequencies) for a rose key, from the same sources the runs used."""
    if key == "dei":
        import run_dei_single_neighbor as dei
        wd_ts, ws_ts = dei.load_wind_data()
        wd, _, w = dei.compute_binned_wind_rose(wd_ts, ws_ts, n_bins=n_sectors)
        return np.asarray(wd), np.asarray(w)
    a, f = key.replace("a", "").split("_f")
    from edrose import EllipticalWindRose
    wr = EllipticalWindRose(a=float(a), f=float(f), theta_prev=270.0,
                            n_sectors=n_sectors)
    return np.asarray(wr.wind_directions), np.asarray(wr.sector_frequencies)


def draw_rose(ax, wd, freq, color):
    """Compass-oriented polar bar chart: north up, angles clockwise."""
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    width = 2 * np.pi / len(wd)
    ax.bar(np.deg2rad(wd), freq, width=width * 0.95, color=color,
           edgecolor=color, linewidth=0.3, alpha=0.85)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, freq.max() * 1.08)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_edgecolor("0.6")
        s.set_linewidth(0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default="paper_v3/figures/ring_regret_slide.png")
    args = ap.parse_args()

    series = load(args.base)
    if not series:
        raise SystemExit(f"no results under {args.base}")

    plt.rcParams.update({
        "font.size": 15, "axes.labelsize": 17, "axes.titlesize": 19,
        "xtick.labelsize": 14, "ytick.labelsize": 14,
    })

    fig = plt.figure(figsize=(13.5, 7.4))
    # main axes on the left, legend column on the right
    ax = fig.add_axes([0.075, 0.115, 0.63, 0.80])

    for key, color, _ in ROSES:
        for d, (ls, _) in DISTS.items():
            k = f"{key}_d{d}"
            if k not in series:
                continue
            rows = series[k]
            ns = sorted(rows)
            ys = [rows[n]["regret_pct"] for n in ns]
            feas = [rows[n]["separation_multiplier"] == 1.0 for n in ns]
            ax.plot(ns, ys, ls, color=color, lw=3.0, alpha=0.95, zorder=3)
            for n, y, ok in zip(ns, ys, feas):
                ax.plot(n, y, "o", color=color, ms=10, zorder=4,
                        markerfacecolor=color if ok else "white",
                        markeredgecolor=color, markeredgewidth=2.0)

    ax.axvspan(4.5, 8.5, color="0.5", alpha=0.10, zorder=0)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.5, 8.5)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Number of neighbouring wind farms")
    ax.set_ylabel("Design regret (% of AEP)")
    # NOT "more neighbours, less regret": at fixed spacing (n<=4, filled
    # markers) regret rises with n in all three roses. Past n=4 the ring is
    # forced 1.6-2.9x farther out by neighbour-to-neighbour packing, so the
    # decline there is confounded with distance and cannot be attributed to
    # neighbour count.
    ax.set_title("Regret peaks at four neighbours", fontweight="bold", pad=12)

    # ---- legend: the roses themselves ----
    fig.text(0.775, 0.905, "Wind resource", fontsize=15, fontweight="bold",
             ha="center")
    y_top, dy, sz = 0.70, 0.245, 0.155
    for i, (key, color, caption) in enumerate(ROSES):
        y = y_top - i * dy
        rax = fig.add_axes([0.735, y, sz, sz], projection="polar")
        wd, freq = rose_wd_freq(key)
        draw_rose(rax, wd, freq, color)

    # line-style key, kept separate from the roses so colour means rose only
    handles = [Line2D([], [], color="0.35", lw=3.0, ls=ls, label=lab)
               for ls, lab in DISTS.values()]
    handles += [
        Line2D([], [], color="0.35", lw=0, marker="o", ms=10,
               markerfacecolor="0.35", label="gap achieved"),
        Line2D([], [], color="0.35", lw=0, marker="o", ms=10,
               markerfacecolor="white", markeredgewidth=2.0, label="gap forced open"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.80, 0.045),
               fontsize=12.5, frameon=True, framealpha=0.95, ncol=1,
               handlelength=2.4)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
