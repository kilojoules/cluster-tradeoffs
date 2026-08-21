"""Compare the OMAE A=0.04 multistart against the spacing-enforced rerun.

Regret is the paper's pooled quantity, computed identically for both datasets:

    best liberal design      = argmax aep_absent   over the whole pool
    best conservative design = argmax aep_present  over the whole pool
    regret = aep_present[conservative] - aep_present[liberal]

which is >= 0 by construction, so a zero means one layout won both objectives
rather than a clip binding. The optimizer that produced a layout is ignored, per
"regardless of which optimization solution is associated with which Pareto
point".

The two datasets are NOT a controlled comparison - the rerun changes the
solver (FunWake schedule), the budget (5000 vs 500 iterations) and the feasible
set (3D spacing enforced) at once. Read it as "what does this site look like
when the stated constraint is actually applied", not as an ablation.

    pixi run python scripts/analyze_dei_spaced.py \
        --new analysis/dei_A0.04_spaced --old analysis/dei_A0.04
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = 240.0
MIN_SPACING_D = 3.0
BLUE, RED = "#2E6FB7", "#C8382E"


def load_pool(path: Path):
    """Every layout in a merged file or a directory of shards."""
    files = ([path] if path.is_file()
             else sorted(path.glob("layouts_combined*.h5")))
    recs, bad = [], 0
    for f in files:
        try:
            h = h5py.File(f, "r")
        except Exception:
            bad += 1
            continue
        with h:
            # Both pools name the attribute aep_absent, but the OMAE files store
            # a full-time-series value there while run_dei_production.py stores a
            # binned-rose one. The name cannot tell them apart - only the
            # provenance can, and the rerun's files carry a `schedule` attribute
            # that the OMAE files do not.
            src_rose = "schedule" in h.attrs
            for k in h:
                if not k.startswith("layout_"):
                    continue
                try:
                    g = h[k]
                    x, y = g["x"][:], g["y"][:]
                    d = np.sqrt(np.where(np.eye(len(x)), np.inf,
                                         (x[:, None] - x[None, :]) ** 2
                                         + (y[:, None] - y[None, :]) ** 2))
                    iu = np.triu_indices(len(x), 1)
                    # Prefer the re-scored full-time-series values when present;
                    # otherwise the value is full_ts only if this file did not
                    # come from the rerun. Mixing the two flips the sign of
                    # regret (see rescore_dei_full_ts.py).
                    has_ts = "aep_absent_ts" in g.attrs
                    recs.append(dict(
                        strategy=str(g.attrs["strategy"]), seed=int(g.attrs["seed"]),
                        metric=("full_ts" if (has_ts or not src_rose) else "rose"),
                        absent=float(g.attrs["aep_absent_ts"] if has_ts
                                     else g.attrs["aep_absent"]),
                        present=float(g.attrs["aep_present_ts"] if has_ts
                                      else g.attrs["aep_present"]),
                        min_sp=float(d.min() / D),
                        viol=int((d[iu] < MIN_SPACING_D * D).sum()),
                        x=x, y=y))
                except Exception:
                    bad += 1
    return recs, bad


def summarise(name, recs):
    ab = np.array([r["absent"] for r in recs])
    pr = np.array([r["present"] for r in recs])
    i_lib, i_con = int(np.argmax(ab)), int(np.argmax(pr))
    regret = pr[i_con] - pr[i_lib]
    sp = np.array([r["min_sp"] for r in recs])
    n_viol = sum(r["viol"] > 0 for r in recs)
    seeds = len({r["seed"] for r in recs})
    print(f"\n=== {name} ===")
    print(f"  {len(recs)} layouts, {seeds} seeds")
    print(f"  best liberal      seed {recs[i_lib]['seed']:4d} [{recs[i_lib]['strategy']:12s}] "
          f"absent {ab[i_lib]:8.1f}  present {pr[i_lib]:8.1f}")
    print(f"  best conservative seed {recs[i_con]['seed']:4d} [{recs[i_con]['strategy']:12s}] "
          f"absent {ab[i_con]:8.1f}  present {pr[i_con]:8.1f}")
    # denominator is the best stand-alone AEP, not the with-neighbours value
    print(f"  POOLED REGRET = {100*regret/ab[i_lib]:.3f}% of stand-alone AEP "
          f"({regret:.2f} GWh)"
          f"   same layout wins both: {i_lib == i_con}")
    print(f"  spacing: min {sp.min():.2f}D, median {np.median(sp):.2f}D; "
          f"{n_viol}/{len(recs)} layouts violate {MIN_SPACING_D:.0f}D")
    return dict(ab=ab, pr=pr, i_lib=i_lib, i_con=i_con, regret=regret,
                n=len(recs), n_viol=n_viol, sp=sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=Path("analysis/dei_A0.04_spaced"))
    ap.add_argument("--old", type=Path, default=Path("analysis/dei_A0.04"))
    ap.add_argument("--allow-metric-mismatch", action="store_true",
                    help="compare pools scored on different AEP metrics "
                         "(produces a meaningless regret difference)")
    ap.add_argument("--out", type=Path,
                    default=Path("paper_v3/figures/dei_spaced_vs_omae.png"))
    args = ap.parse_args()

    new, nbad = load_pool(args.new)
    if not new:
        raise SystemExit(f"no layouts under {args.new}")
    old, obad = load_pool(args.old) if args.old.exists() else ([], 0)
    if nbad or obad:
        print(f"skipped {nbad + obad} unreadable group(s)")

    # The OMAE pool is full-time-series; the rerun is binned-rose until it has
    # been through rescore_dei_full_ts.py. Comparing across the two is what
    # produced a spurious +1.4% regret, so refuse rather than repeat it.
    m_new = {r["metric"] for r in new}
    m_old = {r["metric"] for r in old} if old else set()
    print(f"metric: new={'/'.join(sorted(m_new))}"
          + (f"  old={'/'.join(sorted(m_old))}" if old else ""))
    if len(m_new) > 1:
        raise SystemExit("the new pool mixes rose and full_ts values - "
                         "finish re-scoring before analysing")
    if old and m_new != m_old and not args.allow_metric_mismatch:
        raise SystemExit(
            f"metric mismatch: new pool is {m_new.pop()}, OMAE pool is "
            f"{m_old.pop()}. Run scripts/rescore_dei_full_ts.py on the new pool "
            "first (--allow-metric-mismatch to override, but the comparison is "
            "then meaningless).")

    s_new = summarise(f"3D spacing enforced, FunWake, 5000 iter  ({args.new})", new)
    s_old = summarise(f"OMAE original, no spacing constraint  ({args.old})", old) if old else None

    fig, axes = plt.subplots(1, 2 if s_old else 1, figsize=(13 if s_old else 7, 5.6),
                             squeeze=False)
    panels = [(axes[0][0], s_new, "3D spacing enforced\nFunWake, 5000 iter")]
    if s_old:
        panels.append((axes[0][1], s_old, "OMAE original\nno spacing constraint, 500 iter"))

    for ax, s, title in panels:
        ax.scatter(s["ab"], s["pr"], s=7, c="0.72", zorder=1, label="all starts")
        ax.plot(s["ab"][s["i_lib"]], s["pr"][s["i_lib"]], "*", color=BLUE, ms=19,
                mec="k", mew=0.5, zorder=4, label="best without neighbours")
        ax.plot(s["ab"][s["i_con"]], s["pr"][s["i_con"]], "o", color=RED, ms=10,
                mec="k", mew=0.5, zorder=3, label="best with neighbours")
        ax.set_xlabel("AEP without neighbours (GWh)")
        ax.set_ylabel("AEP with neighbours (GWh)")
        ax.grid(alpha=0.3)
        ax.set_title(f"{title}\nregret "
                     f"{100*s['regret']/s['ab'][s['i_lib']]:.2f}% of stand-alone "
                     f"({s['regret']:.1f} GWh)   "
                     f"{s['n']} layouts, {s['n_viol']} infeasible",
                     fontsize=10)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Danish Energy Island A = 0.04: pooled regret with and without "
                 "the paper's 3D spacing constraint",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170, bbox_inches="tight")
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
