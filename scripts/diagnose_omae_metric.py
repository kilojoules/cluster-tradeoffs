"""Why the OMAE case reports zero regret: the metric, not the site.

`run_dei_single_neighbor.py` optimizes against the 24-bin wind rose but stores
and reports AEP re-evaluated on the full 10-year time series. This re-scores the
published layouts on BOTH metrics - no re-optimization, the layouts are stored -
and shows:

  1. the same layouts give ~0 regret on the full series and tens of GWh on the
     rose, so the headline is metric-dependent;
  2. under the full series the neighbour-induced wake loss is nearly
     layout-invariant, which forces AEP_present ~ AEP_absent - c. Zero regret is
     then arithmetic and holds at any pool size, rather than being a property of
     the cluster.

    pixi run python scripts/diagnose_omae_metric.py analysis/dei_A0.04 --A 0.04
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json

import h5py
import jax.numpy as jnp
import numpy as np
from scipy.stats import pearsonr, spearmanr

import dei_case as dc


def pooled_regret(absent, present):
    """Paper Eq. 12, pooled: both champions scored with neighbours present."""
    return float(present[int(np.argmax(present))] - present[int(np.argmax(absent))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool", type=Path, help="dir or merged layouts_combined.h5")
    ap.add_argument("--A", type=float, default=0.04)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    src = (args.pool if args.pool.is_file()
           else args.pool / "layouts_combined.h5")
    recs = []
    with h5py.File(src, "r") as f:
        for k in f:
            if not k.startswith("layout_"):
                continue
            try:
                g = f[k]
                recs.append(dict(seed=int(g.attrs["seed"]),
                                 strategy=str(g.attrs["strategy"]),
                                 ts_ab=float(g.attrs["aep_absent"]),
                                 ts_pr=float(g.attrs["aep_present"]),
                                 x=np.array(g["x"][:]), y=np.array(g["y"][:])))
            except Exception:
                pass
    if not recs:
        raise SystemExit(f"no layouts in {src}")
    print(f"{len(recs)} layouts from {src}")

    case = dc.load_case(args.A)
    aep_ab = dc.make_aep(case, with_neighbors=False)
    aep_pr = dc.make_aep(case, with_neighbors=True)
    print("re-scoring on the 24-bin rose...")
    for i, r in enumerate(recs):
        X, Y = jnp.asarray(r["x"]), jnp.asarray(r["y"])
        r["r_ab"], r["r_pr"] = float(aep_ab(X, Y)), float(aep_pr(X, Y))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(recs)}", flush=True)

    ts_ab = np.array([r["ts_ab"] for r in recs])
    ts_pr = np.array([r["ts_pr"] for r in recs])
    r_ab = np.array([r["r_ab"] for r in recs])
    r_pr = np.array([r["r_pr"] for r in recs])

    print("\n--- pooled regret on each metric (identical layouts) ---")
    for nm, ab, pr in (("full time series (as published)", ts_ab, ts_pr),
                       ("24-bin rose (what the optimizer used)", r_ab, r_pr)):
        same = int(np.argmax(ab)) == int(np.argmax(pr))
        print(f"  {nm:38s} regret {pooled_regret(ab, pr):8.2f} GWh   "
              f"one layout wins both: {same}")

    print("\n--- why: is the neighbour loss layout-dependent? ---")
    print(f"  {'metric':<22} {'rho(abs,pres)':>14} {'wake loss mean':>15} "
          f"{'sd':>8} {'sd/mean':>9}")
    out = {}
    for nm, ab, pr in (("full time series", ts_ab, ts_pr),
                       ("24-bin rose", r_ab, r_pr)):
        loss = ab - pr
        rho = spearmanr(ab, pr).statistic
        print(f"  {nm:<22} {rho:14.4f} {loss.mean():15.1f} {loss.std():8.1f} "
              f"{100*loss.std()/loss.mean():8.1f}%")
        out[nm] = dict(spearman=float(rho), pearson=float(pearsonr(ab, pr)[0]),
                       loss_mean=float(loss.mean()), loss_sd=float(loss.std()),
                       regret=pooled_regret(ab, pr))

    # A near-constant loss forces AEP_present ~ AEP_absent - c, so the two
    # argmaxes coincide and regret cannot be anything but zero.
    seeds = sorted({r["seed"] for r in recs})
    seed_arr = np.array([r["seed"] for r in recs])
    rng = np.random.default_rng(0)
    print(f"\n--- argmax agreement in random {min(25, len(seeds))}-seed subsets ---")
    for nm, ab, pr in (("full time series", ts_ab, ts_pr), ("24-bin rose", r_ab, r_pr)):
        hits = 0
        for _ in range(args.n_boot):
            pick = rng.choice(seeds, size=min(25, len(seeds)), replace=False)
            m = np.isin(seed_arr, pick)
            hits += int(np.argmax(ab[m]) == np.argmax(pr[m]))
        print(f"  {nm:<22} {100*hits/args.n_boot:5.1f}%")
        out[nm]["argmax_agreement_pct"] = 100 * hits / args.n_boot

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2))
        print(f"\nSaved: {args.json_out}")


if __name__ == "__main__":
    main()
