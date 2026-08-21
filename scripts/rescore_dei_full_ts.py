"""Re-score stored DEI layouts on the full 10-year time series.

The OMAE runs optimize on the 24-bin wind rose but store AEP re-evaluated on
the full time series (`run_dei_single_neighbor.py:788`, "Re-evaluate with full
time series for accurate AEP"). The spacing-enforced rerun stores binned-rose
AEP, so the two pools are on different scales and cannot be compared - or even
ranked - against each other until both use the same metric.

This re-evaluates stored layouts (no re-optimization; x/y are already in the
shards) and writes aep_absent_ts / aep_present_ts alongside the existing
attributes, leaving the originals intact.

    pixi run python scripts/rescore_dei_full_ts.py analysis/dei_A0.04_spaced --A 0.04
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time

import h5py
import jax.numpy as jnp
import numpy as np

import dei_case as dc
import run_dei_single_neighbor as dei

from pixwake import WakeSimulation
from pixwake.deficit.gaussian import TurboGaussianDeficit
from pixwake.superposition import SquaredSum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path)
    ap.add_argument("--A", type=float, default=0.04)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-score layouts that already carry *_ts attributes")
    args = ap.parse_args()

    wd_ts, ws_ts = dei.load_wind_data()
    print(f"full time series: {len(wd_ts)} samples")
    sim = WakeSimulation(dei.create_dei_turbine(),
                         TurboGaussianDeficit(A=args.A, superposition=SquaredSum()))
    evaluate = dei.create_full_timeseries_aep_evaluator(
        sim, jnp.asarray(wd_ts), jnp.asarray(ws_ts), ti_amb=dc.TI,
        batch_size=args.batch_size)

    case = dc.load_case(args.A)
    nx, ny = np.asarray(case["nx"]), np.asarray(case["ny"])

    files = sorted(args.indir.glob("layouts_combined*.h5"))
    if not files:
        raise SystemExit(f"no shards in {args.indir}")
    print(f"{len(files)} file(s)")

    n_done = 0
    t0 = time.time()
    for f in files:
        with h5py.File(f, "a") as h:
            for k in h:
                if not k.startswith("layout_"):
                    continue
                g = h[k]
                if "aep_absent_ts" in g.attrs and not args.overwrite:
                    continue
                x, y = jnp.asarray(g["x"][:]), jnp.asarray(g["y"][:])
                a_abs = float(evaluate(x, y, None, None))
                a_pre = float(evaluate(x, y, jnp.asarray(nx), jnp.asarray(ny)))
                g.attrs["aep_absent_ts"] = a_abs
                g.attrs["aep_present_ts"] = a_pre
                n_done += 1
                if n_done % 10 == 0:
                    el = time.time() - t0
                    print(f"  {n_done} layouts, {el/n_done:.1f} s each", flush=True)
    print(f"re-scored {n_done} layouts in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
