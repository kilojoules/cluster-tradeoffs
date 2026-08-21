"""Stage 2: one multistart seed of the DEI combined case, spacing enforced.

Runs the liberal solve (no neighbours) and the conservative solve (all 9
neighbouring farms) for a single seed under the tuned FunWake schedule, scores
both layouts under both objectives, and writes a one-seed HDF5 shard in the
same format `scripts/merge_dei_layouts.py` already understands.

One seed per array task - that is the top-level parallelism. The conservative
solve dominates (660 turbines vs 66), so tasks are roughly equal cost.

    pixi run python scripts/run_dei_production.py --seed 17 \
        --params analysis/dei_tune_A0.04/tuned_params.json \
        --output-dir analysis/dei_A0.04_spaced
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import time

import h5py
import numpy as np

import dei_case as dc
from schedules import funwake_iter192, funwake_tunable


def build_schedule(params_path, lr_init):
    if params_path is None:
        print("[prod] schedule: funwake_iter192 (published)", flush=True)
        return funwake_iter192(lr_init=lr_init), "funwake_iter192", None
    cfg = json.loads(Path(params_path).read_text())
    cfg = cfg.get("config", cfg)
    if cfg is None:
        print("[prod] tuned winner was the published schedule", flush=True)
        return funwake_iter192(lr_init=lr_init), "funwake_iter192", None
    print(f"[prod] schedule: funwake_tunable {json.dumps(cfg, sort_keys=True)}", flush=True)
    return funwake_tunable(lr_init=lr_init, **cfg), "funwake_tunable", cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--A", type=float, default=0.04)
    ap.add_argument("--total-iter", type=int, default=5000)
    ap.add_argument("--lr-init", type=float, default=50.0)
    ap.add_argument("--params", default=None,
                    help="tuned_params.json; omit to use the published schedule")
    ap.add_argument("--output-dir", default="analysis/dei_A0.04_spaced")
    args = ap.parse_args()

    sched, sched_name, cfg = build_schedule(args.params, args.lr_init)
    case = dc.load_case(args.A)
    aep_lib = dc.make_aep(case, with_neighbors=False)   # liberal objective
    aep_con = dc.make_aep(case, with_neighbors=True)    # conservative objective

    x0, y0 = dc.random_start(args.seed, case["boundary_np"])
    out = []
    for strategy, obj in (("liberal", aep_lib), ("conservative", aep_con)):
        t = time.time()
        ox, oy = dc.solve(case, obj, x0, y0, sched, args.total_iter, args.lr_init)
        # Both layouts are scored under BOTH objectives; regret is computed
        # later by pooling, so the optimizer label must not decide anything.
        a_abs, a_pre = float(aep_lib(ox, oy)), float(aep_con(ox, oy))
        sp, nv = dc.spacing_report(ox, oy)
        # A layout that leaves the lease is not a layout. Checked against the
        # true (non-convex) tender polygon, not its convex hull - an earlier
        # version optimized against the hull and put 6.2% of turbines outside
        # the real boundary while every containment check passed.
        d_out = dc.outside_distance(ox, oy)
        n_out = int((d_out > 1.0).sum())
        if n_out:
            raise SystemExit(
                f"[prod] seed {args.seed} {strategy}: {n_out} turbine(s) outside "
                f"the tender polygon, worst {d_out.max():.1f} m - aborting")
        out.append(dict(strategy=strategy, x=np.asarray(ox), y=np.asarray(oy),
                        aep_absent=a_abs, aep_present=a_pre,
                        min_spacing_D=sp, violations=nv,
                        max_outside_m=float(d_out.max())))
        print(f"[prod] {strategy:12s} absent {a_abs:8.1f}  present {a_pre:8.1f}  "
              f"spacing {sp:.2f}D  {nv} viol  outside {d_out.max():.2f} m  "
              f"{(time.time()-t)/60:.1f} min", flush=True)

    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)
    path = od / f"layouts_combined_s{args.seed}.h5"
    with h5py.File(path, "w") as f:
        for i, r in enumerate(out):
            g = f.create_group(f"layout_{i}")
            g.create_dataset("x", data=r["x"])
            g.create_dataset("y", data=r["y"])
            g.attrs["strategy"] = r["strategy"]
            g.attrs["seed"] = args.seed
            g.attrs["aep_absent"] = r["aep_absent"]
            g.attrs["aep_present"] = r["aep_present"]
            g.attrs["min_spacing_D"] = r["min_spacing_D"]
            g.attrs["spacing_violations"] = r["violations"]
            g.attrs["max_outside_m"] = r["max_outside_m"]
        f.attrs["n_layouts"] = len(out)
        f.attrs["A"] = args.A
        f.attrs["schedule"] = sched_name
        f.attrs["total_iter"] = args.total_iter
        f.attrs["min_spacing_D"] = dc.MIN_SPACING_D
        if cfg:
            f.attrs["schedule_config"] = json.dumps(cfg, sort_keys=True)
    print(f"[prod] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
