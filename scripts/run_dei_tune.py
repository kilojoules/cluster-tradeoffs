"""Stage 1: tune the FunWake schedule for the DEI farm, one config per task.

A Sobol sweep rather than a sequential BO loop: every configuration is drawn
from a fixed low-discrepancy sequence, so array task i evaluates config i with
no shared storage, no coordinator and no ordering between workers. That is the
whole reason it parallelises cleanly at the top level.

Each config is scored on the *liberal* problem (66 turbines, no neighbours),
which is ~40x cheaper than the conservative one and shares the farm, rose and
spacing constraint. Score = mean AEP over --n-seeds starts, so a config cannot
win by getting lucky on one start.

Index 0 is always the published funwake_iter192 as a reference; the Sobol points
start at index 1.

    pixi run python scripts/run_dei_tune.py --index 7 --output-dir analysis/dei_tune_A0.04
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import time

import numpy as np
from scipy.stats import qmc

import dei_case as dc
from schedules import FUNWAKE_TUNABLE_SPACE, funwake_iter192, funwake_tunable

def config_for_index(index, n_configs, seed=12345):
    """Deterministic Sobol point -> schedule kwargs. Index 0 = published schedule."""
    if index == 0:
        return None                      # sentinel: use funwake_iter192 verbatim
    names = list(FUNWAKE_TUNABLE_SPACE)
    m = int(np.ceil(np.log2(max(n_configs, 2))))
    pts = qmc.Sobol(d=len(names), scramble=True, seed=seed).random_base2(m)
    u = pts[(index - 1) % len(pts)]
    cfg = {}
    for j, name in enumerate(names):
        lo, hi, is_log = FUNWAKE_TUNABLE_SPACE[name]
        cfg[name] = (float(np.exp(np.log(lo) + u[j] * (np.log(hi) - np.log(lo))))
                     if is_log else float(lo + u[j] * (hi - lo)))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--n-configs", type=int, default=128)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--total-iter", type=int, default=5000)
    ap.add_argument("--lr-init", type=float, default=50.0)
    ap.add_argument("--A", type=float, default=0.04)
    ap.add_argument("--seed-base", type=int, default=1000,
                    help="start seed; use a different base for held-out "
                         "validation so configs are not re-scored on the seeds "
                         "they were selected on")
    ap.add_argument("--tag", default="tune",
                    help="output filename prefix")
    ap.add_argument("--output-dir", default="analysis/dei_tune_A0.04")
    args = ap.parse_args()

    cfg = config_for_index(args.index, args.n_configs)
    label = "funwake_iter192" if cfg is None else f"sobol_{args.index}"
    sched = (funwake_iter192(lr_init=args.lr_init) if cfg is None
             else funwake_tunable(lr_init=args.lr_init, **cfg))

    print(f"[tune] index={args.index} label={label}", flush=True)
    if cfg:
        print(f"[tune] config={json.dumps(cfg, sort_keys=True)}", flush=True)

    case = dc.load_case(args.A)
    aep = dc.make_aep(case, with_neighbors=False)

    aeps, spac, viol = [], [], []
    t0 = time.time()
    for s in range(args.n_seeds):
        x0, y0 = dc.random_start(args.seed_base + s, case["boundary_np"])
        ox, oy = dc.solve(case, aep, x0, y0, sched, args.total_iter, args.lr_init)
        a = float(aep(ox, oy))
        sp, nv = dc.spacing_report(ox, oy)
        # A config that "wins" by parking turbines on top of each other is not a
        # winner - the constraint is the point of this rerun.
        aeps.append(a); spac.append(sp); viol.append(nv)
        print(f"[tune]   seed {s}: AEP {a:.1f} GWh, spacing {sp:.2f}D, {nv} violations",
              flush=True)

    feasible = all(v == 0 for v in viol)
    result = dict(index=args.index, label=label, config=cfg, A=args.A,
                  total_iter=args.total_iter, lr_init=args.lr_init,
                  n_seeds=args.n_seeds, seed_base=args.seed_base,
                  aeps=aeps, mean_aep=float(np.mean(aeps)),
                  min_aep=float(np.min(aeps)), min_spacing_D=float(np.min(spac)),
                  total_violations=int(np.sum(viol)), feasible=bool(feasible),
                  seconds=time.time() - t0)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}_{args.index:04d}.json").write_text(json.dumps(result, indent=2))
    print(f"[tune] mean AEP {result['mean_aep']:.1f} GWh  feasible={feasible}  "
          f"{result['seconds']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
