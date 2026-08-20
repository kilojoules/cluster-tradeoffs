"""Pick the winning schedule config from the Sobol sweep.

Feasibility first: a config with any spacing violation is disqualified outright,
however high its AEP - the whole point of the rerun is that the constraint is
enforced. Among feasible configs the winner is the highest mean AEP over the
tuning seeds.

Writes tuned_params.json for scripts/run_dei_production.py --params.

    pixi run python scripts/collect_dei_tune.py analysis/dei_tune_A0.04
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path)
    ap.add_argument("--out-name", default="tuned_params.json")
    ap.add_argument("--min-configs", type=int, default=100,
                    help="refuse to pick a winner from fewer results than this")
    args = ap.parse_args()

    rows = []
    for p in sorted(args.indir.glob("tune_*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except Exception as e:
            print(f"  unreadable {p.name}: {e}")
    if not rows:
        raise SystemExit(f"no tune_*.json in {args.indir}")

    feasible = [r for r in rows if r.get("feasible")]
    ref = next((r for r in rows if r["label"] == "funwake_iter192"), None)

    print(f"{len(rows)} configs evaluated, {len(feasible)} feasible")

    # Without the published schedule there is nothing to beat, and a winner
    # chosen from whichever tasks happened to survive is a selection artifact.
    # Job 4715449 lost 109/129 tasks to an env-staging race and still produced
    # a confident-looking "winner" - refuse instead.
    if ref is None:
        raise SystemExit(
            "reference funwake_iter192 (index 0) is missing - cannot tell whether "
            "any config beats the published schedule. Re-run index 0 first.")
    if args.min_configs and len(rows) < args.min_configs:
        raise SystemExit(
            f"only {len(rows)} configs present, expected at least {args.min_configs}. "
            "Check for failed array tasks before trusting a winner "
            "(--min-configs 0 to override).")

    print(f"reference funwake_iter192: mean AEP {ref['mean_aep']:.1f} GWh "
          f"(feasible={ref['feasible']})")

    if not feasible:
        raise SystemExit("no feasible config - widen the search or raise total_iter")

    feasible.sort(key=lambda r: r["mean_aep"], reverse=True)
    print("\ntop 5 feasible:")
    for r in feasible[:5]:
        print(f"  {r['label']:>16s}  mean {r['mean_aep']:8.1f} GWh  "
              f"({r['mean_aep'] - ref['mean_aep']:+.1f} vs published)  "
              f"min spacing {r['min_spacing_D']:.2f}D")

    win = feasible[0]
    if ref["feasible"] and win["mean_aep"] <= ref["mean_aep"]:
        # Falling back is a real outcome, not a failure: the published schedule
        # already tuned well for this farm.
        print("\nno tuned config beat the published schedule; keeping funwake_iter192")
        win = ref

    out = args.indir / args.out_name
    out.write_text(json.dumps(dict(
        label=win["label"], config=win["config"], mean_aep=win["mean_aep"],
        min_spacing_D=win["min_spacing_D"], n_seeds=win["n_seeds"],
        total_iter=win["total_iter"], lr_init=win["lr_init"],
        beat_published=(win["mean_aep"] > ref["mean_aep"]),
        published_mean_aep=ref["mean_aep"], n_configs_considered=len(rows),
    ), indent=2))
    print(f"\nwinner: {win['label']}  ->  {out}")


if __name__ == "__main__":
    main()
