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


def select_from_holdout(args):
    """Depart from the published schedule only on significant paired evidence.

    A Sobol sweep's best config is the maximum of many noisy draws, so its
    apparent margin is inflated by selection. Here every candidate is compared
    to funwake_iter192 across the *same* held-out seeds, paired, and the
    published schedule wins ties. On this farm the sweep's winner (sobol_77,
    +12.1 GWh in-sample) came back at -14.1 GWh, t = -2.83.
    """
    import math

    rows = [json.loads(p.read_text())
            for p in sorted(args.indir.glob("holdout_*.json"))]
    if not rows:
        raise SystemExit(f"no holdout_*.json in {args.indir}")
    ref = next((r for r in rows if r["label"] == "funwake_iter192"), None)
    if ref is None:
        raise SystemExit("holdout set has no funwake_iter192 reference")

    ra = ref["aeps"]
    n = len(ra)
    print(f"{len(rows)} candidates on {n} held-out seeds (base {ref['seed_base']})\n")
    print(f"{'candidate':>16s} {'mean':>9s} {'vs published':>13s} {'paired t':>9s}")

    best, best_t = ref, 0.0
    for r in sorted(rows, key=lambda r: -sum(r["aeps"]) / len(r["aeps"])):
        a = r["aeps"]
        mean = sum(a) / len(a)
        if r is ref or len(a) != n:
            print(f"{r['label']:>16s} {mean:9.1f} {mean - sum(ra)/n:+13.1f} {'—':>9s}")
            continue
        d = [ai - ri for ai, ri in zip(a, ra)]
        dm = sum(d) / n
        sd = math.sqrt(sum((x - dm) ** 2 for x in d) / (n - 1))
        t = dm / (sd / math.sqrt(n)) if sd > 0 else 0.0
        print(f"{r['label']:>16s} {mean:9.1f} {dm:+13.1f} {t:+9.2f}"
              f"{'' if r['feasible'] else '   INFEASIBLE'}")
        if r["feasible"] and t > args.t_crit and t > best_t:
            best, best_t = r, t

    if best is ref:
        print(f"\nno candidate beat the published schedule at |t| > {args.t_crit}; "
              "keeping funwake_iter192")
    else:
        print(f"\n{best['label']} beats the published schedule (t = {best_t:+.2f})")

    out = args.indir / args.out_name
    out.write_text(json.dumps(dict(
        label=best["label"], config=best["config"],
        selected_on="holdout", n_holdout_seeds=n, seed_base=ref["seed_base"],
        holdout_mean_aep=sum(best["aeps"]) / n,
        published_holdout_mean_aep=sum(ra) / n,
        paired_t_vs_published=best_t, t_crit=args.t_crit,
        beat_published=(best is not ref),
    ), indent=2))
    print(f"winner: {best['label']}  ->  {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path)
    ap.add_argument("--out-name", default="tuned_params.json")
    ap.add_argument("--min-configs", type=int, default=100,
                    help="refuse to pick a winner from fewer results than this")
    ap.add_argument("--holdout", action="store_true",
                    help="select from holdout_*.json instead, requiring a "
                         "significant paired improvement over the published "
                         "schedule before departing from it")
    ap.add_argument("--t-crit", type=float, default=2.2,
                    help="paired-t threshold for --holdout (11 df ~ 2.2)")
    args = ap.parse_args()

    if args.holdout:
        return select_from_holdout(args)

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
