"""Merge sharded DEI multistart HDF5 files into one layouts_combined.h5.

Each array task of gbar/run_dei_multistart.sh writes its own
``layouts_combined_s<offset>.h5`` so that concurrent tasks never write the same
file. This stitches them back into the single file the plotting scripts expect
(scripts/plot_combined_pareto_by_A.py, scripts/plot_combined_layouts.py).

    pixi run python scripts/merge_dei_layouts.py analysis/dei_A0.04

Groups are renumbered ``layout_0..N-1``. A (strategy, seed) pair appearing in
more than one shard is kept once - re-running a failed shard is therefore safe.
"""

import argparse
from pathlib import Path

import h5py


def merge(indir: Path, pattern: str, out_name: str) -> Path:
    shards = sorted(p for p in indir.glob(pattern) if p.name != out_name)
    if not shards:
        raise SystemExit(f"no shards matching {pattern!r} in {indir}")

    out_path = indir / out_name
    seen: set[tuple[str, int]] = set()
    n_written = 0
    n_dupes = 0

    with h5py.File(out_path, "w") as out:
        for shard in shards:
            with h5py.File(shard, "r") as src:
                keys = [k for k in src if k.startswith("layout_")]
                keys.sort(key=lambda s: int(s.split("_")[1]))
                for key in keys:
                    grp = src[key]
                    ident = (str(grp.attrs["strategy"]), int(grp.attrs["seed"]))
                    if ident in seen:
                        n_dupes += 1
                        continue
                    seen.add(ident)
                    dst = out.create_group(f"layout_{n_written}")
                    dst.create_dataset("x", data=grp["x"][:])
                    dst.create_dataset("y", data=grp["y"][:])
                    for a, v in grp.attrs.items():
                        dst.attrs[a] = v
                    n_written += 1
            print(f"  {shard.name}: running total {n_written}")
        out.attrs["n_layouts"] = n_written
        out.attrs["n_shards"] = len(shards)

    seeds = sorted({s for _, s in seen})
    gaps = [s for s in range(max(seeds) + 1) if s not in seeds] if seeds else []
    print(f"\nmerged {len(shards)} shards -> {out_path}")
    print(f"  {n_written} layouts, {len(seeds)} distinct seeds"
          f"{f', {n_dupes} duplicates dropped' if n_dupes else ''}")
    if gaps:
        # A missing seed means a shard died; say so rather than silently
        # publishing a thinner multistart than the sizing assumed.
        print(f"  WARNING: {len(gaps)} seed(s) missing, e.g. {gaps[:10]}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path, help="e.g. analysis/dei_A0.04")
    ap.add_argument("--pattern", default="layouts_combined_*.h5")
    ap.add_argument("--out-name", default="layouts_combined.h5")
    args = ap.parse_args()
    merge(args.indir, args.pattern, args.out_name)


if __name__ == "__main__":
    main()
