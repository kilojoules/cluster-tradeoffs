#!/bin/bash
# DEI A=0.04 production, 400 seeds, 3D spacing enforced, on gbar GPUs.
#
# Measured: conservative solve 3.8 min on a V100 vs >3 h 19 min unfinished on a
# sophia CPU task - at least 52x. The sophia array (4715721) was cancelled in
# favour of this.
#
# Five seeds per task keeps each task near 22 min so it backfills into the
# gpuv100 queue (BACKFILL scheduling, ~186 pending long jobs) instead of
# queueing behind them. Setup is ~1.3 min per task, amortised over five solves.
#
# Each seed writes its own shard and existing shards are skipped, so a re-run
# only fills gaps.
#
#BSUB -J deiprod[1-80]%40
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=12GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 40
#BSUB -u /dev/null
#BSUB -o /zhome/5c/f/180689/clusters_logs/deiprod.%J.%I.out
#BSUB -e /zhome/5c/f/180689/clusters_logs/deiprod.%J.%I.err

set -uo pipefail

SEEDS_PER_TASK=5
AVAL=0.04
TOTAL_ITER=5000
FIRST=$(( (LSB_JOBINDEX - 1) * SEEDS_PER_TASK ))
LAST=$(( FIRST + SEEDS_PER_TASK - 1 ))

WORK=/tmp/$LSB_JOBID.$LSB_JOBINDEX
mkdir -p $WORK/pixi_cache $WORK/pip_cache $WORK/rattler
export PIXI_CACHE_DIR=$WORK/pixi_cache
export RATTLER_CACHE_DIR=$WORK/rattler
export PIP_CACHE_DIR=$WORK/pip_cache
export PATH="$HOME/bin:$HOME/.pixi/bin:$PATH"

DEST=$HOME/clusters_results/analysis/dei_A${AVAL}_spaced
mkdir -p $DEST

echo "[deiprod] task=$LSB_JOBINDEX seeds ${FIRST}..${LAST} node=$(hostname) date=$(date)"
nvidia-smi --query-gpu=name --format=csv,noheader || true

cd $WORK
git clone --depth 1 -b gbar-funwake https://github.com/kilojoules/cluster-tradeoffs.git repo
cd repo

export PIXI_NO_PROGRESS=true
mkdir -p $WORK/jax_cache $WORK/jax_autotune $WORK/tmp
export TMPDIR=$WORK/tmp
export JAX_COMPILATION_CACHE_DIR=$WORK/jax_cache
export XLA_FLAGS="--xla_gpu_per_fusion_autotune_cache_dir=$WORK/jax_autotune --xla_gpu_autotune_level=0"

mkdir -p src analysis/dei_tune_A${AVAL} analysis/dei_A${AVAL}_spaced
cp -r $HOME/clusters_jobs/pixwake_src/pixwake src/
cp $HOME/clusters_jobs/dei_scripts/*.py scripts/
cp $HOME/clusters_jobs/dei_params/tuned_params.json analysis/dei_tune_A${AVAL}/

if ! grep -q "tool.hatch.build" pyproject.toml; then
    printf '\n[tool.hatch.build]\nignore-vcs = true\n\n[tool.hatch.build.targets.wheel]\npackages = ["src/pixwake"]\n' >> pyproject.toml
fi

pixi install -e cuda --manifest-path pyproject.toml
pixi run -e cuda --manifest-path pyproject.toml python -c "import jax; print('jax', jax.__version__, jax.devices())"

FAIL=0
for SEED in $(seq $FIRST $LAST); do
    if [ -f "$DEST/layouts_combined_s${SEED}.h5" ]; then
        echo "[deiprod] seed $SEED already present, skipping"
        continue
    fi
    echo "[deiprod] --- seed $SEED $(date +%H:%M:%S) ---"
    pixi run -e cuda --manifest-path pyproject.toml python -u scripts/run_dei_production.py \
        --seed $SEED --A $AVAL --total-iter $TOTAL_ITER \
        --params analysis/dei_tune_A${AVAL}/tuned_params.json \
        --output-dir analysis/dei_A${AVAL}_spaced
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "[deiprod] seed $SEED FAILED rc=$rc"
        FAIL=1
        continue
    fi
    # copy out per seed so a wall-clock kill cannot lose finished work
    rsync -a analysis/dei_A${AVAL}_spaced/layouts_combined_s${SEED}.h5 $DEST/ || FAIL=1
done

echo "[deiprod] DONE task=$LSB_JOBINDEX seeds ${FIRST}..${LAST} fail=$FAIL date=$(date)"
exit $FAIL
