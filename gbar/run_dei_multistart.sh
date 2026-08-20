#!/bin/bash
# DEI combined-case multistart: reproduce the OMAE Pareto/regret result with pixwake.
#
# 3 wake-expansion values x TASKS_PER_A shards, each shard running a disjoint
# block of optimization seeds. Every shard writes its own HDF5 (--file-tag) so
# concurrent tasks never touch the same file; merge afterwards with
# scripts/merge_dei_layouts.py.
#
#   idx 1..TASKS_PER_A            -> A=0.04
#   idx TASKS_PER_A+1..2*TASKS_PER_A -> A=0.08
#   ...
#
#BSUB -J deims[1-150]%50
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -u /dev/null
#BSUB -o /zhome/5c/f/180689/clusters_logs/deims.%J.%I.out
#BSUB -e /zhome/5c/f/180689/clusters_logs/deims.%J.%I.err

set -euo pipefail

A_VALUES=(0.04 0.08 0.12)
TASKS_PER_A=50
STARTS_PER_TASK=8      # 50 x 8 = 400 starts per A value, matching the paper
MAX_ITER=500

IDX0=$((LSB_JOBINDEX - 1))
A_IDX=$((IDX0 / TASKS_PER_A))
SHARD=$((IDX0 % TASKS_PER_A))
A=${A_VALUES[$A_IDX]}
SEED_OFFSET=$((SHARD * STARTS_PER_TASK))
OUTDIR=analysis/dei_A${A}
TAG=s${SEED_OFFSET}

WORK=/tmp/$LSB_JOBID.$LSB_JOBINDEX
mkdir -p $WORK/pixi_cache $WORK/pip_cache $WORK/rattler
export PIXI_CACHE_DIR=$WORK/pixi_cache
export RATTLER_CACHE_DIR=$WORK/rattler
export PIP_CACHE_DIR=$WORK/pip_cache
export PATH="$HOME/bin:$HOME/.pixi/bin:$PATH"

echo "[deims] idx=$LSB_JOBINDEX A=$A shard=$SHARD seeds=${SEED_OFFSET}..$((SEED_OFFSET + STARTS_PER_TASK - 1))"
echo "[deims] node=$(hostname) work=$WORK date=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd $WORK
git clone --depth 1 -b gbar-funwake https://github.com/kilojoules/cluster-tradeoffs.git repo
cd repo

export PIXI_NO_PROGRESS=true
mkdir -p $WORK/jax_cache $WORK/jax_autotune $WORK/tmp
export TMPDIR=$WORK/tmp
export JAX_COMPILATION_CACHE_DIR=$WORK/jax_cache
export XLA_FLAGS="--xla_gpu_per_fusion_autotune_cache_dir=$WORK/jax_autotune --xla_gpu_autotune_level=0"

# src/pixwake is gitignored (not distributed), so the clone has no simulator.
# Stage it from the copy kept on gbar.
mkdir -p src
cp -r $HOME/clusters_jobs/pixwake_src/pixwake src/
echo "[deims] staged pixwake: $(find src/pixwake -name '*.py' | wc -l) modules"

pixi install -e cuda --manifest-path pyproject.toml
pixi run -e cuda --manifest-path pyproject.toml python -c "import jax; print('jax', jax.__version__, 'devices', jax.devices())"

pixi run -e cuda --manifest-path pyproject.toml python scripts/run_dei_single_neighbor.py \
    --only-combined \
    --A $A \
    --n-starts $STARTS_PER_TASK \
    --seed-offset $SEED_OFFSET \
    --max-iter $MAX_ITER \
    --file-tag $TAG \
    --output-dir $OUTDIR
RC=$?

DEST=$HOME/clusters_results/$OUTDIR
mkdir -p $DEST
rsync -av $OUTDIR/ $DEST/

echo "[deims] DONE rc=$RC A=$A shard=$SHARD -> $DEST date=$(date)"
exit $RC
