#!/bin/bash
# DEI A=0.04 production seeds on a gbar GPU, 3D spacing enforced.
#
# Sophia gives each task ~3 slow CPU cores and a conservative solve there has
# run past 3 h. The same 660-turbine problem is the kind of dense batched work a
# V100 does well (and its fp64 is half-rate, which pixwake needs), so this
# measures the same task on GPU before deciding whether to migrate the campaign.
#
# Array size is set at submit time with -J; default here is a single seed.
#
#BSUB -J deigpu[1]
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=12GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -u /dev/null
#BSUB -o /zhome/5c/f/180689/clusters_logs/deigpu.%J.%I.out
#BSUB -e /zhome/5c/f/180689/clusters_logs/deigpu.%J.%I.err

set -euo pipefail

SEED=${LSB_JOBINDEX}
TOTAL_ITER=${TOTAL_ITER:-5000}
AVAL=${AVAL:-0.04}

WORK=/tmp/$LSB_JOBID.$LSB_JOBINDEX
mkdir -p $WORK/pixi_cache $WORK/pip_cache $WORK/rattler
export PIXI_CACHE_DIR=$WORK/pixi_cache
export RATTLER_CACHE_DIR=$WORK/rattler
export PIP_CACHE_DIR=$WORK/pip_cache
export PATH="$HOME/bin:$HOME/.pixi/bin:$PATH"

echo "[deigpu] seed=$SEED A=$AVAL iters=$TOTAL_ITER node=$(hostname) date=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd $WORK
git clone --depth 1 -b gbar-funwake https://github.com/kilojoules/cluster-tradeoffs.git repo
cd repo

export PIXI_NO_PROGRESS=true
mkdir -p $WORK/jax_cache $WORK/jax_autotune $WORK/tmp
export TMPDIR=$WORK/tmp
export JAX_COMPILATION_CACHE_DIR=$WORK/jax_cache
export XLA_FLAGS="--xla_gpu_per_fusion_autotune_cache_dir=$WORK/jax_autotune --xla_gpu_autotune_level=0"

# src/pixwake and the campaign scripts are not in the clone (the package is
# gitignored, and the campaign code was never pushed) - stage both from gbar.
mkdir -p src analysis/dei_tune_A${AVAL}
cp -r $HOME/clusters_jobs/pixwake_src/pixwake src/
cp $HOME/clusters_jobs/dei_scripts/*.py scripts/
cp $HOME/clusters_jobs/dei_params/tuned_params.json analysis/dei_tune_A${AVAL}/
echo "[deigpu] staged $(find src/pixwake -name '*.py' | wc -l) pixwake modules"

# hatchling selects files via .gitignore, which would drop the staged package.
if ! grep -q "tool.hatch.build" pyproject.toml; then
    printf '\n[tool.hatch.build]\nignore-vcs = true\n\n[tool.hatch.build.targets.wheel]\npackages = ["src/pixwake"]\n' >> pyproject.toml
fi

pixi install -e cuda --manifest-path pyproject.toml
pixi run -e cuda --manifest-path pyproject.toml python -c "import jax; print('jax', jax.__version__, jax.devices())"

echo "[deigpu] START $(date +%s)"
pixi run -e cuda --manifest-path pyproject.toml python -u scripts/run_dei_production.py \
    --seed $SEED \
    --A $AVAL \
    --total-iter $TOTAL_ITER \
    --params analysis/dei_tune_A${AVAL}/tuned_params.json \
    --output-dir analysis/dei_A${AVAL}_spaced
RC=$?
echo "[deigpu] END $(date +%s) rc=$RC"

DEST=$HOME/clusters_results/analysis/dei_A${AVAL}_spaced
mkdir -p $DEST
rsync -av analysis/dei_A${AVAL}_spaced/ $DEST/ || true

echo "[deigpu] DONE seed=$SEED rc=$RC date=$(date)"
exit $RC
