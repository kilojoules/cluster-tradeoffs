#!/bin/bash
# Calibration for run_dei_multistart.sh: one shard, two seeds, timed.
#
# The 150-task sizing is extrapolated from a laptop CPU measurement
# (~10.3 min per liberal+conservative seed pair). Run this first and read the
# per-seed time off the log before committing the full array.
#
#BSUB -J deicalib
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00
#BSUB -u /dev/null
#BSUB -o /zhome/5c/f/180689/clusters_logs/deicalib.%J.out
#BSUB -e /zhome/5c/f/180689/clusters_logs/deicalib.%J.err

set -euo pipefail

WORK=/tmp/deicalib.$LSB_JOBID
mkdir -p $WORK/pixi_cache $WORK/pip_cache $WORK/rattler
export PIXI_CACHE_DIR=$WORK/pixi_cache
export RATTLER_CACHE_DIR=$WORK/rattler
export PIP_CACHE_DIR=$WORK/pip_cache
export PATH="$HOME/bin:$HOME/.pixi/bin:$PATH"

echo "[calib] node=$(hostname) date=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd $WORK
git clone --depth 1 -b gbar-funwake https://github.com/kilojoules/cluster-tradeoffs.git repo
cd repo

export PIXI_NO_PROGRESS=true
mkdir -p $WORK/jax_cache $WORK/jax_autotune $WORK/tmp
export TMPDIR=$WORK/tmp
export JAX_COMPILATION_CACHE_DIR=$WORK/jax_cache
export XLA_FLAGS="--xla_gpu_per_fusion_autotune_cache_dir=$WORK/jax_autotune --xla_gpu_autotune_level=0"

mkdir -p src
cp -r $HOME/clusters_jobs/pixwake_src/pixwake src/
echo "[calib] staged pixwake: $(find src/pixwake -name '*.py' | wc -l) modules"

pixi install -e cuda --manifest-path pyproject.toml
pixi run -e cuda --manifest-path pyproject.toml python -c "import jax; print('jax', jax.__version__, 'devices', jax.devices())"

echo "[calib] START $(date +%s)"
/usr/bin/time -p pixi run -e cuda --manifest-path pyproject.toml \
    python scripts/run_dei_single_neighbor.py \
    --only-combined --A 0.04 --n-starts 2 --seed-offset 0 \
    --max-iter 500 --file-tag calib --output-dir analysis/dei_calib
echo "[calib] END $(date +%s)"

DEST=$HOME/clusters_results/analysis/dei_calib
mkdir -p $DEST
rsync -av analysis/dei_calib/ $DEST/
echo "[calib] DONE date=$(date)"
