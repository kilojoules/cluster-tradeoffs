#!/bin/bash
# Re-score the spacing-enforced DEI layouts on the full 10-year time series.
#
# The OMAE runs optimize on the 24-bin rose but store AEP re-evaluated on the
# full series, so the rerun's binned-rose values are not comparable with theirs
# (on seed 1 the sign of regret flips between metrics). This pass adds
# aep_absent_ts / aep_present_ts to every stored layout.
#
# Evaluation only - no re-optimization - but the full series is 3653 cases
# against 24, which is ~75 s per layout on CPU. Each task takes a slice of the
# shards so the whole pool finishes in one wave.
#
#BSUB -J deiresc[1-20]%20
#BSUB -q gpuv100
#BSUB -R "select[gpu32gb]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 60
#BSUB -u /dev/null
#BSUB -o /zhome/5c/f/180689/clusters_logs/deiresc.%J.%I.out
#BSUB -e /zhome/5c/f/180689/clusters_logs/deiresc.%J.%I.err

set -uo pipefail

NTASK=20
AVAL=0.04
SRC=$HOME/clusters_results/analysis/dei_A${AVAL}_spaced

WORK=/tmp/$LSB_JOBID.$LSB_JOBINDEX
mkdir -p $WORK/pixi_cache $WORK/pip_cache $WORK/rattler
export PIXI_CACHE_DIR=$WORK/pixi_cache
export RATTLER_CACHE_DIR=$WORK/rattler
export PIP_CACHE_DIR=$WORK/pip_cache
export PATH="$HOME/bin:$HOME/.pixi/bin:$PATH"

echo "[deiresc] task=$LSB_JOBINDEX/$NTASK node=$(hostname) date=$(date)"
nvidia-smi --query-gpu=name --format=csv,noheader || true

cd $WORK
git clone --depth 1 -b gbar-funwake https://github.com/kilojoules/cluster-tradeoffs.git repo
cd repo

export PIXI_NO_PROGRESS=true
mkdir -p $WORK/jax_cache $WORK/tmp
export TMPDIR=$WORK/tmp
export JAX_COMPILATION_CACHE_DIR=$WORK/jax_cache
export XLA_FLAGS="--xla_gpu_autotune_level=0"

mkdir -p src work_shards
cp -r $HOME/clusters_jobs/pixwake_src/pixwake src/
cp $HOME/clusters_jobs/dei_scripts/*.py scripts/
if ! grep -q "tool.hatch.build" pyproject.toml; then
    printf '\n[tool.hatch.build]\nignore-vcs = true\n\n[tool.hatch.build.targets.wheel]\npackages = ["src/pixwake"]\n' >> pyproject.toml
fi

# take every NTASK-th shard so tasks never touch the same file
i=0
for f in $(ls $SRC/layouts_combined_s*.h5 2>/dev/null | sort); do
    if [ $(( i % NTASK )) -eq $(( LSB_JOBINDEX - 1 )) ]; then
        cp "$f" work_shards/
    fi
    i=$((i+1))
done
echo "[deiresc] took $(ls work_shards/*.h5 2>/dev/null | wc -l) of $i shards"

pixi install -e cuda --manifest-path pyproject.toml
pixi run -e cuda --manifest-path pyproject.toml python -c "import jax; print('jax', jax.__version__, jax.devices())"

pixi run -e cuda --manifest-path pyproject.toml python -u scripts/rescore_dei_full_ts.py \
    work_shards --A $AVAL
RC=$?

# copy back only on success; a partial pass must not overwrite good shards
if [ $RC -eq 0 ]; then
    rsync -a work_shards/ $SRC/
    echo "[deiresc] copied back $(ls work_shards/*.h5 | wc -l) shards"
else
    echo "[deiresc] rc=$RC - NOT copying back"
fi

echo "[deiresc] DONE task=$LSB_JOBINDEX rc=$RC date=$(date)"
exit $RC
