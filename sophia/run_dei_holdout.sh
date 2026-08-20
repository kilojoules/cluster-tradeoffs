#!/bin/bash
#SBATCH --partition=windq,workq
#SBATCH --job-name="dei_hold"
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3
#SBATCH --output=/work/users/juqu/cluster-tradeoffs/logs/dei_hold_%A_%a.out

# Stage 1b: re-score the sweep's top-3 plus the published reference on 12 seeds
# that none of them were selected on.
#
# The sweep's winner beat funwake_iter192 by +12.1 GWh, but that is 1.4 sigma
# against a 3-seed standard error of ~8.6 GWh, and it is the maximum of 123
# noisy draws. Selecting on 3 seeds and reporting the same 3 seeds is a
# winner's curse; these 12 held-out seeds are the actual test.

. ~/.bashrc
set -u

export JAX_ENABLE_X64=True
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

WORKDIR=/work/users/juqu/cluster-tradeoffs
cd "${WORKDIR}"
mkdir -p logs

LOCAL_ENV=/tmp/pixi_env
exec 9>/tmp/pixi_env.lock
flock 9
if [ ! -x "${LOCAL_ENV}/bin/python" ]; then
    echo "Staging pixi env from tarball ($(hostname))..."
    rm -rf "${LOCAL_ENV}" /tmp/default
    cp "${WORKDIR}/pixi_env.tar" "/tmp/pixi_env.$$.tar"
    tar xf "/tmp/pixi_env.$$.tar" -C /tmp/
    rm -f "/tmp/pixi_env.$$.tar"
    mv /tmp/default "${LOCAL_ENV}"
fi
flock -u 9
exec 9>&-

PYTHON="${LOCAL_ENV}/bin/python"
export PYTHONHOME="${LOCAL_ENV}"
if [ ! -x "${PYTHON}" ]; then
    echo "ERROR: env staging failed on $(hostname)"
    exit 1
fi

# index 0 is the published schedule; the rest are the sweep's top three
CANDIDATES=(0 77 31 47)
IDX=${CANDIDATES[${SLURM_ARRAY_TASK_ID}]}

echo "=== holdout candidate=${IDX} host=$(hostname) start=$(date) ==="

${PYTHON} -u scripts/run_dei_tune.py \
    --index "${IDX}" \
    --n-configs 128 \
    --n-seeds 12 \
    --seed-base 90000 \
    --tag holdout \
    --total-iter 5000 \
    --A 0.04 \
    --output-dir analysis/dei_tune_A0.04
RC=$?

echo "=== exit=${RC} end=$(date) ==="
exit ${RC}
