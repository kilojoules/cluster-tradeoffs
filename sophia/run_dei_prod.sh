#!/bin/bash
#SBATCH --partition=fatq,windfatq
#SBATCH --job-name="dei_prod"
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-399%60
#SBATCH --output=/work/users/juqu/cluster-tradeoffs/logs/dei_prod_%A_%a.out

# Stage 2: 400-start multistart of the DEI combined case, A=0.04, with the 3D
# minimum spacing the OMAE paper states in Eq. 9 actually enforced, under the
# tuned FunWake schedule.
#
# One seed per task: liberal solve (66 turbines, ~2 min) plus conservative
# solve (660 turbines, ~70 min at 5000 iterations). Each task writes its own
# one-seed shard, so tasks never contend; merge with scripts/merge_dei_layouts.py.
#
# fatq/windfatq (256 GB) because the 660-turbine XLA compile needs the memory -
# see commit 497513f.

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

# Serialised staging: concurrent tasks on one node otherwise clobber the same
# tarball and all end up without an interpreter (seen on job 4715449).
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

PARAMS=analysis/dei_tune_A0.04/tuned_params.json
if [ ! -f "${PARAMS}" ]; then
    echo "ERROR: ${PARAMS} missing - run the tuning sweep and collect_dei_tune.py first"
    exit 1
fi

echo "=== prod seed=${SLURM_ARRAY_TASK_ID} host=$(hostname) start=$(date) ==="

${PYTHON} -u scripts/run_dei_production.py \
    --seed "${SLURM_ARRAY_TASK_ID}" \
    --A 0.04 \
    --total-iter 5000 \
    --params "${PARAMS}" \
    --output-dir analysis/dei_A0.04_spaced
RC=$?

echo "=== exit=${RC} end=$(date) ==="
exit ${RC}
