#!/bin/bash
#SBATCH --partition=windq,workq
#SBATCH --job-name="dei_tune"
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0-128%40
#SBATCH --output=/work/users/juqu/cluster-tradeoffs/logs/dei_tune_%A_%a.out

# Stage 1: Sobol sweep over the FunWake schedule for the DEI farm, A=0.04,
# 3D minimum spacing enforced. Task 0 is the published funwake_iter192
# reference; tasks 1..128 are Sobol points. Scored on the liberal problem
# (66 turbines), ~100 s per seed at 5000 iterations.
#
# No shared storage and no coordinator: each task writes its own JSON.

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
if [ ! -d "${LOCAL_ENV}" ]; then
    echo "Staging pixi env from tarball ($(hostname))..."
    cp "${WORKDIR}/pixi_env.tar" /tmp/pixi_env.tar
    tar xf /tmp/pixi_env.tar -C /tmp/
    mv /tmp/default "${LOCAL_ENV}"
    rm -f /tmp/pixi_env.tar
fi
PYTHON="${LOCAL_ENV}/bin/python"
export PYTHONHOME="${LOCAL_ENV}"

echo "=== tune index=${SLURM_ARRAY_TASK_ID} host=$(hostname) start=$(date) ==="

${PYTHON} -u scripts/run_dei_tune.py \
    --index "${SLURM_ARRAY_TASK_ID}" \
    --n-configs 128 \
    --n-seeds 3 \
    --total-iter 5000 \
    --A 0.04 \
    --output-dir analysis/dei_tune_A0.04

echo "=== exit=$? end=$(date) ==="
