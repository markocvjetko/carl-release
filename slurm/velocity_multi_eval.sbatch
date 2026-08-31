#!/bin/bash
#SBATCH --job-name=velocity_multi_eval
#SBATCH --account=imi@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
# One task per (policy, eval) pair. Current manifest:
# 1 policy * 1 eval = 1 task -> indices 0..0
# Run `python -m rlca.eval.run_eval --manifest ... --list` to print the exact
# count and recommended --array value.
#SBATCH --array=0-0
#SBATCH --output=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/velocity-multi-eval/logs/eval_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/velocity-multi-eval/logs/eval_%A_%a.err

# ── Environment ──────────────────────────────────────────────────────
echo "Purging modules..."
module purge
echo "Loading python/3.11.5 module..."
module load python/3.11.5
echo "Loading cuda/12.8.0 module..."
module load cuda/12.8.0
echo "Modules loaded."
conda activate rlca
echo "conda activated"

export RLCA_DATA_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/data"
export RLCA_EXPERIMENTS_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments"

# Code lives on $WORK; results go to $SCRATCH.
PROJECT_ROOT="/lustre/fswork/projects/rech/imi/uix29qp/rlca"
MANIFEST="${PROJECT_ROOT}/rlca/eval/manifests/velocity_multi_eval.yaml"
OUTPUT_ROOT="${RLCA_EXPERIMENTS_DIR}/velocity-multi-eval/results"

mkdir -p "${RLCA_EXPERIMENTS_DIR}/velocity-multi-eval/logs"
mkdir -p "${OUTPUT_ROOT}"

cd "${PROJECT_ROOT}"
echo "Dispatching task ${SLURM_ARRAY_TASK_ID} from ${MANIFEST}"
python -m rlca.eval.run_eval \
    --manifest "${MANIFEST}" \
    --output-root "${OUTPUT_ROOT}" \
    --task-id "${SLURM_ARRAY_TASK_ID}"
