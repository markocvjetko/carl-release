#!/bin/bash
#SBATCH --job-name=mass_multi_eval
#SBATCH --account=imi@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=18:59:00
# One task per (policy, eval) pair. Update --array when you add/remove policies
# or evals in the manifest: N_TASKS = len(policies) * len(evals).
# Run `python experiments/mass-best-run/eval/run_eval.py --manifest ... --list`
# to print the exact count and recommended --array value.
# Current manifest: 1 policy * 46 evals = 46 tasks -> indices 0..45
#SBATCH --array=0-45
#SBATCH --output=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-multi-eval/logs/eval_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-multi-eval/logs/eval_%A_%a.err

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
MANIFEST="${PROJECT_ROOT}/rlca/eval/manifests/mass_multi_eval.yaml"
OUTPUT_ROOT="${RLCA_EXPERIMENTS_DIR}/mass-multi-eval/results"

mkdir -p "${RLCA_EXPERIMENTS_DIR}/mass-multi-eval/logs"
mkdir -p "${OUTPUT_ROOT}"

cd "${PROJECT_ROOT}"
echo "Dispatching task ${SLURM_ARRAY_TASK_ID} from ${MANIFEST}"
python -m rlca.eval.run_eval \
    --manifest "${MANIFEST}" \
    --output-root "${OUTPUT_ROOT}" \
    --task-id "${SLURM_ARRAY_TASK_ID}"
