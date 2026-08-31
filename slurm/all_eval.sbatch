#!/bin/bash
#SBATCH --job-name=all_eval
#SBATCH --account=imi@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=18:59:00
# One task per (policy, eval) pair across BOTH manifests.
# Update --array whenever you add/remove evals or policies in either manifest.
# Quick check: bash slurm/all_eval.sbatch --list  (calls the dispatcher in dry-run)
# Current: mass (46) + velocity (1) = 47 tasks -> indices 0..46
#SBATCH --array=0-46
#SBATCH --output=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/all-eval/logs/eval_%A_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/all-eval/logs/eval_%A_%a.err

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

export RLCA_DATA_DIR="${RLCA_DATA_DIR:-/lustre/fsn1/projects/rech/imi/uix29qp/rlca/data}"
export RLCA_EXPERIMENTS_DIR="${RLCA_EXPERIMENTS_DIR:-/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments}"

# Code lives on $WORK; results go to $SCRATCH under a fresh subdir.
# Both env vars can be overridden locally for `--list` inspection:
#   PROJECT_ROOT=$PWD bash slurm/all_eval.sbatch --list
PROJECT_ROOT="${PROJECT_ROOT:-/lustre/fswork/projects/rech/imi/uix29qp/rlca}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RLCA_EXPERIMENTS_DIR}/all-eval/results}"

# Ordered list of manifests. Each manifest contributes len(policies) * len(evals)
# tasks to the global SLURM array. Add maze/etc. by appending more entries.
MANIFESTS=(
    "${PROJECT_ROOT}/rlca/eval/manifests/mass_multi_eval.yaml"
    "${PROJECT_ROOT}/rlca/eval/manifests/velocity_multi_eval.yaml"
)

mkdir -p "${RLCA_EXPERIMENTS_DIR}/all-eval/logs"
mkdir -p "${OUTPUT_ROOT}"

cd "${PROJECT_ROOT}"

# Discover the size of each manifest (cheap: just loads YAML + filesystem checks).
sizes=()
for m in "${MANIFESTS[@]}"; do
    n=$(python -c "from rlca.eval.lib.policy_manifest import load_manifest; print(load_manifest('${m}').n_tasks)")
    sizes+=("${n}")
done

# Print the global task table when invoked with --list (no SLURM context required).
if [[ "$1" == "--list" ]]; then
    cumulative=0
    echo "Global task layout (output root: ${OUTPUT_ROOT}):"
    for i in "${!MANIFESTS[@]}"; do
        m="${MANIFESTS[$i]}"
        n="${sizes[$i]}"
        end=$((cumulative + n - 1))
        echo "  [${cumulative}..${end}] ${m}"
        cumulative=$((cumulative + n))
    done
    total=${cumulative}
    echo "Total: ${total} tasks  ->  --array=0-$((total - 1))"
    exit 0
fi

# Map the global task id to (manifest, local task id).
task_id="${SLURM_ARRAY_TASK_ID}"
cumulative=0
chosen_manifest=""
local_id=""
for i in "${!MANIFESTS[@]}"; do
    n="${sizes[$i]}"
    if (( task_id < cumulative + n )); then
        chosen_manifest="${MANIFESTS[$i]}"
        local_id=$((task_id - cumulative))
        break
    fi
    cumulative=$((cumulative + n))
done

if [[ -z "${chosen_manifest}" ]]; then
    echo "Task id ${task_id} is out of range for the configured manifests." >&2
    exit 1
fi

echo "Dispatching task ${task_id} -> manifest=${chosen_manifest} local_id=${local_id}"
python -m rlca.eval.run_eval \
    --manifest "${chosen_manifest}" \
    --output-root "${OUTPUT_ROOT}" \
    --task-id "${local_id}"
