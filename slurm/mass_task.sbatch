#!/bin/bash
#SBATCH --job-name=mass_task
#SBATCH --account=imi@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=18:59:00
#SBATCH --output=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-task-training/logs/mass_task.out
#SBATCH --error=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-task-training/logs/mass_task.err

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
export RLCA_EXPERIMENTS_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/mass-task-training"


mkdir -p "${RLCA_EXPERIMENTS_DIR}/logs"

python -m rlca.train.dqn_lenia_mass \
    --config "/lustre/fswork/projects/rech/imi/uix29qp/rlca/rlca/configs/config_mass_best.yaml"
