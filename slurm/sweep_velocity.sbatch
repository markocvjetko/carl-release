#!/bin/bash
#SBATCH --job-name=sweep_velocity
#SBATCH --account=imi@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
##SBATCH --qos=qos_gpu-dev
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=18:59:00
#SBATCH --array=0-7
#SBATCH --output=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/logs/sweep_velocity_%a.out
#SBATCH --error=/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments/logs/sweep_velocity_%a.err

# ── Environment ──────────────────────────────────────────────────────
module purge
module load python/3.11.5
module load cuda/12.8.0
conda activate rlca

export RLCA_DATA_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/data"
export RLCA_EXPERIMENTS_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments"

# Ensure logs directory exists (SBATCH directives point here but SLURM won't create it)
mkdir -p "${RLCA_EXPERIMENTS_DIR}/logs"

# ── Sweep configuration ─────────────────────────────────────────────
STUDY_NAME="velocity_sweep_v1"
N_TRIALS=10  # per worker; total = 8 workers × 10 = 80 trials

# Soliton data lives in $RLCA_DATA_DIR/solitons_R18/
# The sweep script resolves paths.DATA_DIR from RLCA_DATA_DIR.

# Journal path and output_dir are resolved by Python via paths.py
# using RLCA_EXPERIMENTS_DIR. No need to pass them explicitly.
python -m rlca.sweep.sweep_velocity \
    --study_name "$STUDY_NAME" \
    --n_trials "$N_TRIALS"
