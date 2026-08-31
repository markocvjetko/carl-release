#!/bin/bash
module purge
module load python/3.11.5
module load cuda/12.8.0
conda activate rlca

eval "$(conda shell.bash hook)"

export RLCA_DATA_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/data"
export RLCA_EXPERIMENTS_DIR="/lustre/fsn1/projects/rech/imi/uix29qp/rlca/experiments"
