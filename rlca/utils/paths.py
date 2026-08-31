import os
from pathlib import Path

# Project root: go up from utils/ -> rlca/ -> ROOT
ROOT = Path(__file__).resolve().parents[2]

# Env-var overrides so the same code works on a cluster
# where data / experiments live on a scratch filesystem.
# Set RLCA_DATA_DIR and RLCA_EXPERIMENTS_DIR in your environment
# (e.g. in slurm/activate_jz_env.sh) to redirect to scratch.

DATA_DIR = Path(os.environ.get("RLCA_DATA_DIR", ROOT / "data"))
EXPERIMENTS_DIR = Path(os.environ.get("RLCA_EXPERIMENTS_DIR", ROOT / "experiments"))
RUNS_DIR = EXPERIMENTS_DIR / "runs"
SWEEPS_DIR = EXPERIMENTS_DIR / "sweeps"
LOGS_DIR = EXPERIMENTS_DIR / "logs"