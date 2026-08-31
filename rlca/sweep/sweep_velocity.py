"""
Distributed hyperparameter sweep for DQN on Lenia velocity-direction task.

Uses Optuna with JournalStorage for distributed optimization.
Multiple SLURM array jobs can run this script concurrently,
sharing progress via a journal file on the shared filesystem.

Usage:
    # Local test (single trial, short)
    python -m rlca.sweep.sweep_velocity --n_trials 1

    # Full sweep on cluster
    sbatch slurm/sweep_velocity.sbatch
"""

import os
import argparse
import traceback

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from omegaconf import OmegaConf

from rlca.train.dqn_lenia_velocity_v3 import train, DEFAULT_CONFIG
from rlca.utils import paths

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_STUDY_NAME = "velocity_sweep_v1"
DEFAULT_N_TRIALS = 10
WANDB_PROJECT = "dqn_lenia_velocity_sweep"


# ============================================================================
# HYPERPARAMETER SPACE DEFINITION
# ============================================================================

def suggest_hyperparameters(trial: optuna.Trial, cfg):
    """
    Suggest hyperparameters for the trial and update cfg in-place.

    Same ranges as the mass sweep that produced mass-best-run.

    TIER 1 (High Impact): learning_rate, gamma, exploration_fraction, total_timesteps
    TIER 2 (Medium Impact): batch_size, tau, target_network_frequency, buffer_size
    """

    # === TIER 1: High Impact ===
    OmegaConf.update(cfg, "training.total_timesteps",
                     trial.suggest_categorical("total_timesteps", [200000, 400000, 600000, 1000000, 2000000]))
    OmegaConf.update(cfg, "training.learning_rate",
                     trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True))
    OmegaConf.update(cfg, "training.gamma",
                     trial.suggest_float("gamma", 0.95, 0.999))
    OmegaConf.update(cfg, "training.exploration_fraction",
                     trial.suggest_float("exploration_fraction", 0.1, 0.6))

    # === TIER 2: Medium Impact ===
    OmegaConf.update(cfg, "training.batch_size",
                     trial.suggest_categorical("batch_size", [32, 64, 128, 256]))
    OmegaConf.update(cfg, "training.tau",
                     trial.suggest_float("tau", 0.8, 1.0))
    OmegaConf.update(cfg, "training.target_network_frequency",
                     trial.suggest_categorical("target_network_frequency", [8000, 16000]))
    OmegaConf.update(cfg, "training.buffer_size",
                     trial.suggest_categorical("buffer_size", [50000, 100000, 150000, 200000]))

    return cfg


# ============================================================================
# OBJECTIVE FUNCTION
# ============================================================================

def objective(trial: optuna.Trial, config_path: str | None = None) -> float:
    """
    Optuna objective function for hyperparameter optimization.

    Returns:
        float: final_avg_return (higher is better)
    """
    cfg = OmegaConf.create(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
        print(f"Loaded base config from {config_path}")

    # Set soliton data dir from paths.DATA_DIR if not already set
    if cfg.lenia.soliton_data_dir is None:
        cfg.lenia.soliton_data_dir = str(paths.DATA_DIR / "solitons_R18")

    # Sweep metadata
    slurm_task_id = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    cfg.exp_name = f"{trial.study.study_name}_trial{trial.number}_task{slurm_task_id}"
    cfg.wandb_project_name = WANDB_PROJECT
    cfg.wandb_group = trial.study.study_name
    cfg.use_wandb = True
    cfg.wandb_mode = "offline"
    cfg.save_model = False
    cfg.seed = cfg.seed + trial.number

    # Apply hyperparameter suggestions
    cfg = suggest_hyperparameters(trial, cfg)

    # Eval 10 times, evenly spaced across training
    OmegaConf.update(cfg, "training.eval_frequency", cfg.training.total_timesteps // 10)

    try:
        metrics = train(cfg)
        trial.set_user_attr("avg_return", metrics["avg_return"])
        trial.set_user_attr("final_avg_return", metrics["final_avg_return"])
        return metrics["final_avg_return"]
    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        traceback.print_exc()
        raise optuna.TrialPruned()


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Distributed hyperparameter sweep for DQN Lenia velocity-direction"
    )
    default_journal_path = str(paths.SWEEPS_DIR / f"{DEFAULT_STUDY_NAME}_journal.log")

    parser.add_argument("--study_name", type=str, default=DEFAULT_STUDY_NAME)
    parser.add_argument("--journal_path", type=str, default=default_journal_path)
    parser.add_argument("--n_trials", type=int, default=DEFAULT_N_TRIALS)
    parser.add_argument("--config", type=str, default=None,
                        help="Path to base config YAML file (optional)")
    cli_args = parser.parse_args()

    # Ensure journal directory exists
    journal_dir = os.path.dirname(cli_args.journal_path)
    if journal_dir:
        os.makedirs(journal_dir, exist_ok=True)

    storage = JournalStorage(JournalFileBackend(file_path=cli_args.journal_path))

    study = optuna.create_study(
        study_name=cli_args.study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
    )

    print("=" * 60)
    print(f"Starting optimization")
    print(f"  Study name: {cli_args.study_name}")
    print(f"  Journal path: {cli_args.journal_path}")
    print(f"  Base config: {cli_args.config}")
    print(f"  N trials: {cli_args.n_trials}")
    print(f"  SLURM array task ID: {os.environ.get('SLURM_ARRAY_TASK_ID', 'N/A')}")
    print("=" * 60)

    study.optimize(
        lambda trial: objective(trial, config_path=cli_args.config),
        n_trials=cli_args.n_trials,
    )

    print("\n" + "=" * 60)
    print("Best trial so far:")
    print(f"  Value (final_avg_return): {study.best_trial.value:.4f}")
    print("  Params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")
    print("=" * 60)


if __name__ == "__main__":
    main()
