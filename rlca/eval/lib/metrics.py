"""Metric computation for evaluation results."""

import numpy as np
from .runner import EpisodeResult


def compute_episode_metrics(result: EpisodeResult, reward_target: float) -> dict:
    """Compute per-episode metrics from an EpisodeResult.

    Primary metric: time-averaged mass error = mean_t(|M_t - tau|) for each batch element.

    Args:
        result: EpisodeResult from run_episode.
        reward_target: The target mass value (tau).

    Returns:
        dict with arrays of shape (B,) for per-element metrics and scalar aggregates.
    """
    # mass_trajectory: (T, B)
    mass_error_per_step = np.abs(result.mass_trajectory - reward_target)  # (T, B)
    time_avg_mass_error = mass_error_per_step.mean(axis=0)  # (B,)

    num_action_types = result.action_type_counts.shape[1]
    total_actions = result.action_type_counts.sum(axis=1)  # (B,)
    noop_counts = result.action_type_counts[:, -1]          # (B,)
    non_noop_counts = total_actions - noop_counts            # (B,)

    noop_frac = np.where(total_actions > 0, noop_counts / total_actions, 0.0)
    action_rate = 1.0 - noop_frac  # (B,)

    # Action efficiency: mean error per non-noop action.
    # Lower = each action is more efficient at keeping error down.
    with np.errstate(invalid='ignore', divide='ignore'):
        action_efficiency = np.where(
            non_noop_counts > 0,
            time_avg_mass_error / non_noop_counts,
            0.0,
        )  # (B,)

    metrics = {
        'time_avg_mass_error': time_avg_mass_error,     # (B,)
        'episode_return': result.episode_return,          # (B,)
        'final_mass': result.final_mass,                  # (B,)
        'noop_frac': noop_frac,                           # (B,)
        'action_rate': action_rate,                        # (B,)
        'non_noop_count': non_noop_counts,                 # (B,)
        'action_efficiency': action_efficiency,            # (B,)
    }

    if result.is_soliton is not None:
        metrics['is_soliton'] = result.is_soliton.astype(np.float32)  # (B,)
        metrics['soliton_pct'] = float(result.is_soliton.mean() * 100)

    return metrics


def aggregate_metrics(per_element: dict) -> dict:
    """Aggregate per-element metrics (B,) to scalar statistics.

    Args:
        per_element: dict from compute_episode_metrics.

    Returns:
        dict with mean/std for each metric.
    """
    return {
        'mean_mass_error': float(per_element['time_avg_mass_error'].mean()),
        'std_mass_error': float(per_element['time_avg_mass_error'].std()),
        'mean_return': float(per_element['episode_return'].mean()),
        'std_return': float(per_element['episode_return'].std()),
        'mean_noop_frac': float(per_element['noop_frac'].mean()),
    }
