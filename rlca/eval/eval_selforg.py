#!/usr/bin/env python3
"""
Eval: Self-organizing pattern creation across policies.

Evaluates DQN and baseline policies for their ability to create stable
self-organizing patterns (solitons) in Lenia across different update rules
and (action_cost, reward_target) settings.

Methods evaluated:
  dqn                  - Trained DQN agent
  dqn_no_params        - DQN with param features replaced by mean (ablation)
  noop                 - No-op baseline
  random               - Uniformly random policy
  mass_based_random    - Add/remove mass toward target, random location
  mass_based_proximity - Add/remove mass toward target, near living cells

For each (lenia_param, action_cost, reward_target):
1. Run the policy for max_steps (episode)
2. Continue running Lenia for n_post_steps without agent actions
3. Classify as stable iff `0 < final_mass < max_mass`
4. Save GIF videos for stable patterns (episode + post-episode)

Usage:
    python eval_selforg.py
    python eval_selforg.py --methods dqn noop random
    python eval_selforg.py --chunk_size 32   # limit GPU memory
"""

import os
import sys
import argparse

import numpy as np
import torch
from omegaconf import OmegaConf


from rlca.automata import Lenia
from rlca.train.dqn_lenia_mass import DEFAULT_CONFIG
from rlca.utils.paths import EXPERIMENTS_DIR

from rlca.eval.lib.env_factory import (
    load_all_params, make_automaton, build_eval_env,
    load_q_network, slice_params,
)
from rlca.eval.lib.runner import run_episode_preconfigured
from rlca.eval.lib.io_utils import CSVWriter, save_eval_config
from rlca.eval.lib.policies import METHODS
from rlca.eval.lib.gif_utils import frames_to_gif, center_on_mass, overlay_action_markers


def run_method_eval(
    args, cfg, method_name, policy_fn, q_network,
    all_params, params_list, action_costs, reward_targets,
    max_mass, device, dtype,
):
    """Run evaluation for one policy. Returns list of result dicts."""
    n_params = len(params_list)
    method_output_dir = os.path.join(args.output_dir, method_name)
    video_dir = os.path.join(method_output_dir, 'videos')
    os.makedirs(video_dir, exist_ok=True)

    csv_path = os.path.join(method_output_dir, 'results.csv')
    csv_header = [
        'param_idx', 'action_cost', 'reward_target', 'is_stable',
        'mass_final', 'mass_min_ever', 'mass_max_ever',
    ]

    all_results = []
    total_stable = 0
    chunk_size = args.chunk_size or n_params

    for chunk_start in range(0, n_params, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n_params)
        B = chunk_end - chunk_start
        print(f"\n  [{method_name}] Chunk params [{chunk_start}:{chunk_end}] (B={B})")

        chunk_params = slice_params(all_params, chunk_start, chunk_end)
        automaton = make_automaton(cfg.lenia.board_size, chunk_params, device)
        env = build_eval_env(cfg, automaton, batch_size=B, dtype=dtype)

        for ac in action_costs:
            for rt in reward_targets:
                print(f"    AC={ac:.3f}  RT={rt:.0f} ...", end='', flush=True)

                result = run_episode_preconfigured(
                    env, policy_fn, q_network, cfg,
                    frame_stack=cfg.env.frame_stack,
                    action_cost=ac, reward_target=rt,
                    soliton_check=True,
                    n_post_steps=args.n_post_steps,
                    max_mass=max_mass,
                    record_episode_grids=True,
                    record_frame_skip=args.frame_skip,
                )

                stable_in_chunk = 0

                with CSVWriter(csv_path, csv_header) as csv_out:
                    for b in range(B):
                        param_idx = chunk_start + b
                        mass_b = result.post_mass_trajectory[:, b]
                        mass_final = float(mass_b[-1])
                        mass_min_ever = float(mass_b.min())
                        mass_max_ever = float(mass_b.max())
                        is_stable = bool(result.is_soliton[b])

                        csv_out.writerow([
                            param_idx, ac, rt, is_stable,
                            f'{mass_final:.4f}', f'{mass_min_ever:.4f}', f'{mass_max_ever:.4f}',
                        ])
                        all_results.append({
                            'param_idx': param_idx,
                            'action_cost': ac,
                            'reward_target': rt,
                            'is_stable': is_stable,
                        })

                        if is_stable:
                            stable_in_chunk += 1
                            total_stable += 1
                            tag = f'param{param_idx:04d}_ac{ac:.2f}_rt{rt:03.0f}'

                            # Episode GIF: viridis state + magenta/cyan action markers
                            ep_grids = [g[b] for g in result.episode_grids]
                            ep_actions = (
                                [a[b] for a in result.episode_actions]
                                if result.episode_actions is not None else []
                            )
                            render_scale = args.render_scale
                            ep_rgb = overlay_action_markers(
                                ep_grids, ep_actions,
                                action_values=env.action_value.cpu().tolist(),
                                board_size=env.automaton.board_size,
                                action_radius=getattr(env, 'action_radius', None),
                                render_scale=render_scale,
                            )
                            frames_to_gif(ep_rgb,
                                          os.path.join(video_dir, f'{tag}_episode.gif'))

                            # Post-episode GIF (no agent actions → viridis only)
                            post_frames = [g[b] for g in result.post_grids]
                            frames_to_gif(post_frames,
                                          os.path.join(video_dir, f'{tag}_selforg.gif'),
                                          render_scale=render_scale)

                            # Centered post-episode GIF
                            centered = [center_on_mass(f) for f in post_frames]
                            frames_to_gif(centered,
                                          os.path.join(video_dir, f'{tag}_selforg_centered.gif'),
                                          render_scale=render_scale)

                            # Joint GIF (episode + post-episode subsampled)
                            post_rgb = overlay_action_markers(
                                post_frames, [], env.action_value.cpu().tolist(),
                                board_size=env.automaton.board_size,
                                render_scale=render_scale,
                            )
                            joint_rgb = (
                                ep_rgb[::args.joint_frame_skip]
                                + post_rgb[::args.joint_frame_skip]
                            )
                            frames_to_gif(joint_rgb,
                                          os.path.join(video_dir, f'{tag}_joint.gif'),
                                          duration=args.joint_duration)

                print(f" {stable_in_chunk}/{B} stable")

        del automaton, env
        torch.cuda.empty_cache()

    print(f"  [{method_name}] Done: {total_stable} stable → {csv_path}")
    return all_results


def generate_comparison_plots(methods_results, output_dir, n_params):
    """Bar charts comparing methods on soliton rate and parameter coverage."""
    import csv as csv_mod
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    CATEGORY_COLORS = {
        'agent': '#2563eb',     # blue
        'heuristic': '#d97706', # amber
        'baseline': '#6b7280',  # gray
    }

    # Compute metrics per method
    method_data = []
    for method_name, results in methods_results.items():
        stable = [r for r in results if r['is_stable']]
        total_episodes = len(results)
        sol_pct = 100.0 * len(stable) / total_episodes if total_episodes > 0 else 0.0
        unique_params = len(set(r['param_idx'] for r in stable))
        param_pct = 100.0 * unique_params / n_params if n_params > 0 else 0.0
        category = METHODS[method_name].get('category', 'baseline')
        method_data.append({
            'key': method_name,
            'label': METHODS[method_name]['label'],
            'soliton_pct': sol_pct,
            'param_pct': param_pct,
            'unique_params': unique_params,
            'total_episodes': total_episodes,
            'total_solitons': len(stable),
            'category': category,
            'color': CATEGORY_COLORS.get(category, '#6b7280'),
        })

    # Sort by soliton rate descending
    method_data.sort(key=lambda d: d['soliton_pct'], reverse=True)

    labels = [d['label'] for d in method_data]
    soliton_pct = [d['soliton_pct'] for d in method_data]
    param_pct = [d['param_pct'] for d in method_data]
    colors = [d['color'] for d in method_data]

    x = np.arange(len(method_data))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(7, len(method_data) * 1.4), 5))

    bars1 = ax.bar(x - width / 2, soliton_pct, width, label='Soliton rate (% episodes)',
                   color=colors, edgecolor='black', linewidth=0.6, alpha=0.9)
    bars2 = ax.bar(x + width / 2, param_pct, width, label=f'Rules with soliton (% of {n_params})',
                   color=colors, edgecolor='black', linewidth=0.6, alpha=0.5,
                   hatch='///')

    ax.bar_label(bars1, fmt='%.1f', padding=2, fontsize=8)
    ax.bar_label(bars2, fmt='%.1f', padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Percentage (%)', fontsize=11)
    ax.set_title('Self-Organizing Pattern Creation', fontsize=13, fontweight='bold')
    ax.set_ylim(0, min(max(soliton_pct + param_pct + [1]) * 1.2, 105))
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Category legend (colored patches)
    from matplotlib.patches import Patch
    seen = {}
    for d in method_data:
        if d['category'] not in seen:
            seen[d['category']] = d['color']
    cat_handles = [Patch(facecolor=c, edgecolor='black', linewidth=0.5,
                         label=cat.capitalize()) for cat, c in seen.items()]
    cat_legend = ax.legend(handles=cat_handles, fontsize=8, loc='upper center',
                           ncol=len(seen), framealpha=0.7, title='Category',
                           title_fontsize=8)
    ax.add_artist(cat_legend)
    # Re-add the metric legend below
    ax.legend(fontsize=9, loc='upper right')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'comparison.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plot → {plot_path}")

    # Summary CSV
    summary_path = os.path.join(output_dir, 'summary.csv')
    with open(summary_path, 'w', newline='') as f:
        w = csv_mod.writer(f)
        w.writerow(['method', 'label', 'category', 'total_episodes', 'total_solitons',
                     'soliton_pct', 'params_with_soliton'])
        for d in method_data:
            w.writerow([d['key'], d['label'], d['category'], d['total_episodes'],
                        d['total_solitons'], f'{d["soliton_pct"]:.2f}', d['unique_params']])
    print(f"Summary CSV → {summary_path}")


def run_eval(args):
    cfg = OmegaConf.merge(OmegaConf.create(DEFAULT_CONFIG), OmegaConf.load(args.config))
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))

    os.makedirs(args.output_dir, exist_ok=True)
    save_eval_config(args.output_dir, cfg, args)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.cuda else 'cpu')
    dtype = getattr(torch, cfg.dtype)
    print(f"Device: {device} | dtype: {dtype}")

    all_params, params_list = load_all_params(
        cfg.lenia.param_json_path,
        filter_quad4=cfg.lenia.param_filter_quad4,
        R_override=cfg.lenia.param_R_override,
        dt=cfg.lenia.dt,
        device=device,
    )
    n_params = len(params_list)

    if args.action_costs is not None:
        action_costs = args.action_costs
    elif cfg.training.eval_action_costs is not None:
        action_costs = list(cfg.training.eval_action_costs)
    else:
        action_costs = list(np.linspace(
            cfg.env.action_cost_range[0], cfg.env.action_cost_range[1], 5
        ))

    if args.reward_targets is not None:
        reward_targets = args.reward_targets
    elif cfg.training.get('eval_reward_targets') is not None:
        reward_targets = list(cfg.training.eval_reward_targets)
    else:
        rt_min = min(lo for lo, hi in cfg.env.reward_target_range)
        rt_max = max(hi for lo, hi in cfg.env.reward_target_range)
        reward_targets = list(np.linspace(rt_min, rt_max, 5))

    H, W = cfg.lenia.board_size
    grid_size = H * W
    if args.max_mass is not None:
        max_mass = args.max_mass
    else:
        max_mass = args.max_mass_frac * grid_size
        print(f"max_mass = {args.max_mass_frac} * {H}*{W} = {max_mass}")

    print(f"n_params={n_params} | action_costs={action_costs} | reward_targets={reward_targets}")
    print(f"Soliton check: mass after {args.n_post_steps} post-steps in (0, {max_mass})")

    q_network, _ = load_q_network(cfg, args.checkpoint, all_params, device, dtype)

    methods_to_run = args.methods if args.methods else list(METHODS.keys())

    methods_results = {}
    for method_name in methods_to_run:
        if method_name not in METHODS:
            print(f"Warning: unknown method '{method_name}', skipping")
            continue
        method_info = METHODS[method_name]
        print(f"\n{'='*60}")
        print(f"  Method: {method_name} — {method_info['label']}")
        print(f"{'='*60}")
        results = run_method_eval(
            args, cfg, method_name,
            method_info['policy'],
            q_network if method_info['needs_model'] else None,
            all_params, params_list, action_costs, reward_targets,
            max_mass, device, dtype,
        )
        methods_results[method_name] = results

    if len(methods_results) > 1:
        generate_comparison_plots(methods_results, args.output_dir, n_params)
    else:
        print("Only one method evaluated; skipping comparison plot.")

    print(f"\nAll done. Results in {args.output_dir}")


def main():
    default_run_dir = EXPERIMENTS_DIR / 'mass-best-run' / 'runs' / 'dqn_lenia_mass__mass_best_run__fresh-parody'
    default_config = str(default_run_dir / 'config.yaml')
    default_ckpt = None
    models_dir = default_run_dir / 'models'
    if models_dir.is_dir():
        ckpts = sorted(models_dir.glob('model_step_*.pth'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        if ckpts:
            default_ckpt = str(ckpts[-1])
    default_output = str(default_run_dir / 'eval_selforg')

    parser = argparse.ArgumentParser(
        description='Eval: Self-organizing pattern creation across policies'
    )
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--checkpoint', default=default_ckpt)
    parser.add_argument('--output_dir', default=default_output)
    parser.add_argument('--methods', nargs='+', default=None,
                        choices=list(METHODS.keys()),
                        help=f'Methods to run (default: all). Choices: {list(METHODS.keys())}')
    parser.add_argument('--action_costs', type=float, nargs='+', default=[0.1],
                        help='Action costs to evaluate (default: from config)')
    parser.add_argument('--reward_targets', type=float, nargs='+', default=[50, 100, 150, 200],
                        help='Reward targets to evaluate (default: from config)')
    parser.add_argument('--n_post_steps', type=int, default=5000,
                        help='Lenia steps after episode (default: 5000)')
    parser.add_argument('--frame_skip', type=int, default=5,
                        help='Save every Nth post-episode frame (default: 5)')
    parser.add_argument('--joint_frame_skip', type=int, default=3,
                        help='Keep every Nth frame in joint video (default: 3)')
    parser.add_argument('--joint_duration', type=int, default=50,
                        help='Milliseconds per frame in joint video (default: 50)')
    parser.add_argument('--max_mass', type=float, default=None,
                        help='Discard patterns whose mass ever exceeds this. '
                             'If unset, computed as --max_mass_frac * H * W.')
    parser.add_argument('--max_mass_frac', type=float, default=0.10,
                        help='Fallback fraction of board area used when --max_mass is unset.')
    parser.add_argument('--render_scale', type=int, default=4,
                        help='NN upscale factor for GIF frames (markers stay AA on top)')
    parser.add_argument('--chunk_size', type=int, default=None,
                        help='Max params per GPU batch (default: all at once)')
    parser.add_argument('--overrides', nargs='*', default=None,
                        help='OmegaConf dotlist overrides, e.g. env.max_steps=200')
    args = parser.parse_args()

    if not os.path.exists(args.config):
        raise FileNotFoundError(f'Config not found: {args.config}')
    if args.checkpoint is None or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    run_eval(args)


if __name__ == '__main__':
    main()
