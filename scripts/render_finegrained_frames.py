"""Render agent episodes as individual, fine-grained PNG frames.

A normal rollout merges the agent's intervention and the Lenia dynamics into a
single recorded frame: `env.step()` runs `_apply_action` immediately followed by
`_evolve_automaton`, and only the post-evolution state is saved. For paper
montages we want to see the two sub-steps separately:

    initial -> +action -> evolve -> +action -> evolve -> ...

This script loads a trained mass agent (e.g. fresh-parody / LeniaEnvTimev3) and,
for each combination of Lenia rule × reward-target × action-cost, runs a greedy
episode and writes one PNG per sub-step into a per-combo subfolder — handy for
generating many candidate examples to pick from. The "+action" frame carries the
anti-aliased action marker (green add / red remove, with the action-footprint
circle); the "evolve" frame is the clean dynamics result with no marker. Frames
are globally numbered so they sort in play order.

A "rule" is a Lenia parameter set (mu, sigma, beta) at the config's R, exactly
as in the `novel_rules` eval. Supply rules either from a params JSON
(data/lenia_params_diverse.json) via --rules-json + --rule-indices, or fall back
to the rule baked into the checkpoint's config.

Examples:
    # Single rule (from config), one rt/ac:
    python scripts/render_finegrained_frames.py \
        --checkpoint .../model_step_1800000.pth \
        --steps 40 --render-scale 6 --output-dir viz/finegrained_frames

    # Sweep 4 rules × 3 reward-targets × 2 action-costs (24 episodes):
    python scripts/render_finegrained_frames.py \
        --checkpoint .../model_step_1800000.pth \
        --rules-json data/lenia_params_diverse.json --rule-indices 0 3 7 12 \
        --target-masses 80 150 220 --action-costs 0.05 0.2 \
        --steps 40 --render-scale 6 --output-dir viz/rule_sweep
"""

import os
import json
import argparse
import yaml
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

from rlca.automata.lenia import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils import viz_style
from rlca.eval.lib.gif_utils import frames_to_gif


def load_config(checkpoint_path, config_path=None):
    if config_path is None:
        run_dir = os.path.dirname(os.path.dirname(checkpoint_path))
        config_path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config not found at {config_path}; pass --config explicitly."
        )
    with open(config_path, "r") as f:
        cfg_dict = yaml.unsafe_load(f)
    print(f"Loaded config from {config_path}")
    return OmegaConf.create(cfg_dict)


def build_env(cfg, device, rule=None):
    """Build a Lenia automaton + env, optionally overriding the rule params.

    `rule` is an optional dict with keys mu, sigma, beta (and optional R) that
    overrides the rule baked into the config — mirroring the `novel_rules` eval,
    which sweeps m=mu, s=sigma, betas at a fixed R.
    """
    dtype = getattr(torch, cfg.dtype)
    R = cfg.lenia.R
    m = cfg.lenia.m
    s = cfg.lenia.s
    betas = list(cfg.lenia.betas)
    if rule is not None:
        m = float(rule["mu"])
        s = float(rule["sigma"])
        betas = list(rule["beta"])
        if rule.get("R") is not None:
            R = float(rule["R"])

    params = BatchedLeniaParams(
        dt=torch.tensor([cfg.lenia.dt], device=device),
        R=torch.tensor([R], device=device),
        m=torch.tensor([m], device=device),
        s=torch.tensor([s], device=device),
        betas=[torch.tensor(betas, device=device)],
    )
    board_size = tuple(cfg.lenia.board_size)
    automaton = Lenia(board_size=board_size, params=params, device=device)

    env = LeniaEnvTimev3(
        automaton=automaton,
        batch_size=1,
        max_steps=100_000,
        action_radius=cfg.env.action_radius,
        action_value=list(cfg.env.action_value),
        action_cost_range=tuple(cfg.env.action_cost_range),
        action_cost_changes=cfg.env.action_cost_changes,
        reward_target_range=tuple(tuple(iv) for iv in cfg.env.reward_target_range),
        return_params=getattr(cfg.env, "return_params", False),
        sparse_reward=getattr(cfg.env, "sparse_reward", False),
        negative_reward=getattr(cfg.env, "negative_reward", False),
        no_time=getattr(cfg.env, "no_time", False),
        dtype=dtype,
    )
    return env, automaton


def build_model(cfg, env, checkpoint_path, device):
    dtype = getattr(torch, cfg.dtype)
    frame_stack_k = getattr(cfg.env, "frame_stack", 4)
    obs_space = env.observation_space()
    conditioning_dim = obs_space["context_shape"][1]
    q_network = ConditionedUnet(
        input_channels=frame_stack_k,
        output_channels=len(cfg.env.action_value),
        encoder_channels=list(cfg.model.encoder_channels),
        conditioning_dim=conditioning_dim,
        bottleneck_channels=cfg.model.bottleneck_channels,
        film_simple=cfg.model.film_simple,
        film_dim=cfg.model.film_dim,
    ).to(device, dtype)

    state_dict = torch.load(checkpoint_path, map_location=device)
    if any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    q_network.load_state_dict(state_dict)
    q_network.eval()
    print(f"Loaded model from {checkpoint_path}")
    return q_network, frame_stack_k


def state_to_rgb(automaton, state, render_scale):
    """Clean grayscale -> RGB via the shared state cmap, NN-upscaled."""
    raw = automaton.draw(state, return_first=True)
    if raw.ndim == 3 and raw.shape[-1] == 1:
        gray = raw[..., 0]
    elif raw.ndim == 3 and raw.shape[-1] == 3:
        gray = raw.mean(axis=-1)
    else:
        gray = raw
    rgb = viz_style.apply_state_cmap(np.clip(gray, 0.0, 1.0))
    if render_scale > 1:
        rgb = viz_style.upscale_nn(rgb, render_scale).copy()
    return rgb


def save_png(rgb, path):
    arr = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def decode_action(action_item, board_size):
    H, W = board_size
    grid = H * W
    atype = action_item // grid
    flat = action_item % grid
    return atype, flat // W, flat % W


def render_episode(env, automaton, q_network, frame_stack_k, out_dir,
                   steps, render_scale, target_mass, action_cost, seed,
                   save_gif=True, gif_duration=120):
    """Run one greedy episode, dumping fine-grained PNGs into `out_dir`.

    Reseeds before reset so a given (seed) reproduces the same initial board,
    letting rt/ac be the only variable across a sweep for the same rule.
    """
    os.makedirs(out_dir, exist_ok=True)
    board_size = tuple(automaton.board_size)
    H, W = board_size

    torch.manual_seed(seed)
    np.random.seed(seed)

    obs, _ = env.reset()
    if action_cost is not None:
        env.action_cost.fill_(action_cost)
    if target_mass is not None:
        env.reward_target.fill_(target_mass)
    context = env._get_context()
    rt = env.reward_target[0].item()
    ac = env.action_cost[0].item()

    frame_buf = obs["state"].repeat(1, frame_stack_k, 1, 1)

    manifest = []
    gif_frames = []
    idx = 0

    def emit(rgb, phase, action=None):
        nonlocal idx
        fname = f"f{idx:04d}_{phase}.png"
        save_png(rgb, os.path.join(out_dir, fname))
        gif_frames.append(np.clip(rgb, 0.0, 1.0).astype(np.float32))
        line = f"{fname}\tstate.sum={float(env.state.sum()):.2f}"
        if action is not None:
            atype, row, col = decode_action(action, board_size)
            aval = env.action_value[atype].item()
            line += f"\taction_type={atype}({aval:+.2f})\trow={row}\tcol={col}"
        manifest.append(line)
        idx += 1

    emit(state_to_rgb(automaton, env.state, render_scale), "initial")

    action_radius = float(env.action_radius)
    for _ in range(steps):
        with torch.no_grad():
            q_values = q_network({"state": frame_buf, "context": context})
            action = torch.argmax(q_values.reshape(1, -1), dim=1).unsqueeze(1)
        action_item = int(action[0].item())
        atype, row, col = decode_action(action_item, board_size)
        aval = env.action_value[atype].item()

        # Sub-step A: apply intervention only (no dynamics yet).
        env.state, _ = env._apply_action(env.state, action)
        rgb = state_to_rgb(automaton, env.state, render_scale)
        if abs(aval) >= 1e-6:  # skip marker for no-op
            viz_style.draw_action_marker(
                rgb,
                row * render_scale + render_scale // 2,
                col * render_scale + render_scale // 2,
                viz_style.action_color(aval),
                action_radius=action_radius * render_scale,
                board_size=rgb.shape[:2],
                with_circle=True,
            )
        emit(rgb, "action", action=action_item)

        # Sub-step B: evolve the automaton (Lenia dynamics).
        env.state, _ = env._evolve_automaton(env.state)
        emit(state_to_rgb(automaton, env.state, render_scale), "evolve")

        new_obs = env._get_obs(env.state)
        frame_buf = torch.cat([frame_buf[:, 1:, :, :], new_obs], dim=1)

    with open(os.path.join(out_dir, "frames_manifest.tsv"), "w") as f:
        f.write(f"# reward_target={rt:.2f} action_cost={ac:.4f} steps={steps} "
                f"render_scale={render_scale} board={H}x{W}\n")
        f.write("\n".join(manifest) + "\n")

    if save_gif:
        # Frames are already RGB and upscaled, so disable cmap/scale here.
        gif_path = os.path.join(out_dir, "episode.gif")
        frames_to_gif(gif_frames, gif_path, duration=gif_duration,
                      colormap=False, render_scale=1)
    print(f"  [{out_dir}] {idx} frames  rt={rt:.1f} ac={ac:.3f}")
    return rt, ac


def load_rules(args):
    """Return a list of (label, rule-dict-or-None) to sweep."""
    if args.rules_json is None:
        return [("config_rule", None)]
    with open(args.rules_json) as f:
        entries = json.load(f)
    indices = args.rule_indices if args.rule_indices else list(range(len(entries)))
    rules = []
    for i in indices:
        p = entries[i]["params"]
        rule = {"mu": p["mu"], "sigma": p["sigma"], "beta": p["beta"]}
        if args.rule_R is not None:
            rule["R"] = args.rule_R
        label = f"rule{i:03d}_mu{p['mu']:.3f}_sigma{p['sigma']:.4f}"
        rules.append((label, rule))
    return rules


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="Path to model .pth")
    ap.add_argument("--config", default=None, help="config.yaml (inferred if omitted)")
    ap.add_argument("--output-dir", default="viz/finegrained_frames_11",
                    help="Root folder; one subfolder per rule×rt×ac combo")
    ap.add_argument("--steps", type=int, default=300,
                    help="Number of agent steps to render (each = 2 frames)")
    ap.add_argument("--render-scale", type=int, default=6,
                    help="Nearest-neighbor upscale factor for crisp paper frames")
    ap.add_argument("--rules-json", default="data/lenia_params_diverse.json",
                    help="Lenia params JSON (e.g. data/lenia_params_diverse.json). "
                         "Omit to use the rule from the checkpoint config.")
    ap.add_argument("--rule-indices", type=int, nargs="*", default=[74, 83],
                    help="Indices into --rules-json (default: all)")
    ap.add_argument("--rule-R", type=float, default=14,
                    help="Override Lenia R for swept rules (default: config R)")
    ap.add_argument("--target-masses", type=float, nargs="*", default=[225, 250, 275],
                    help="Reward targets (rt) to sweep; default: env-sampled value")
    ap.add_argument("--action-costs", type=float, nargs="*", default=[0.2, 0.5, 0.8, 1.0],
                    help="Action costs (ac) to sweep; default: env default")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--no-gif", action="store_true",
                    help="Skip writing the per-episode episode.gif")
    ap.add_argument("--gif-duration", type=int, default=20,
                    help="Per-frame duration in ms for episode.gif (default: 120)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.checkpoint, args.config)


    for seed in range(0, 1):
        args.seed = seed
        cfg = load_config(args.checkpoint, args.config)
        rules = load_rules(args)
        rts = args.target_masses if args.target_masses else [None]
        acs = args.action_costs if args.action_costs else [None]

        # Build the model once (architecture is rule-independent); reuse a throwaway
        # env to resolve obs/context dims.
        probe_env, _ = build_env(cfg, device, rule=rules[0][1])
        q_network, frame_stack_k = build_model(cfg, probe_env, args.checkpoint, device)

        os.makedirs(args.output_dir, exist_ok=True)
        n = 0
        for rlabel, rule in rules:
            env, automaton = build_env(cfg, device, rule=rule)
            for rt in rts:
                for ac in acs:
                    sub = rlabel
                    if rt is not None:
                        sub += f"_rt{rt:g}"
                    if ac is not None:
                        sub += f"_ac{ac:g}"
                    out_dir = os.path.join(args.output_dir, sub + "_seed" + str(seed))
                    render_episode(env, automaton, q_network, frame_stack_k,
                                out_dir, args.steps, args.render_scale,
                                rt, ac, args.seed,
                                save_gif=not args.no_gif,
                                gif_duration=args.gif_duration)
                    n += 1

        print(f"\nDone: {n} episode(s) ({len(rules)} rules × {len(rts)} rt × "
            f"{len(acs)} ac) under {args.output_dir}/")


if __name__ == "__main__":
    main()

