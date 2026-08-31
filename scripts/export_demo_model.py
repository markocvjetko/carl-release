"""
Export the canonical mass-control DQN agent (`fresh-parody`) to ONNX so it can be
deployed *in the browser* (ONNX Runtime Web), running on the user's own hardware.

What this produces (written into the CARL companion-site repo by default):
  - agent_mass.onnx   : the trained Q-network (ConditionedUnet), opset 18
  - presets_mass.json  : known-good quad4 Lenia rules (mu, sigma, betas) for the demo
  - meta_mass.json     : everything the JS demo needs to build the obs/context exactly
                         (action values, radius, normalization ranges, context layout)

It also (a) verifies torch == onnxruntime parity and (b) runs a short greedy agent
rollout to confirm the exported model + the context layout actually steer the mass.

Run:  .venv/bin/python scripts/export_demo_model.py
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from rlca.automata.lenia import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_time_v3 import LeniaEnvTimev3
from rlca.environment.utils.wrappers import FrameStack
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.lenia_param_sampler import LeniaParamsSampler

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
RUN_DIR = "experiments/mass-best-run/runs/dqn_lenia_mass__mass_best_run__fresh-parody"
CKPT = os.path.join(RUN_DIR, "models", "model_step_1800000.pth")
CONFIG = os.path.join(RUN_DIR, "config.yaml")
PARAM_JSON = "data/lenia_params_diverse.json"

OUT_DIR = "demo_export"  # relative to repo root; point this at your companion-site's models/ dir if you have one
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cpu")  # export on CPU; the demo runs on CPU/WebGPU in-browser


# --------------------------------------------------------------------------------------
# Build env exactly like training, so conditioning_dim & context layout are authoritative
# --------------------------------------------------------------------------------------
cfg = OmegaConf.load(CONFIG)
dtype = torch.float32

params = BatchedLeniaParams(
    dt=torch.tensor([cfg.lenia.dt], device=device),
    R=torch.tensor([cfg.lenia.R], device=device),
    m=torch.tensor([cfg.lenia.m], device=device),
    s=torch.tensor([cfg.lenia.s], device=device),
    betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
)
board_size = tuple(cfg.lenia.board_size)
automaton = Lenia(board_size=board_size, params=params, device=device)

param_sampler = LeniaParamsSampler(
    json_path=PARAM_JSON,
    filter_quad4_only=cfg.lenia.param_filter_quad4,
    R_override=cfg.lenia.param_R_override,
)

env = LeniaEnvTimev3(
    automaton=automaton,
    batch_size=1,
    max_steps=cfg.env.max_steps,
    action_radius=cfg.env.action_radius,
    action_value=list(cfg.env.action_value),
    action_cost_range=tuple(cfg.env.action_cost_range),
    action_cost_changes=cfg.env.action_cost_changes,
    reward_target_range=[tuple(r) for r in cfg.env.reward_target_range],
    return_params=cfg.env.return_params,
    sparse_reward=cfg.env.sparse_reward,
    negative_reward=cfg.env.negative_reward,
    no_time=cfg.env.no_time,
    param_sampler=param_sampler,
    dtype=dtype,
)
K = cfg.env.frame_stack
env = FrameStack(env, k=K)

obs_space = env.observation_space()
conditioning_dim = obs_space["context_shape"][1]
in_ch = obs_space["shape"][1]
out_ch = len(cfg.env.action_value)
print(f"conditioning_dim={conditioning_dim}  input_channels={in_ch}  output_channels={out_ch}")
assert in_ch == K and out_ch == len(cfg.env.action_value)


# --------------------------------------------------------------------------------------
# Build model + load checkpoint
# --------------------------------------------------------------------------------------
q_net = ConditionedUnet(
    input_channels=in_ch,
    output_channels=out_ch,
    encoder_channels=list(cfg.model.encoder_channels),
    conditioning_dim=conditioning_dim,
    bottleneck_channels=cfg.model.bottleneck_channels,
    film_simple=cfg.model.film_simple,
    film_dim=cfg.model.film_dim,
).to(device, dtype)

state_dict = torch.load(CKPT, map_location=device)
if any(k.startswith("module.") for k in state_dict):
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
q_net.load_state_dict(state_dict)
q_net.eval()
n_params = sum(p.numel() for p in q_net.parameters())
print(f"loaded {CKPT}  ({n_params:,} params)")


# --------------------------------------------------------------------------------------
# ONNX export (dict input -> positional wrapper)
# --------------------------------------------------------------------------------------
class Wrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, state, context):
        return self.net({"state": state, "context": context})


wrapper = Wrapper(q_net).eval()
H, W = board_size
dummy_state = torch.zeros(1, in_ch, H, W, dtype=dtype)
dummy_ctx = torch.zeros(1, conditioning_dim, dtype=dtype)

onnx_path = os.path.join(OUT_DIR, "agent_mass.onnx")
torch.onnx.export(
    wrapper,
    (dummy_state, dummy_ctx),
    onnx_path,
    input_names=["state", "context"],
    output_names=["q"],
    opset_version=18,
    dynamo=False,
    dynamic_axes={
        "state": {0: "B", 2: "H", 3: "W"},
        "context": {0: "B"},
        "q": {0: "B", 2: "H", 3: "W"},
    },
)
print(f"wrote {onnx_path}  ({os.path.getsize(onnx_path)/1e6:.2f} MB)")


# --------------------------------------------------------------------------------------
# Parity check: torch vs onnxruntime
# --------------------------------------------------------------------------------------
import onnxruntime as ort

rng = np.random.default_rng(0)
ts = torch.from_numpy(rng.random((1, in_ch, H, W)).astype(np.float32))
tc = torch.from_numpy(rng.random((1, conditioning_dim)).astype(np.float32))
with torch.no_grad():
    ref = wrapper(ts, tc).numpy()
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
got = sess.run(["q"], {"state": ts.numpy(), "context": tc.numpy()})[0]
max_abs = np.abs(ref - got).max()
print(f"parity max|torch-onnx| = {max_abs:.3e}  (argmax match: {ref.argmax() == got.argmax()})")
assert max_abs < 1e-3, "ONNX parity failed"


# --------------------------------------------------------------------------------------
# Sanity rollout: drive mass to a target purely via the exported context layout in numpy
#   context = [time, target/200, cost/0.2, dt, R, m, s, b0,b1,b2,b3, n_beta]   (raw params)
# --------------------------------------------------------------------------------------
def build_context(step, target, cost, p):
    betas = list(p["beta"])[:4]
    betas = betas + [0.0] * (4 - len(betas))
    n_beta = float(len([b for b in p["beta"]]))
    rt_min, rt_max = env.env.reward_target_min, env.env.reward_target_max
    ac_min, ac_max = cfg.env.action_cost_range
    time = 0.0 if cfg.env.no_time else (step % cfg.env.max_steps) / cfg.env.max_steps
    return np.array([[
        time,
        (target - rt_min) / (rt_max - rt_min),
        (cost - ac_min) / (ac_max - ac_min),
        float(cfg.lenia.dt), float(cfg.lenia.param_R_override),
        float(p["mu"]), float(p["sigma"]),
        *betas, n_beta,
    ]], dtype=np.float32)


# pick one known-good preset, run the exported model as the agent for 150 steps
preset = {"mu": 0.15, "sigma": 0.015, "beta": [1.0, 0.75, 0.25, 0.75]}
sim_params = BatchedLeniaParams(
    dt=torch.tensor([cfg.lenia.dt]), R=torch.tensor([cfg.lenia.param_R_override]),
    m=torch.tensor([preset["mu"]]), s=torch.tensor([preset["sigma"]]),
    betas=[torch.tensor(preset["beta"])],
)
automaton.update_params(sim_params)
state = torch.zeros(1, 1, H, W)
frames = state.repeat(1, K, 1, 1)
action_value = list(cfg.env.action_value)
target = 120.0
for step in range(150):
    ctx = build_context(step, target, 0.1, preset)
    q = sess.run(["q"], {"state": frames.numpy(), "context": ctx})[0]  # (1,3,H,W)
    a = int(q.reshape(-1).argmax())
    at = a // (H * W)
    pos = a % (H * W)
    r, c = pos // W, pos % W
    # apply action (disk of radius action_radius)
    Ra = cfg.env.action_radius
    yy, xx = np.mgrid[-Ra:Ra + 1, -Ra:Ra + 1]
    disk = (yy ** 2 + xx ** 2) <= Ra ** 2
    delta = action_value[at]
    sn = state[0, 0].numpy().copy()
    for dy, dx in zip(yy[disk], xx[disk]):
        sn[(r + dy) % H, (c + dx) % W] = np.clip(sn[(r + dy) % H, (c + dx) % W] + delta, 0, 1)
    state[0, 0] = torch.from_numpy(sn)
    state = automaton.step(state)
    frames = torch.cat([frames[:, 1:], state], dim=1)
print(f"rollout: target={target:.0f}  final mass={state.sum().item():.1f}")


# --------------------------------------------------------------------------------------
# Dump presets + metadata for the demo
# --------------------------------------------------------------------------------------
with open(PARAM_JSON) as f:
    raw = json.load(f)
seen, presets = set(), []
for item in raw:
    p = item["params"]
    if p.get("func_k") != "quad4" or p.get("k_size", 0) <= 1:
        continue
    key = (round(p["mu"], 4), round(p["sigma"], 4), tuple(p["beta"]))
    if key in seen:
        continue
    seen.add(key)
    betas = [float(b) for b in p["beta"]]
    presets.append({
        "name": f"β={betas} · μ{p['mu']:.3f} · σ{p['sigma']:.3f}",
        "mu": float(p["mu"]), "sigma": float(p["sigma"]), "betas": betas,
    })
presets.sort(key=lambda d: (len(d["betas"]), d["mu"]))
with open(os.path.join(OUT_DIR, "presets_mass.json"), "w") as f:
    json.dump(presets, f, indent=1)
print(f"wrote presets_mass.json  ({len(presets)} unique quad4 rules)")

meta = {
    "task": "mass",
    "run": "fresh-parody (canonical mass run, Figs 2-6)",
    "checkpoint": os.path.basename(CKPT),
    "board_size": list(board_size),
    "kernel_R": float(cfg.lenia.param_R_override),
    "dt": float(cfg.lenia.dt),
    "frame_stack": K,
    "input_channels": in_ch,
    "output_channels": out_ch,
    "conditioning_dim": conditioning_dim,
    "action_value": action_value,
    "action_radius": cfg.env.action_radius,
    "max_steps": cfg.env.max_steps,
    "no_time": bool(cfg.env.no_time),
    "reward_target_range": [rt for rt in [list(r) for r in cfg.env.reward_target_range]],
    "reward_target_min": env.env.reward_target_min,
    "reward_target_max": env.env.reward_target_max,
    "action_cost_range": list(cfg.env.action_cost_range),
    "default_action_cost": 0.1,
    "default_preset": {"mu": preset["mu"], "sigma": preset["sigma"], "betas": preset["beta"]},
    "default_target_mass": 120.0,
    "context_layout": [
        "time (step/max_steps, or 0 if no_time)",
        "reward_target normalized to [min,max]",
        "action_cost normalized to range",
        "dt (raw)", "R (raw)", "mu (raw)", "sigma (raw)",
        "beta0", "beta1", "beta2", "beta3", "n_beta (raw count)",
    ],
}
with open(os.path.join(OUT_DIR, "meta_mass.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("wrote meta_mass.json")
print("DONE")
