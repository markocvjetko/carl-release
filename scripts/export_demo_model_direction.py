"""
Export the canonical soliton-direction DQN agent (`velocity_v3` / `immediate-hypothesis`)
to ONNX so it can be deployed *in the browser* (ONNX Runtime Web), running on the user's
own hardware. This is the agent used in the paper's "Soliton Direction Task" and reused,
unmodified, for the "Human-in-the-Loop" maze experiment: the agent has no notion of a
maze, it only ever perceives the raw Lenia grid + a (time, dy, dx, action_cost) context,
exactly like at training time. The maze walls are applied *outside* the agent, by zeroing
grid cells at wall positions after each step (see rlca/environment/lenia/lenia_env_maze.py
for the analogous logic, and scripts/interactive_maze_agent_demo.py for the reference
desktop demo this export/port is based on).

What this produces (written into the CARL companion-site repo by default):
  - agent_direction.onnx    : the trained Q-network (ConditionedUnet), opset 18
  - solitons_direction.json : the 48-soliton bank (params + cropped initial states) the
                               agent was trained on, for the demo's soliton picker
  - meta_direction.json     : everything the JS demo needs to build the obs/context
                               exactly (action values, radius, context layout, etc.)

It also (a) verifies torch == onnxruntime parity and (b) runs a short open-field greedy
rollout to confirm the exported model actually steers a soliton toward a fixed direction.

Run:  .venv/bin/python scripts/export_demo_model_direction.py
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from rlca.automata.lenia import BatchedLeniaParams, Lenia
from rlca.environment.lenia.lenia_env_time_velocity_v3 import LeniaEnvTimeVelocityV3
from rlca.environment.utils.wrappers import FrameStack
from rlca.nn.conditioned_unet import ConditionedUnet
from rlca.utils.soliton_param_sampler import SolitonParamSampler

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
RUN_DIR = "experiments/dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head"
CKPT = os.path.join(RUN_DIR, "models", "model_step_850000.pth")
CONFIG = os.path.join(RUN_DIR, "config.yaml")

OUT_DIR = "demo_export"  # relative to repo root; point this at your companion-site's models/ dir if you have one
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cpu")  # export on CPU; the demo runs on CPU/WebGPU in-browser


# --------------------------------------------------------------------------------------
# Build env exactly like training, so conditioning_dim & context layout are authoritative
# --------------------------------------------------------------------------------------
cfg = OmegaConf.load(CONFIG)
dtype = torch.float32
board_size = tuple(cfg.lenia.board_size)

params = BatchedLeniaParams(
    dt=torch.tensor([cfg.lenia.dt], device=device),
    R=torch.tensor([cfg.lenia.R], device=device),
    m=torch.tensor([cfg.lenia.m], device=device),
    s=torch.tensor([cfg.lenia.s], device=device),
    betas=[torch.tensor(list(cfg.lenia.betas), device=device)],
)
automaton = Lenia(board_size=board_size, params=params, device=device)

env = LeniaEnvTimeVelocityV3(
    automaton=automaton,
    batch_size=1,
    max_steps=cfg.env.max_steps,
    action_radius=cfg.env.action_radius,
    action_value=list(cfg.env.action_value),
    action_cost_range=tuple(cfg.env.action_cost_range),
    action_cost_changes=cfg.env.action_cost_changes,
    window_size=cfg.env.window_size,
    mass_penalty_weight=cfg.env.mass_penalty_weight,
    dtype=dtype,
    param_sampler=None,  # we handle soliton sampling ourselves below
    biased_sample=cfg.env.biased_sample,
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

onnx_path = os.path.join(OUT_DIR, "agent_direction.onnx")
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
# Soliton bank: load all 48 (params, initial-state) pairs, crop to bounding box, dump JSON
# --------------------------------------------------------------------------------------
sampler = SolitonParamSampler(data_dir=cfg.lenia.soliton_data_dir)  # mode="train", no holdout -> all 48

bank = []
for e in sampler.entries:
    state = np.asarray(e["state"], dtype=np.float32)
    ys, xs = np.nonzero(state > 1e-4)
    margin = 3
    y0 = max(0, int(ys.min()) - margin)
    y1 = min(state.shape[0], int(ys.max()) + margin + 1)
    x0 = max(0, int(xs.min()) - margin)
    x1 = min(state.shape[1], int(xs.max()) + margin + 1)
    crop = state[y0:y1, x0:x1]

    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    m = crop.sum()
    com_row = float((crop * yy).sum() / m)
    com_col = float((crop * xx).sum() / m)

    bank.append({
        "name": e["name"],
        "mu": float(e["mu"]),
        "sigma": float(e["sigma"]),
        "betas": [float(b) for b in e["beta"]],
        "R": int(e["k_size"]) // 2,
        "h": int(crop.shape[0]),
        "w": int(crop.shape[1]),
        "com_row": round(com_row, 3),
        "com_col": round(com_col, 3),
        "mass": round(float(m), 3),
        "state": [[round(float(v), 4) for v in row] for row in crop],
    })

bank.sort(key=lambda d: (len(d["betas"]), d["mu"]))
with open(os.path.join(OUT_DIR, "solitons_direction.json"), "w") as f:
    json.dump(bank, f, separators=(",", ":"))
sizes = [b["h"] * b["w"] for b in bank]
print(f"wrote solitons_direction.json  ({len(bank)} solitons, "
      f"crop cells min/mean/max = {min(sizes)}/{sum(sizes)/len(sizes):.0f}/{max(sizes)})")


# --------------------------------------------------------------------------------------
# Sanity rollout: open field (no maze), one soliton, fixed target direction -- confirm the
# exported context layout actually steers the soliton via cumulative toroidal displacement
# (same quantity the training reward is computed from).
# --------------------------------------------------------------------------------------
entry = sampler.entries[0]
r_params = BatchedLeniaParams(
    dt=torch.tensor([cfg.lenia.dt]), R=torch.tensor([float(entry["k_size"] // 2)]),
    m=torch.tensor([entry["mu"]]), s=torch.tensor([entry["sigma"]]),
    betas=[torch.tensor(entry["beta"])],
)
automaton.update_params(r_params)

state = torch.from_numpy(np.asarray(entry["state"], dtype=np.float32)).view(1, 1, H, W)
frames = state.repeat(1, K, 1, 1)
action_value = list(cfg.env.action_value)
Ra = cfg.env.action_radius
ac_min, ac_max = cfg.env.action_cost_range
action_cost = 0.5
time_pinned = 50.0 / 10_000.0  # matches the "pinned near-zero" convention the maze demo uses
direction = np.array([0.0, 1.0], dtype=np.float32)  # (dy, dx): straight right

yy, xx = np.mgrid[-Ra:Ra + 1, -Ra:Ra + 1]
disk = (yy ** 2 + xx ** 2) <= Ra ** 2
disk_dy, disk_dx = yy[disk], xx[disk]

com_prev = env._compute_center_of_mass(state)
cum_disp = np.zeros(2, dtype=np.float32)
for step in range(150):
    ctx = np.array([[
        time_pinned, direction[0], direction[1],
        (action_cost - ac_min) / (ac_max - ac_min),
    ]], dtype=np.float32)
    q = sess.run(["q"], {"state": frames.numpy(), "context": ctx})[0]
    a = int(q.reshape(-1).argmax())
    at, pos = a // (H * W), a % (H * W)
    r, c = pos // W, pos % W
    delta = action_value[at]
    sn = state[0, 0].numpy()
    sn[(r + disk_dy) % H, (c + disk_dx) % W] = np.clip(
        sn[(r + disk_dy) % H, (c + disk_dx) % W] + delta, 0, 1)
    state[0, 0] = torch.from_numpy(sn)
    state = automaton.step(state)
    frames = torch.cat([frames[:, 1:], state], dim=1)

    com_new = env._compute_center_of_mass(state)
    cum_disp += env._toroidal_displacement(com_new, com_prev)[0].numpy()
    com_prev = com_new

cos = float(np.dot(cum_disp, direction) / (np.linalg.norm(cum_disp) + 1e-8))
print(f"rollout: target dir={direction}  cumulative CoM displacement={cum_disp}  "
      f"cosine similarity={cos:.3f}  final mass={state.sum().item():.1f}")
assert cos > 0.3, "exported model does not appear to steer toward the target direction"


# --------------------------------------------------------------------------------------
# Dump metadata for the demo
# --------------------------------------------------------------------------------------
meta = {
    "task": "direction",
    "run": "immediate-hypothesis (canonical direction run, Fig 7-8)",
    "checkpoint": os.path.basename(CKPT),
    "board_size": list(board_size),
    "kernel_R": int(cfg.lenia.R),
    "dt": float(cfg.lenia.dt),
    "frame_stack": K,
    "input_channels": in_ch,
    "output_channels": out_ch,
    "conditioning_dim": conditioning_dim,
    "action_value": action_value,
    "action_radius": cfg.env.action_radius,
    "window_size": cfg.env.window_size,
    "mass_penalty_weight": float(cfg.env.mass_penalty_weight),
    "action_cost_range": list(cfg.env.action_cost_range),
    "default_action_cost": 0.5,
    "pinned_time_context": time_pinned,
    "context_layout": [
        "time (pinned near 0 -- the agent was trained on 200-step episodes with a "
        "climbing time signal, but the maze demo is open-ended, so we pin the same "
        "step/max_steps value the reference desktop demo uses: 50/10000)",
        "direction_y (dy component of the unit target-direction vector, image coords: +y = down)",
        "direction_x (dx component of the unit target-direction vector, +x = right)",
        "action_cost normalized to action_cost_range",
    ],
    "sanity_rollout_cosine_similarity": cos,
}
with open(os.path.join(OUT_DIR, "meta_direction.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("wrote meta_direction.json")
print("DONE")
