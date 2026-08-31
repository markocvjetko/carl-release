# CARL — Controlling Cellular Automata with Reinforcement Learning

Code for **"The Artificial Experimentalist: Discovery and Control of
Self-Organizing Phenomena with Autotelic Reinforcement Learning"**
(Cvjetko, Hartl, Levin, Moulin-Frier, Oudeyer).

CARL is a goal-conditioned reinforcement learning agent that intervenes in
[Lenia](https://en.wikipedia.org/wiki/Lenia), a continuous cellular automaton,
through small local perturbations. It (1) discovers stable solitons across a
wide range of Lenia update rules, (2) learns to steer an existing soliton's
movement direction with a few interventions, and (3) can be driven
interactively by a human in real time (e.g. guiding a soliton through a maze).

Companion website (videos, demos): https://developmentalsystems.org/carl/

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Requires Python ≥3.11, PyTorch with CUDA for GPU training (CPU also works,
just slower).

## Repo layout

```
rlca/                    the package: automata (Lenia), environments, training, eval
scripts/                 standalone eval/viz/demo helper scripts
slurm/                   reference SLURM scripts for our cluster (Jean Zay) — not portable, kept for transparency
data/                    Lenia update-rule library (Hudcová et al. 2025) + the 48-soliton library used to train the direction agent
experiments/             the two trained checkpoints backing every figure in the paper
paper_figures/           the exact SVGs used in the paper
```

## The two trained agents

| Agent | Task | Checkpoint | Config |
|---|---|---|---|
| `fresh-parody` | soliton creation (mass tracking) — Figs 2–5 | `experiments/mass-best-run/runs/dqn_lenia_mass__mass_best_run__fresh-parody/models/model_step_1800000.pth` | `rlca/configs/config_mass_best.yaml` |
| `prompt-head` | direction steering — Fig 6, and the maze demo | `experiments/dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head/models/model_step_850000.pth` | `rlca/configs/config_velocity_quadrant_holdout.yaml` |

The direction agent's training solitons (`data/solitons_R18/`) were harvested
from the mass agent (`rlca/eval/harvest_solitons.py`) — so the second agent
depends on the first having been trained already.

## Reproducing training

```bash
# Mass / soliton-creation agent (2M steps)
python -m rlca.train.dqn_lenia_mass --config rlca/configs/config_mass_best.yaml

# Direction-steering agent (1M steps, needs data/solitons_R18/ — included)
python -m rlca.train.dqn_lenia_velocity_v3 --config rlca/configs/config_velocity_quadrant_holdout.yaml
```

Both run out of the box with no path overrides — data/config paths resolve
relative to the repo root via `rlca/utils/paths.py`.

## Evaluating the included checkpoints

Each of the 8 mass-task eval scripts under `rlca/eval/` defaults its
`--checkpoint`/`--config` to the `fresh-parody` checkpoint above, so they run
with no flags beyond output/sweep-size options, e.g.:

```bash
python -m rlca.eval.eval_mass_sweep --output_dir /tmp/mass_sweep --n_trials 16
python -m rlca.eval.eval_novel_rules --output_dir /tmp/novel_rules
python -m rlca.eval.eval_unseen_radii --output_dir /tmp/unseen_radii --check_solitons
```

For the direction agent:

```bash
python -m rlca.eval.eval_velocity \
  --config experiments/dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head/config.yaml \
  --checkpoint experiments/dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head/models/model_step_850000.pth \
  --output_dir /tmp/velocity_eval
```

The exact multi-policy sweep used for the paper's Figs 2–5 is defined in
`rlca/eval/manifests/mass_multi_eval.yaml` and dispatched via:

```bash
python -m rlca.eval.run_eval --manifest rlca/eval/manifests/mass_multi_eval.yaml \
  --output-root experiments/mass-multi-eval/results
```

This runs the full sweep (46 (policy, eval) tasks — hours of compute, tens of
GB of output) that `paper_figures/` was generated from.

## Regenerating the paper figures

`paper_figures/fresh_parody/` already contains the exact 58 SVGs used in the
paper (Figs 2–6) — nothing needs to run to view them.

To regenerate from scratch:

```bash
python -m rlca.eval.run_eval --manifest rlca/eval/manifests/mass_multi_eval.yaml \
  --output-root experiments/mass-multi-eval/results   # populates the mass-task panels

python rlca/eval/notebooks/plot_paper_figures.py       # writes paper_figures/fresh_parody/*.svg
```

The velocity-agent panel (`velocity_direction_generalisation.svg`, Fig 6)
regenerates immediately with no extra steps — its source data
(`experiments/dqn_lenia_velocity__.../eval_grid/results.json`) is already
included.

## Interactive / human-in-the-loop demo

```bash
python scripts/interactive_maze_agent_demo.py \
  --checkpoint experiments/dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head/models/model_step_850000.pth
```

## Citation

```bibtex
@inproceedings{cvjetko2026carl,
  title     = {The Artificial Experimentalist: Discovery and Control of Self-Organizing Phenomena with Autotelic Reinforcement Learning},
  author    = {Cvjetko, Marko and Hartl, Benedikt and Levin, Michael and Moulin-Frier, Cl{\'e}ment and Oudeyer, Pierre-Yves},
  year      = {2026}
}
```

## License

MIT — see `LICENSE`.
