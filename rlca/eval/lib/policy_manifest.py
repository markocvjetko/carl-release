"""Policy manifest loader for multi-policy evaluation.

A manifest is a YAML file listing policies + eval variants to run. The dispatcher
uses this to map a flat SLURM array index to a concrete (policy, eval) pair and
build the command line for the underlying eval_*.py script.

See experiments/mass-multi-eval/policies.yaml for the schema.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List

from omegaconf import OmegaConf

from rlca.utils.paths import EXPERIMENTS_DIR


@dataclass
class ResolvedPolicy:
    name: str
    label: str
    run_dir: Path
    config_path: Path
    checkpoint_path: Path


@dataclass
class EvalVariant:
    name: str           # unique id, also output subdir name
    script: str         # filename under experiments/mass-best-run/eval/
    args: List[str]     # flat CLI tokens forwarded to the script


@dataclass
class Manifest:
    policies: List[ResolvedPolicy]
    evals: List[EvalVariant]
    global_overrides: List[str]

    @property
    def n_tasks(self) -> int:
        return len(self.policies) * len(self.evals)

    @property
    def eval_names(self) -> List[str]:
        return [e.name for e in self.evals]

    def task_at(self, idx: int) -> tuple[ResolvedPolicy, EvalVariant]:
        """Flat index -> (policy, eval). Layout: policy-major."""
        if not (0 <= idx < self.n_tasks):
            raise IndexError(f"Task index {idx} out of range [0, {self.n_tasks})")
        p_idx, e_idx = divmod(idx, len(self.evals))
        return self.policies[p_idx], self.evals[e_idx]

    def find_eval(self, name: str) -> EvalVariant:
        for e in self.evals:
            if e.name == name:
                return e
        raise KeyError(f"Eval {name!r} not in manifest (known: {self.eval_names})")

    def find_policy(self, name: str) -> ResolvedPolicy:
        for p in self.policies:
            if p.name == name:
                return p
        raise KeyError(f"Policy {name!r} not in manifest")


def _resolve_run_dir(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return EXPERIMENTS_DIR / p


def _pick_checkpoint(run_dir: Path, spec) -> Path:
    models_dir = run_dir / "models"
    if not models_dir.is_dir():
        raise FileNotFoundError(f"No models/ under {run_dir}")
    if spec == "latest" or spec is None:
        ckpts = sorted(
            models_dir.glob("model_step_*.pth"),
            key=lambda p: int(p.stem.split("_")[-1]),
        )
        if not ckpts:
            raise FileNotFoundError(f"No model_step_*.pth in {models_dir}")
        return ckpts[-1]
    if isinstance(spec, int):
        path = models_dir / f"model_step_{spec}.pth"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    path = models_dir / str(spec)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


def load_manifest(manifest_path: str | Path) -> Manifest:
    cfg = OmegaConf.load(str(manifest_path))

    global_overrides = list(cfg.get("global_overrides", []) or [])

    evals: List[EvalVariant] = []
    seen = set()
    for entry in cfg.evals:
        name = entry.name
        if name in seen:
            raise ValueError(f"Duplicate eval name: {name}")
        seen.add(name)
        evals.append(
            EvalVariant(
                name=name,
                script=entry.script,
                args=list(entry.get("args", []) or []),
            )
        )

    policies: List[ResolvedPolicy] = []
    for entry in cfg.policies:
        run_dir = _resolve_run_dir(entry.run_dir)
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"No config.yaml under {run_dir}")
        checkpoint_path = _pick_checkpoint(run_dir, entry.get("checkpoint", "latest"))
        policies.append(
            ResolvedPolicy(
                name=entry.name,
                label=entry.get("label", entry.name),
                run_dir=run_dir,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
            )
        )

    return Manifest(
        policies=policies,
        evals=evals,
        global_overrides=global_overrides,
    )
