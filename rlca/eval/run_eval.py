#!/usr/bin/env python3
"""Multi-policy eval dispatcher.

Reads a policies manifest and runs one (policy, eval-variant) pair by flat
index. Designed to be called from a SLURM array script — one task per index.

Usage:
    # Direct (policy + eval-variant by name):
    python -m rlca.eval.run_eval --manifest PATH --policy fs_4 --eval mass_sweep

    # By flat index (for slurm array):
    python -m rlca.eval.run_eval --manifest PATH --task-id 7

    # Print task table and exit:
    python -m rlca.eval.run_eval --manifest PATH --list
"""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from rlca.eval.lib.policy_manifest import (
    EvalVariant,
    Manifest,
    ResolvedPolicy,
    load_manifest,
)
from rlca.utils.paths import EXPERIMENTS_DIR


DEFAULT_OUTPUT_ROOT = EXPERIMENTS_DIR / "mass-multi-eval" / "results"


def _variant_to_module(variant: EvalVariant) -> str:
    """Resolve the ``rlca.eval.<module>`` name for a manifest variant.

    Accepts either a bare module name (``eval_mass_sweep``) or a filename
    (``eval_mass_sweep.py``); the ``.py`` suffix is stripped.
    """
    stem = Path(variant.script).stem
    return f"rlca.eval.{stem}"


def output_dir_for(base: Path, policy: ResolvedPolicy, eval_variant: EvalVariant) -> Path:
    return base / policy.name / eval_variant.name


def build_command(
    manifest: Manifest,
    policy: ResolvedPolicy,
    eval_variant: EvalVariant,
    output_root: Path,
    extra_overrides: list[str] | None = None,
    make_dir: bool = True,
) -> list[str]:
    module_name = _variant_to_module(eval_variant)
    # Verify the module exists so we fail fast at dispatch, not inside subprocess.
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"Eval module {module_name!r} (variant {eval_variant.name!r}) "
            f"does not exist: {exc}"
        ) from exc

    out_dir = output_dir_for(output_root, policy, eval_variant)
    if make_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", module_name,
        "--config", str(policy.config_path),
        "--checkpoint", str(policy.checkpoint_path),
        "--output_dir", str(out_dir),
    ]
    cmd += list(eval_variant.args)

    overrides = list(manifest.global_overrides)
    if extra_overrides:
        overrides += list(extra_overrides)
    if overrides:
        cmd += ["--overrides", *overrides]
    return cmd


def print_task_table(manifest: Manifest, output_root: Path) -> None:
    print(f"Manifest: {manifest.n_tasks} tasks "
          f"({len(manifest.policies)} policies × {len(manifest.evals)} evals)")
    print(f"Output root: {output_root}")
    print()
    name_w = max((len(p.name) for p in manifest.policies), default=6)
    eval_w = max((len(e.name) for e in manifest.evals), default=4)
    print(f"{'idx':>4}  {'policy':<{name_w}}  {'eval':<{eval_w}}  module")
    for idx in range(manifest.n_tasks):
        policy, variant = manifest.task_at(idx)
        print(f"{idx:>4}  {policy.name:<{name_w}}  "
              f"{variant.name:<{eval_w}}  {_variant_to_module(variant)}")
    print()
    print(f"Update slurm/mass_multi_eval.sbatch to: --array=0-{manifest.n_tasks - 1}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-policy eval dispatcher")
    ap.add_argument("--manifest", required=True, help="Path to manifest YAML")
    ap.add_argument("--output-root", default=None,
                    help=f"Root dir for results. Default: {DEFAULT_OUTPUT_ROOT}")
    ap.add_argument("--task-id", type=int, default=None,
                    help="Flat index (for SLURM array). Mutually exclusive with --policy/--eval.")
    ap.add_argument("--policy", default=None, help="Policy name (see manifest)")
    ap.add_argument("--eval", dest="eval_name", default=None,
                    help="Eval variant name (see manifest)")
    ap.add_argument("--overrides", nargs="*", default=None,
                    help="Extra OmegaConf dotlist overrides, appended to global_overrides")
    ap.add_argument("--list", action="store_true", help="Print task table and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the resolved command but do not execute")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    output_root = Path(args.output_root) if args.output_root else DEFAULT_OUTPUT_ROOT

    if args.list:
        print_task_table(manifest, output_root)
        return 0

    if args.task_id is not None:
        if args.policy or args.eval_name:
            ap.error("--task-id is mutually exclusive with --policy/--eval")
        policy, variant = manifest.task_at(args.task_id)
    else:
        if not (args.policy and args.eval_name):
            ap.error("Provide --task-id OR both --policy and --eval")
        try:
            policy = manifest.find_policy(args.policy)
            variant = manifest.find_eval(args.eval_name)
        except KeyError as e:
            ap.error(str(e))

    cmd = build_command(
        manifest, policy, variant, output_root,
        extra_overrides=args.overrides,
        make_dir=not args.dry_run,
    )
    print(f"[run_eval] policy={policy.name} eval={variant.name} "
          f"module={_variant_to_module(variant)}")
    print(f"[run_eval] config={policy.config_path}")
    print(f"[run_eval] checkpoint={policy.checkpoint_path}")
    print(f"[run_eval] command: {' '.join(cmd)}")
    if args.dry_run:
        return 0

    proc = subprocess.run(cmd)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
