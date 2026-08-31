#!/usr/bin/env python3
"""Cross-policy comparison plots for multi-model eval results.

Reads all policies from the manifest, loads their per-eval results.csv files,
and generates comparison plots:

  1. unseen_radii_line       - mass_error vs R, one line per policy
  2. unseen_radii_soliton    - soliton_pct vs R, one line per policy
  3. mass_sweep_rt_line      - mass_error vs RT at fixed AC, one line per policy
  4. soliton_bars            - grouped bar: mean soliton% per policy per eval
  5. mass_sweep_delta_<p>    - heatmap delta of mass_error vs reference policy

Usage:
    python plot_cross_policy.py \\
        --manifest experiments/mass-multi-eval/policies.yaml \\
        --results experiments/mass-multi-eval/results \\
        --out experiments/mass-multi-eval/plots \\
        --reference fresh_parody
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from rlca.eval.lib.policy_manifest import load_manifest, Manifest
from rlca.utils.paths import EXPERIMENTS_DIR


DEFAULT_RESULTS_ROOT = EXPERIMENTS_DIR / "mass-multi-eval" / "results"
DEFAULT_PLOTS_ROOT = EXPERIMENTS_DIR / "mass-multi-eval" / "plots"


# ── loaders ──────────────────────────────────────────────────────────
def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_eval_for_policy(results_root: Path, policy_name: str, eval_name: str) -> list[dict]:
    return load_csv(results_root / policy_name / eval_name / "results.csv")


# ── plot 1+2: unseen_radii lines across policies ─────────────────────
def plot_unseen_radii(manifest: Manifest, results_root: Path, out_dir: Path) -> None:
    loaded = []
    for p in manifest.policies:
        rows = load_eval_for_policy(results_root, p.name, "unseen_radii")
        if rows:
            loaded.append((p, rows))
    if not loaded:
        print("[skip] unseen_radii: no data for any policy")
        return

    colors = plt.cm.viridis(np.linspace(0, 1, len(loaded)))

    for metric, ylabel, fname in [
        ("mean_mass_error", "Mean |M_t − τ|", "unseen_radii_mass_error.png"),
        ("soliton_pct",     "Soliton %",      "unseen_radii_soliton_pct.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        plotted = 0
        for (policy, rows), color in zip(loaded, colors):
            if metric not in rows[0]:
                continue
            per_R: dict[float, list[float]] = {}
            for r in rows:
                per_R.setdefault(float(r["R"]), []).append(float(r[metric]))
            xs = sorted(per_R)
            ys = [np.mean(per_R[R]) for R in xs]
            ax.plot(xs, ys, "o-", color=color, label=policy.label, markersize=4, lw=1.5)
            plotted += 1
        if not plotted:
            plt.close(fig)
            continue
        ax.axvline(10.0, color="red", ls="--", lw=1, alpha=0.5, label="Training R=10")
        ax.set_xlabel("Kernel Radius (R)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs Kernel Radius — All Policies")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ok] {out_dir / fname}")


# ── plot 3: mass_sweep line vs RT at fixed AC ────────────────────────
def plot_mass_sweep_line(manifest: Manifest, results_root: Path, out_dir: Path,
                         target_ac: float = 0.1) -> None:
    loaded = []
    for p in manifest.policies:
        rows = load_eval_for_policy(results_root, p.name, "mass_sweep")
        if rows:
            loaded.append((p, rows))
    if not loaded:
        print("[skip] mass_sweep_line: no data")
        return

    colors = plt.cm.viridis(np.linspace(0, 1, len(loaded)))
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for (policy, rows), color in zip(loaded, colors):
        # Pick the AC row closest to target_ac
        all_acs = sorted({float(r["ac"]) for r in rows})
        chosen_ac = min(all_acs, key=lambda v: abs(v - target_ac))
        series = [(float(r["rt"]), float(r["mean_mass_error"]))
                  for r in rows if float(r["ac"]) == chosen_ac]
        series.sort()
        if not series:
            continue
        xs, ys = zip(*series)
        ax.plot(xs, ys, "o-", color=color,
                label=f"{policy.label} (AC={chosen_ac:.2f})", markersize=3, lw=1.3)

    ax.set_xlabel("Reward Target (τ)")
    ax.set_ylabel("Mean |M_t − τ|")
    ax.set_yscale("log")
    ax.set_title(f"Mass Error vs Target (AC≈{target_ac}) — All Policies")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    path = out_dir / "mass_sweep_rt_line.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {path}")


# ── plot 4: grouped bar of soliton% per policy per eval ──────────────
def plot_soliton_bars(manifest: Manifest, results_root: Path, out_dir: Path) -> None:
    # One bar group per eval variant that reports soliton_pct; bars within group = policies
    eval_candidates = [e.name for e in manifest.evals]
    cells: dict[str, dict[str, float]] = {}   # eval_name -> policy_name -> mean soliton_pct
    for eval_name in eval_candidates:
        col = "soliton_pct"
        for p in manifest.policies:
            rows = load_eval_for_policy(results_root, p.name, eval_name)
            if not rows or col not in rows[0]:
                continue
            vals = [float(r[col]) for r in rows if r.get(col) not in ("", None, "nan")]
            if not vals:
                continue
            cells.setdefault(eval_name, {})[p.name] = float(np.mean(vals))

    if not cells:
        print("[skip] soliton_bars: no soliton_pct columns in any eval")
        return

    eval_names = list(cells.keys())
    policy_names = [p.name for p in manifest.policies
                    if any(p.name in cells[e] for e in eval_names)]
    policy_labels = {p.name: p.label for p in manifest.policies}

    n_evals = len(eval_names)
    n_policies = len(policy_names)
    x = np.arange(n_evals)
    width = 0.8 / max(n_policies, 1)
    colors = plt.cm.viridis(np.linspace(0, 1, n_policies))

    fig, ax = plt.subplots(figsize=(max(7, n_evals * 1.5), 4.5))
    for i, (p_name, color) in enumerate(zip(policy_names, colors)):
        offset = (i - (n_policies - 1) / 2) * width
        vals = [cells[e].get(p_name, 0.0) for e in eval_names]
        ax.bar(x + offset, vals, width, color=color,
               label=policy_labels.get(p_name, p_name),
               edgecolor="black", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(eval_names, rotation=15, ha="right")
    ax.set_ylabel("Mean Soliton %")
    ax.set_title("Soliton Formation Rate Across Evals and Policies")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = out_dir / "soliton_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {path}")


# ── plot 5: mass_sweep delta heatmaps vs reference ───────────────────
def _mass_sweep_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mat, rt_vals, ac_vals) where mat[i,j] = mean_mass_error at (ac_i, rt_j)."""
    rt_vals = np.array(sorted({float(r["rt"]) for r in rows}))
    ac_vals = np.array(sorted({float(r["ac"]) for r in rows}))
    mat = np.full((len(ac_vals), len(rt_vals)), np.nan)
    rt_to_j = {v: j for j, v in enumerate(rt_vals)}
    ac_to_i = {v: i for i, v in enumerate(ac_vals)}
    for r in rows:
        i = ac_to_i[float(r["ac"])]
        j = rt_to_j[float(r["rt"])]
        mat[i, j] = float(r["mean_mass_error"])
    return mat, rt_vals, ac_vals


def plot_novel_rules_per_kernel(manifest: Manifest, results_root: Path,
                                out_dir: Path) -> None:
    """For each novel_rules kernel variant, make a bar chart of soliton% per policy.

    Kernel variants are any eval whose name starts with `novel_rules`.
    """
    variants = [e.name for e in manifest.evals if e.name.startswith("novel_rules")]
    if not variants:
        return
    policy_labels = {p.name: p.label for p in manifest.policies}

    for variant in variants:
        vals: list[tuple[str, float, float]] = []  # (policy_name, soliton%, mass_err)
        for p in manifest.policies:
            rows = load_eval_for_policy(results_root, p.name, variant)
            if not rows:
                continue
            sol = [float(r["soliton_pct"]) for r in rows if r.get("soliton_pct")]
            err = [float(r["mean_mass_error"]) for r in rows
                   if r.get("mean_mass_error") not in ("", "nan", None)]
            if sol or err:
                vals.append((
                    p.name,
                    float(np.mean(sol)) if sol else 0.0,
                    float(np.mean(err)) if err else float("nan"),
                ))
        if not vals:
            print(f"[skip] {variant}: no data")
            continue

        names = [v[0] for v in vals]
        sols = [v[1] for v in vals]
        errs = [v[2] for v in vals]
        labels = [policy_labels.get(n, n) for n in names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, len(names) * 0.8), 4))
        ax1.bar(range(len(names)), sols, color=plt.cm.viridis(np.linspace(0, 1, len(names))))
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax1.set_ylabel("Mean Soliton %")
        ax1.set_title(f"{variant}: soliton rate")
        ax1.grid(axis="y", alpha=0.3)

        ax2.bar(range(len(names)), errs, color=plt.cm.viridis(np.linspace(0, 1, len(names))))
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax2.set_ylabel("Mean |M_t − τ|")
        ax2.set_title(f"{variant}: mass error")
        ax2.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        path = out_dir / f"novel_rules_{variant}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ok] {path}")


def plot_mass_sweep_deltas(manifest: Manifest, results_root: Path, out_dir: Path,
                           reference: str) -> None:
    ref_rows = load_eval_for_policy(results_root, reference, "mass_sweep")
    if not ref_rows:
        print(f"[skip] delta heatmaps: no mass_sweep data for reference {reference!r}")
        return
    ref_mat, ref_rt, ref_ac = _mass_sweep_matrix(ref_rows)

    for p in manifest.policies:
        if p.name == reference:
            continue
        rows = load_eval_for_policy(results_root, p.name, "mass_sweep")
        if not rows:
            continue
        mat, rt, ac = _mass_sweep_matrix(rows)
        if mat.shape != ref_mat.shape or not (np.array_equal(rt, ref_rt) and np.array_equal(ac, ref_ac)):
            print(f"[skip] delta {p.name}: grid mismatch with reference")
            continue
        delta = mat - ref_mat

        fig, ax = plt.subplots(figsize=(6, 4))
        vabs = np.nanmax(np.abs(delta)) or 1.0
        norm = TwoSlopeNorm(vmin=-vabs, vcenter=0.0, vmax=vabs)
        im = ax.pcolormesh(ref_rt, ref_ac, delta, cmap="RdBu_r", norm=norm,
                           shading="nearest")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(f"Δ mean |M − τ|  ({p.label} − {reference})")
        ax.set_xlabel("Reward Target (τ)")
        ax.set_ylabel("Action Cost")
        ax.set_title(f"Mass Sweep Δ: {p.label} vs {reference}")
        plt.tight_layout()
        path = out_dir / f"mass_sweep_delta_{p.name}_vs_{reference}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ok] {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--results", default=None,
                    help=f"Results root dir. Default: {DEFAULT_RESULTS_ROOT}")
    ap.add_argument("--out", default=None,
                    help=f"Output plots dir. Default: {DEFAULT_PLOTS_ROOT}")
    ap.add_argument("--reference", default=None,
                    help="Reference policy name for delta heatmaps (optional)")
    ap.add_argument("--target-ac", type=float, default=0.1,
                    help="AC value for mass_sweep line plot (default: 0.1)")
    args = ap.parse_args()

    manifest = load_manifest(args.manifest)
    results_root = Path(args.results) if args.results else DEFAULT_RESULTS_ROOT
    out_dir = Path(args.out) if args.out else DEFAULT_PLOTS_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Manifest: {len(manifest.policies)} policies, {len(manifest.evals)} evals")
    print(f"Results:  {results_root}")
    print(f"Output:   {out_dir}")

    plot_unseen_radii(manifest, results_root, out_dir)
    plot_mass_sweep_line(manifest, results_root, out_dir, args.target_ac)
    plot_soliton_bars(manifest, results_root, out_dir)
    plot_novel_rules_per_kernel(manifest, results_root, out_dir)
    if args.reference:
        plot_mass_sweep_deltas(manifest, results_root, out_dir, args.reference)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
