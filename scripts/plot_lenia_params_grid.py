"""Scatter (sigma, mu) for filtered Lenia params, colored/shaped by beta family."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_filtered(json_path: Path):
    with open(json_path) as f:
        data = json.load(f)
    return [
        e["params"]
        for e in data
        if e["params"].get("func_k") == "quad4" and e["params"].get("k_size", 0) > 1
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="data/lenia_params_diverse.json")
    ap.add_argument("--out", default="figures/lenia_params_diverse_mu_sigma.png")
    args = ap.parse_args()

    params = load_filtered(Path(args.json))

    families = {}
    for p in params:
        families.setdefault(tuple(p["beta"]), []).append((p["sigma"], p["mu"]))

    family_keys = sorted(families.keys(), key=lambda b: (-len(families[b]), b))

    cmap = plt.get_cmap("tab10")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for i, beta in enumerate(family_keys):
        pts = families[beta]
        xs = [s for s, _ in pts]
        ys = [m for _, m in pts]
        ax.scatter(
            xs, ys,
            color=cmap(i % 10),
            marker=markers[i % len(markers)],
            s=60, alpha=0.85, edgecolor="black", linewidth=0.4,
            label=f"β={list(beta)}  (n={len(pts)})",
        )

    ax.set_xlabel("σ (sigma)")
    ax.set_ylabel("μ (mu)")
    ax.set_title(
        f"Filtered Lenia params (quad4, k_size>1): {len(params)} points, "
        f"{len(family_keys)} β families"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}  ({len(params)} points, {len(family_keys)} families)")


if __name__ == "__main__":
    main()
