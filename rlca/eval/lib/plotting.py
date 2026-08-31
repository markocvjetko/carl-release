"""Shared plotting utilities for evaluation scripts."""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def _centers_to_edges(centers):
    """Convert cell center values to cell edge values for pcolormesh."""
    centers = np.asarray(centers, dtype=float)
    if len(centers) == 1:
        half = 0.5
        return np.array([centers[0] - half, centers[0] + half])
    edges = np.empty(len(centers) + 1)
    edges[1:-1] = (centers[:-1] + centers[1:]) / 2
    edges[0] = centers[0] - (centers[1] - centers[0]) / 2
    edges[-1] = centers[-1] + (centers[-1] - centers[-2]) / 2
    return edges


def plot_heatmap(matrix, x_values, y_values, xlabel, ylabel, title, cbar_label,
                 path, vmin=None, vmax=None, cmap='viridis',
                 x_boundary=None, y_boundary=None,
                 log_scale=False, annotate=False):
    """2D heatmap plot (e.g., for mass sweep).

    Args:
        matrix: 2D array of shape (len(y_values), len(x_values)).
        x_values, y_values: Tick values for axes.
        xlabel, ylabel, title, cbar_label: Labels.
        path: Output file path.
        vmin, vmax: Color scale limits.
        cmap: Colormap name.
        x_boundary: Optional x-value for a vertical dashed line (training boundary).
        y_boundary: Optional y-value for a horizontal dashed line.
        log_scale: Use log color normalization.
        annotate: Print values in each cell (best for small grids).
    """
    from matplotlib.colors import LogNorm, Normalize

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))

    x_edges = _centers_to_edges(x_values)
    y_edges = _centers_to_edges(y_values)

    # Color normalization
    valid = matrix[np.isfinite(matrix)]
    lo = vmin if vmin is not None else (valid.min() if len(valid) else 0)
    hi = vmax if vmax is not None else (valid.max() if len(valid) else 1)
    if log_scale and lo > 0:
        norm = LogNorm(vmin=lo, vmax=hi, clip=True)
    elif log_scale:
        norm = LogNorm(vmin=max(lo, 0.1), vmax=hi, clip=True)
    else:
        norm = Normalize(vmin=lo, vmax=hi)

    im = ax.pcolormesh(
        x_edges, y_edges, matrix,
        cmap=cmap, norm=norm, shading='flat',
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(cbar_label, fontsize=11)

    # Annotate cells with values
    if annotate:
        for i, y in enumerate(y_values):
            for j, x in enumerate(x_values):
                val = matrix[i, j]
                if not np.isfinite(val):
                    continue
                normed = norm(val)
                text_color = 'black' if normed > 0.5 else 'white'
                txt = f'{val:.2f}'
                ax.text(x, y, txt, ha='center', va='center',
                        color=text_color, fontsize=7, fontweight='bold')

    if x_boundary is not None:
        ax.axvline(x_boundary, color='white', linestyle='--', linewidth=1.5, alpha=0.8)
    if y_boundary is not None:
        ax.axhline(y_boundary, color='white', linestyle='--', linewidth=1.5, alpha=0.8)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")


def plot_grouped_bars(groups_dict, ylabel, title, path, baseline_key=None):
    """Grouped bar chart (e.g., for radius comparison).

    Args:
        groups_dict: {group_label: {bar_label: value}} or
                     {group_label: {bar_label: (mean, std)}}.
        ylabel: Y-axis label.
        title: Plot title.
        path: Output file path.
        baseline_key: If set, highlight this group with a different color.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    group_labels = list(groups_dict.keys())
    bar_labels = list(next(iter(groups_dict.values())).keys())
    n_groups = len(group_labels)
    n_bars = len(bar_labels)

    x = np.arange(n_groups)
    width = 0.8 / n_bars
    colors = plt.cm.tab10(np.linspace(0, 1, n_bars))

    fig, ax = plt.subplots(figsize=(max(8, n_groups * 1.5), 5))

    for i, bl in enumerate(bar_labels):
        means = []
        stds = []
        for gl in group_labels:
            val = groups_dict[gl][bl]
            if isinstance(val, tuple):
                means.append(val[0])
                stds.append(val[1])
            else:
                means.append(val)
                stds.append(0)
        offset = (i - n_bars / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=bl,
               color=colors[i], edgecolor='black', linewidth=0.5, capsize=2)

    if baseline_key and baseline_key in group_labels:
        idx = group_labels.index(baseline_key)
        ax.axvline(idx, color='red', linestyle=':', linewidth=1.5, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, rotation=20, ha='right', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")


def plot_line_comparison(x_values, lines_dict, xlabel, ylabel, title, path,
                         highlight_x=None):
    """Line plot with multiple series (e.g., degradation curve).

    Args:
        x_values: Shared x-axis values.
        lines_dict: {label: (means, stds)} where means/stds are arrays.
        xlabel, ylabel, title: Labels.
        path: Output file path.
        highlight_x: If set, draw a vertical line at this x-value.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(lines_dict)))
    for (label, (means, stds)), color in zip(lines_dict.items(), colors):
        ax.plot(x_values, means, 'o-', label=label, color=color, markersize=5)
        if stds is not None:
            ax.fill_between(x_values, means - stds, means + stds, color=color, alpha=0.15)

    if highlight_x is not None:
        ax.axvline(highlight_x, color='red', linestyle='--', linewidth=1.5, alpha=0.6,
                   label=f'Training ({highlight_x})')

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")


def plot_grid_heatmap(matrix, row_labels, col_labels, row_title, col_title,
                      title, cbar_label, path, highlight_cell=None, cmap='viridis',
                      vmin=None, vmax=None, log_scale=None):
    """Grid heatmap with labeled rows/cols (e.g., for action generalization).

    Args:
        matrix: 2D array (n_rows, n_cols).
        row_labels, col_labels: Labels for each row/column.
        row_title, col_title: Axis titles.
        title: Plot title.
        cbar_label: Colorbar label.
        path: Output file path.
        highlight_cell: (row_idx, col_idx) to highlight with a border.
        cmap: Colormap name.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n_rows, n_cols = matrix.shape

    # Size cells generously so annotations fit
    cell_w, cell_h = 1.1, 0.85
    fig, ax = plt.subplots(
        figsize=(n_cols * cell_w + 3, n_rows * cell_h + 2),
    )

    # Use log-like normalization if the range spans > 10x to avoid
    # compressing the interesting low-error region
    from matplotlib.colors import LogNorm, Normalize
    valid = matrix[np.isfinite(matrix)]
    vlo, vhi = (valid.min(), valid.max()) if len(valid) else (0, 1)
    if vmin is not None:
        vlo = vmin
    if vmax is not None:
        vhi = vmax
    use_log = log_scale if log_scale is not None else (
        vhi > 0 and vlo >= 0 and vhi / max(vlo, 1e-6) > 10
    )
    if use_log:
        norm = LogNorm(vmin=max(vlo, 0.1), vmax=vhi, clip=True)
    else:
        norm = Normalize(vmin=vlo, vmax=vhi)

    im = ax.imshow(matrix, cmap=cmap, aspect='equal', norm=norm, origin='lower')
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label(cbar_label, fontsize=11)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels([str(c) for c in col_labels], fontsize=10)
    ax.set_yticklabels([str(r) for r in row_labels], fontsize=10)
    ax.set_xlabel(col_title, fontsize=12)
    ax.set_ylabel(row_title, fontsize=12)
    ax.set_title(title, fontsize=13, pad=10)

    # Annotate cells: use the normalized value for text color contrast
    for i in range(n_rows):
        for j in range(n_cols):
            val = matrix[i, j]
            if not np.isfinite(val):
                continue
            # Pick text color based on normalized luminance of the cell
            normed = norm(val)
            text_color = 'black' if normed > 0.5 else 'white'
            # Format: integer if >=10, one decimal otherwise
            txt = f'{val:.2f}'
            ax.text(j, i, txt, ha='center', va='center',
                    color=text_color, fontsize=8, fontweight='bold')

    if highlight_cell is not None:
        ri, ci = highlight_cell
        rect = Rectangle((ci - 0.5, ri - 0.5), 1, 1,
                          linewidth=3, edgecolor='red', facecolor='none')
        ax.add_patch(rect)

    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved: {path}")
