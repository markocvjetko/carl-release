import csv
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from pathlib import Path

# ==================== CONFIGURATION ====================

from rlca.utils.paths import EXPERIMENTS_DIR

# --- Policy to plot ---
POLICY = 'fresh_parody'  # one of: fresh_parody, fs_2, fs_4, fs_8

# --- Paths ---
# Regenerate eval data first via:
#   python -m rlca.eval.run_eval --manifest rlca/eval/manifests/mass_multi_eval.yaml \
#       --output-root experiments/mass-multi-eval/results
RESULTS_ROOT = EXPERIMENTS_DIR / 'mass-multi-eval' / 'results'
POLICY_DIR = RESULTS_ROOT / POLICY
OUT_DIR = Path('paper_figures') / POLICY
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Eval result directories ---
MASS_SWEEP_DIR    = POLICY_DIR / 'mass_sweep'
ACTION_GEN_DIR    = POLICY_DIR / 'action_generalization'
UNSEEN_RADII_DIR  = POLICY_DIR / 'unseen_radii'
SELFORG_DIR       = POLICY_DIR / 'selforg'

# Novel rules: discover all kernel variants automatically
NOVEL_RULES_VARIANTS = sorted([
    d.name for d in POLICY_DIR.iterdir()
    if d.is_dir() and d.name.startswith('novel_rules_')
]) if POLICY_DIR.exists() else []
print(f'Policy: {POLICY}')
print(f'Novel rules variants: {NOVEL_RULES_VARIANTS}')

# --- Global figure style ---
FIGSIZE_HEATMAP = (3.5, 2.8)   # single-column heatmap
FIGSIZE_LINE    = (3.5, 2.5)   # single-column line plot
FIGSIZE_BAR     = (3.5, 2.8)   # single-column bar chart
FIGSIZE_GRID    = None          # auto-sized from grid dimensions (set below)
TITLE_SIZE      = 14
LABEL_SIZE      = 12
TICK_SIZE        = 11
CBAR_LABEL_SIZE = 12
CBAR_TICK_SIZE  = 10
LEGEND_SIZE     = 10
DPI             = 300
CMAP            = 'inferno'

# --- Training boundaries (mass sweep) ---
RT_MAX_TRAIN = 200.0
AC_MAX_TRAIN = 0.2

# --- Training defaults (action generalization) ---
TRAINING_ACTION_RADIUS = 5
TRAINING_ACTION_MAG    = 0.3

# --- Training R (unseen radii) ---
TRAINING_R = 10.0

# --- Selforg categories ---
REFERENCE_COLOR = '#2563eb'   # blue — for the reference method (CARL)
OTHER_COLOR     = '#e67e22'   # orange — for all other methods
# Method metadata (label, is_reference) — must match rlca.eval.lib.policies.METHODS
METHOD_META = {
    'dqn':                   ('CARL', True),
    'dqn_no_params':         ('CARL (no params)', False),
    'noop':                  ('No-op', False),
    'random':                ('Random', False),
    'mass_based_random':     ('Mass (rand)', False),
    'mass_based_proximity':  ('Mass (near)', False),
    'mass_based_random_dz':  ('Mass+dz (rand)', False),
    'mass_based_proximity_dz': ('Mass+dz (near)', False),
}

# ==================== HELPERS ====================

def load_csv(path):
    """Load CSV into list of dicts."""
    with open(path) as f:
        return list(csv.DictReader(f))

def _centers_to_edges(centers):
    c = np.asarray(centers, dtype=float)
    if len(c) == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    edges = np.empty(len(c) + 1)
    edges[1:-1] = 0.5 * (c[:-1] + c[1:])
    edges[0]  = c[0]  - 0.5 * (c[1] - c[0])
    edges[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
    return edges

def _save(fig, name):
    """Save figure as SVG to paper_figures/."""
    p = OUT_DIR / f'{name}.svg'
    fig.savefig(p, bbox_inches='tight')
    print(f'Saved {p}')

def _make_norm(matrix, log_scale=False, vmin=None, vmax=None):
    valid = matrix[np.isfinite(matrix)]
    lo = vmin if vmin is not None else (valid.min() if len(valid) else 0)
    hi = vmax if vmax is not None else (valid.max() if len(valid) else 1)
    if log_scale:
        return LogNorm(vmin=max(lo, 1e-3), vmax=hi, clip=True)
    return Normalize(vmin=lo, vmax=hi)

# ==================== PLOT FUNCTIONS ====================

def plot_pcolormesh(matrix, x_vals, y_vals, xlabel, ylabel, title,
                    cbar_label, name, cmap=CMAP, log_scale=False,
                    vmin=None, vmax=None,
                    x_boundary=None, y_boundary=None,
                    figsize=None, cbar_ticks=None):
    """Continuous-axis heatmap (pcolormesh). Used for mass sweep & novel rules."""
    fig, ax = plt.subplots(figsize=figsize or FIGSIZE_HEATMAP)
    norm = _make_norm(matrix, log_scale, vmin, vmax)
    im = ax.pcolormesh(_centers_to_edges(x_vals), _centers_to_edges(y_vals),
                       matrix, cmap=cmap, norm=norm, shading='flat')
    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label(cbar_label, fontsize=CBAR_LABEL_SIZE)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)
    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([f'{t:g}' for t in cbar_ticks])
    if x_boundary is not None:
        ax.axvline(x_boundary, color='white', ls='--', lw=2.5, alpha=0.9)
    if y_boundary is not None:
        ax.axhline(y_boundary, color='white', ls='--', lw=2.5, alpha=0.9)
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    plt.tight_layout()
    _save(fig, name)
    plt.close(fig)


def plot_grid(matrix, row_labels, col_labels, row_title, col_title,
              title, cbar_label, name, cmap=CMAP,
              log_scale=None, vmin=None, vmax=None,
              highlight_cell=None, tick_stride=1, font_scale=1.0):
    """Discrete-axis grid heatmap (imshow). Used for action generalization."""
    n_rows, n_cols = matrix.shape
    # auto-size: ~0.4in per cell + margins
    fw = max(3.5, n_cols * 0.4 + 1.2)
    fh = max(2.5, n_rows * 0.35 + 1.0)
    fig, ax = plt.subplots(figsize=(fw, fh))

    valid = matrix[np.isfinite(matrix)]
    vlo = vmin if vmin is not None else (valid.min() if len(valid) else 0)
    vhi = vmax if vmax is not None else (valid.max() if len(valid) else 1)
    use_log = log_scale if log_scale is not None else (
        vhi > 0 and vlo >= 0 and vhi / max(vlo, 1e-6) > 10)
    norm = _make_norm(matrix, use_log, vlo, vhi)

    im = ax.imshow(matrix, cmap=cmap, aspect='equal', norm=norm, origin='lower')
    cbar = fig.colorbar(im, ax=ax, pad=0.03, shrink=0.85)
    cbar.set_label(cbar_label, fontsize=CBAR_LABEL_SIZE)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)

    x_idx = np.arange(0, n_cols, tick_stride)
    y_idx = np.arange(0, n_rows, tick_stride)
    ax.set_xticks(x_idx)
    ax.set_yticks(y_idx)
    ax.set_xticklabels([str(col_labels[i]) for i in x_idx], fontsize=TICK_SIZE * font_scale)
    ax.set_yticklabels([str(row_labels[i]) for i in y_idx], fontsize=TICK_SIZE * font_scale)
    ax.set_xlabel(col_title, fontsize=LABEL_SIZE * font_scale)
    ax.set_ylabel(row_title, fontsize=LABEL_SIZE * font_scale)
    ax.set_title(title, fontsize=TITLE_SIZE * font_scale, pad=8)

    if highlight_cell is not None:
        ri, ci = highlight_cell
        rect = Rectangle((ci - 0.5, ri - 0.5), 1, 1,
                          lw=2, edgecolor='red', facecolor='none')
        ax.add_patch(rect)

    plt.tight_layout()
    _save(fig, name)
    plt.close(fig)


def plot_lines(x_vals, lines_dict, xlabel, ylabel, title, name,
               highlight_x=None, figsize=None, font_scale=1.0):
    """Line plot with optional error bands. Used for unseen radii."""
    fig, ax = plt.subplots(figsize=figsize or FIGSIZE_LINE)
    label_sz = LABEL_SIZE * font_scale
    title_sz = TITLE_SIZE * font_scale
    tick_sz = TICK_SIZE * font_scale
    legend_sz = LEGEND_SIZE * font_scale
    orange_hues = ['#D35400', '#F5B041']
    labels_list = list(lines_dict.keys())
    colors = []
    oi = 0
    for lbl in labels_list:
        if 'CARL' in lbl and 'no params' not in lbl:
            colors.append(REFERENCE_COLOR)
        else:
            colors.append(orange_hues[oi % len(orange_hues)])
            oi += 1
    if not colors:
        colors = [REFERENCE_COLOR]
    for (label, (means, stds)), color in zip(lines_dict.items(), colors):
        ax.plot(x_vals, means, 'o-', label=label, color=color, markersize=3, lw=1.2)
        if stds is not None:
            ax.fill_between(x_vals, means - stds, means + stds, color=color, alpha=0.15)
    if highlight_x is not None:
        ax.axvline(highlight_x, color='red', ls='--', lw=1.2, alpha=0.6,
                   label='Training radius')
    ax.set_xlabel(xlabel, fontsize=label_sz)
    ax.set_ylabel(ylabel, fontsize=label_sz)
    ax.set_title(title, fontsize=title_sz)
    ax.tick_params(labelsize=tick_sz)
    ax.legend(fontsize=legend_sz)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, name)
    plt.close(fig)


def plot_bars(labels, metrics_dict, ylabel, title, name,
              colors=None, figsize=None):
    """Grouped bar chart. Used for selforg baseline comparison.

    Args:
        labels: list of bar group labels (one per method)
        metrics_dict: {metric_name: list_of_values} — one bar group per metric
        colors: list of bar colors (one per label)
    """
    fig, ax = plt.subplots(figsize=figsize or FIGSIZE_BAR)
    n_groups = len(labels)
    n_metrics = len(metrics_dict)
    x = np.arange(n_groups)
    width = 0.8 / max(n_metrics, 1)

    hatches = ['', '///']
    alphas = [0.9, 0.5]
    for idx, (metric_label, values) in enumerate(metrics_dict.items()):
        offset = (idx - (n_metrics - 1) / 2) * width
        bar_colors = colors if colors else [plt.cm.tab10(idx / 10)] * n_groups
        bars = ax.bar(x + offset, values, width, label=metric_label,
                      color=bar_colors, edgecolor='black', linewidth=0.4,
                      alpha=alphas[idx % len(alphas)],
                      hatch=hatches[idx % len(hatches)])
        ax.bar_label(bars, fmt='%.1f', padding=2, fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICK_SIZE, rotation=25, ha='right')
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.set_title(title, fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)

    # Metric legend using hatch/alpha proxy patches (no category legend)
    from matplotlib.patches import Patch
    legend_handles = []
    legend_colors = ['black', 'white']
    for idx, metric_label in enumerate(metrics_dict.keys()):
        legend_handles.append(Patch(
            facecolor=legend_colors[idx % len(legend_colors)],
            edgecolor='black', linewidth=0.8,
            hatch=hatches[idx % len(hatches)],
            label=metric_label))
    ax.legend(handles=legend_handles, fontsize=LEGEND_SIZE + 2, loc='upper right')
    ax.grid(axis='y', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(0, None)
    plt.tight_layout()
    _save(fig, name)
    plt.close(fig)

# Load data
ms_csv = MASS_SWEEP_DIR / 'results.csv'
if not ms_csv.exists():
    print(f'[skip] mass_sweep: no results at {ms_csv}')
    ms_rows = []
else:
    ms_rows = load_csv(ms_csv)
    ms_data = {(float(r['rt']), float(r['ac'])): r for r in ms_rows}
    ms_rt = np.array(sorted({k[0] for k in ms_data}))
    ms_ac = np.array(sorted({k[1] for k in ms_data}))
    print(f'Mass sweep: {len(ms_rt)} RT x {len(ms_ac)} AC')

    def ms_matrix(key):
        mat = np.full((len(ms_ac), len(ms_rt)), np.nan)
        for i, ac in enumerate(ms_ac):
            for j, rt in enumerate(ms_rt):
                if (rt, ac) in ms_data:
                    mat[i, j] = float(ms_data[(rt, ac)][key])
        return mat

    def ms_normalized_error():
        """Mass error / target mass. Skip τ=0."""
        mat = np.full((len(ms_ac), len(ms_rt)), np.nan)
        for i, ac in enumerate(ms_ac):
            for j, rt in enumerate(ms_rt):
                if rt == 0:
                    continue
                if (rt, ac) in ms_data:
                    mat[i, j] = float(ms_data[(rt, ac)]['mean_mass_error']) / rt
        return mat

if ms_rows:
    ms_kw = dict(x_vals=ms_rt, y_vals=ms_ac,
                 xlabel='Reward Target (τ)', ylabel=r'Action Cost ($c$)',
                 x_boundary=RT_MAX_TRAIN, y_boundary=AC_MAX_TRAIN)

    plot_pcolormesh(ms_normalized_error(), **ms_kw,
        title='Normalized Mass Tracking Error',
        cbar_label=r'$|\sum A^t - \tau| \,/\, \tau$',
        name='mass_sweep_norm_error', log_scale=True,
        cbar_ticks=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])

    plot_pcolormesh(ms_matrix('soliton_pct'), **ms_kw,
        title='Soliton Formation Rate',
        cbar_label='Soliton %',
        name='mass_sweep_soliton_pct')

    plot_pcolormesh(ms_matrix('mean_return'), **ms_kw,
        title='Episode Return',
        cbar_label='Mean Return',
        name='mass_sweep_return')

    plot_pcolormesh(ms_matrix('mean_action_rate'), **ms_kw,
        title='Action Rate',
        cbar_label='Action Rate',
        name='mass_sweep_action_rate')

    plot_pcolormesh(ms_matrix('mean_action_efficiency'), **ms_kw,
        title='Action Efficiency',
        cbar_label='Error / Action',
        name='mass_sweep_action_efficiency')

    # --- Soliton characteristics (if available) ---
    if 'soliton_mass_mean' in ms_rows[0]:
        plot_pcolormesh(ms_matrix('soliton_mass_mean'), **ms_kw,
            title='Soliton Mass',
            cbar_label='Mean Soliton Mass',
            name='mass_sweep_soliton_mass')

    if 'soliton_speed_mean' in ms_rows[0]:
        plot_pcolormesh(ms_matrix('soliton_speed_mean'), **ms_kw,
            title='Soliton Speed',
            cbar_label='Mean COM Speed (px/step)',
            name='mass_sweep_soliton_speed')
else:
    print('[skip] mass_sweep plots: no data')

# Load data
ag_csv = ACTION_GEN_DIR / 'results.csv'
if not ag_csv.exists():
    print(f'[skip] action_generalization: no results at {ag_csv}')
    ag_rows = []
else:
    ag_rows = load_csv(ag_csv)
    ag_data = {}
    for r in ag_rows:
        key = (int(r['action_radius']), float(r['action_magnitude']),
               float(r['rt']), float(r['ac']))
        ag_data.setdefault(key, []).append(r)

    ag_radii = sorted({k[0] for k in ag_data})
    ag_mags  = sorted({k[1] for k in ag_data})
    ag_rts   = sorted({k[2] for k in ag_data})
    ag_acs   = sorted({k[3] for k in ag_data})
    print(f'Action gen: {len(ag_radii)} radii x {len(ag_mags)} magnitudes')

    def ag_matrix(metric_key):
        """rows=radius, cols=magnitude, averaged over RT/AC and duplicate rows."""
        mat = np.full((len(ag_radii), len(ag_mags)), np.nan)
        for i, rad in enumerate(ag_radii):
            for j, mag in enumerate(ag_mags):
                vals = []
                for rt in ag_rts:
                    for ac in ag_acs:
                        for row in ag_data.get((rad, mag, rt, ac), []):
                            vals.append(float(row[metric_key]))
                if vals:
                    mat[i, j] = np.mean(vals)
        return mat

    # Find training cell
    ag_highlight = None
    if TRAINING_ACTION_RADIUS in ag_radii and TRAINING_ACTION_MAG in ag_mags:
        ag_highlight = (ag_radii.index(TRAINING_ACTION_RADIUS),
                        ag_mags.index(TRAINING_ACTION_MAG))

if ag_rows:
    ag_kw = dict(row_labels=ag_radii, col_labels=ag_mags,
                 row_title=r'Action Radius ($R_a$)', col_title=r'Action Magnitude ($M_a$)',
                 highlight_cell=ag_highlight)

    plot_grid(ag_matrix('mean_mass_error'), **ag_kw,
        title='Action Generalization: Mass Error',
        cbar_label='Mean |M_t − τ|',
        name='action_gen_mass_error')

    plot_grid(ag_matrix('soliton_pct'), **ag_kw,
        title='Action Generalization: Soliton %',
        cbar_label='Soliton %',
        name='action_gen_soliton_pct',
        log_scale=False,
        tick_stride=2, font_scale=1.15)
else:
    print('[skip] action_generalization plots: no data')

# Load data (skip if not available)
ur_csv = UNSEEN_RADII_DIR / 'results.csv'
if not ur_csv.exists():
    print(f'[skip] unseen_radii: no results at {ur_csv}')
    ur_rows = []
else:
    ur_rows = load_csv(ur_csv)
    # Group by method
    ur_methods = sorted({r.get('method', 'dqn') for r in ur_rows})
    ur_radii = sorted({float(r['R']) for r in ur_rows})
    print(f'Unseen radii: {len(ur_radii)} R values, methods: {ur_methods}')

    # Aggregate per (method, R)
    ur_per_method = {}
    for method in ur_methods:
        method_rows = [r for r in ur_rows if r.get('method', 'dqn') == method]
        err_means, err_stds, sol_means = [], [], []
        for R in ur_radii:
            errs = [float(r['mean_mass_error']) for r in method_rows if float(r['R']) == R]
            if errs:
                err_means.append(np.mean(errs))
                err_stds.append(np.std(errs))
            else:
                err_means.append(np.nan)
                err_stds.append(np.nan)
            if 'soliton_pct' in method_rows[0]:
                pcts = [float(r['soliton_pct']) for r in method_rows if float(r['R']) == R]
                sol_means.append(np.mean(pcts) if pcts else np.nan)
        label = METHOD_META.get(method, (method, 'baseline'))[0]
        ur_per_method[method] = {
            'label': label,
            'err_means': np.array(err_means),
            'err_stds': np.array(err_stds),
            'sol_means': np.array(sol_means) if sol_means else None,
        }

if ur_rows:
    err_lines = {v['label']: (v['err_means'], v['err_stds']) for v in ur_per_method.values()}
    plot_lines(
        ur_radii, err_lines,
        xlabel=r'Kernel Radius ($\rho$)', ylabel='Mean |M_t − τ|',
        title='Mass Tracking Error',
        name='unseen_radii_degradation',
        highlight_x=TRAINING_R,
        font_scale=1.15)

    has_soliton = any(v['sol_means'] is not None for v in ur_per_method.values())
    if has_soliton:
        sol_lines = {v['label']: (v['sol_means'], None)
                     for v in ur_per_method.values() if v['sol_means'] is not None}
        plot_lines(
            ur_radii, sol_lines,
            xlabel=r'Kernel Radius ($\rho$)', ylabel='Soliton %',
            title='Soliton Formation Rate',
            name='unseen_radii_soliton_pct',
            highlight_x=TRAINING_R,
            figsize=(3.8, 3.8),
            font_scale=0.9)
else:
    print('[skip] unseen_radii plots: no data')

from collections import defaultdict

def load_novel_rules(variant_dir):
    """Load and aggregate novel rules results for one kernel variant."""
    csv_path = variant_dir / 'results.csv'
    if not csv_path.exists():
        return None, None, None
    rows = load_csv(csv_path)
    has_rt_ac = 'reward_target' in rows[0]

    if has_rt_ac:
        agg = defaultdict(list)
        for r in rows:
            agg[(float(r['mu']), float(r['sigma']))].append(r)
        data = {}
        for (mu, sigma), rs in agg.items():
            data[(mu, sigma)] = {
                'soliton_pct': max(float(r['soliton_pct']) for r in rs),
                'mean_mass_error': min(float(r['mean_mass_error']) for r in rs),
                'mean_return': max(float(r['mean_return']) for r in rs),
                'mean_action_rate': np.mean([float(r['mean_action_rate']) for r in rs]),
            }
    else:
        data = {(float(r['mu']), float(r['sigma'])): r for r in rows}

    mu_vals = np.array(sorted({k[0] for k in data}))
    sigma_vals = np.array(sorted({k[1] for k in data}))
    return data, mu_vals, sigma_vals

if not NOVEL_RULES_VARIANTS:
    print('[skip] No novel rules variants found')
else:
    for variant in NOVEL_RULES_VARIANTS:
        variant_dir = POLICY_DIR / variant
        nr_data, nr_mu, nr_sigma = load_novel_rules(variant_dir)
        if nr_data is None:
            print(f'[skip] {variant}: no results.csv')
            continue

        print(f'{variant}: {len(nr_mu)} μ x {len(nr_sigma)} σ')

        def nr_matrix(key):
            mat = np.full((len(nr_mu), len(nr_sigma)), np.nan)
            for i, mu in enumerate(nr_mu):
                for j, sigma in enumerate(nr_sigma):
                    if (mu, sigma) in nr_data:
                        val = nr_data[(mu, sigma)]
                        mat[i, j] = float(val[key]) if isinstance(val, dict) else float(val.get(key, 'nan'))
            return mat

        nr_kw = dict(x_vals=nr_sigma, y_vals=nr_mu,
                     xlabel='σ (growth width)', ylabel='μ (growth center)')

        # Extract β description from variant name for title
        beta_desc = variant.replace('novel_rules_', '')

        plot_pcolormesh(nr_matrix('soliton_pct'), **nr_kw,
            title=f'Soliton Rate ({beta_desc})',
            cbar_label='Soliton %',
            name=f'{variant}_soliton_pct',
            vmin=0, vmax=100, log_scale=False)

        plot_pcolormesh(nr_matrix('mean_mass_error'), **nr_kw,
            title=f'Mass Error ({beta_desc})',
            cbar_label='Mean |M_t − τ|',
            name=f'{variant}_mass_error',
            log_scale=True)

# ---- Discover novel-rules folders with R × kernel structure ----
import re
from collections import defaultdict as _dd

_NR_ROOT = POLICY_DIR
_NR_PATTERN = re.compile(
    r'^novel_rules_(?:R(\d+)_)?(k\d+_b[\d_]+)$'
)

# Parse all novel_rules folders into {R: {kernel_tag: Path}}
_nr_grid = _dd(dict)  # R_val -> {kernel_tag -> dir}
for d in sorted(_NR_ROOT.iterdir()) if _NR_ROOT.exists() else []:
    m = _NR_PATTERN.match(d.name)
    if m and d.is_dir() and (d / 'results.csv').exists():
        R_val = int(m.group(1)) if m.group(1) else 0
        _nr_grid[R_val][m.group(2)] = d

_R_vals = sorted(_nr_grid.keys())
# Collect all kernel tags across R values, preserving order
_kernel_tags_all = list(dict.fromkeys(
    tag for R in _R_vals for tag in sorted(_nr_grid[R].keys())
))
# Only plot a subset of kernels for the aggregate grid
_GRID_KERNEL_TAGS = ['k0_b1', 'k4_b2_4_1_5', 'k8_b1_1_1']
_kernel_tags = [t for t in _kernel_tags_all if t in _GRID_KERNEL_TAGS]
n_rows_nr = len(_R_vals)
n_cols_nr = len(_kernel_tags)

print(f'Novel rules grid: {n_rows_nr} R values x {n_cols_nr} kernels')
print(f'  R = {_R_vals}')
print(f'  kernels = {_kernel_tags}')

import matplotlib.gridspec as gridspec

# ---- Clean axis limits from data ----
# (Hardcoded from the data: mu in [0.20, 0.40], sigma in [0.02, 0.06])
_MU_MIN, _MU_MAX = 0.20, 0.40
_SIG_MIN, _SIG_MAX = 0.02, 0.06


# --- Shared font sizes for novel rules grids ---
_NR_FONT_RHO    = 21   # rho row labels
_NR_FONT_BETA   = 14   # beta column titles
_NR_FONT_TICK   = 16   # axis tick labels
_NR_FONT_AXIS   = 21   # sigma/mu axis labels
_NR_FONT_CBAR   = 20   # colorbar label
_NR_FONT_CBTICK = 16   # colorbar tick labels

def _plot_novel_rules_grid(grid_data, norm, cbar_label, save_name):
    """Small-multiples grid of (mu, sigma) heatmaps across R x kernel."""
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})

    panel_size = 2.2
    fig_w = n_cols_nr * panel_size + 3.0
    fig_h = n_rows_nr * panel_size + 1.8

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(n_rows_nr, n_cols_nr, figure=fig,
        wspace=0.08, hspace=0.20,
        left=0.14, right=0.87, bottom=0.10, top=0.90)

    for ri, R in enumerate(_R_vals):
        for ci, ktag in enumerate(_kernel_tags):
            ax = fig.add_subplot(gs[ri, ci])
            if (R, ktag) in grid_data:
                mat, mu, sigma = grid_data[(R, ktag)]
                ax.pcolormesh(
                    _centers_to_edges(sigma), _centers_to_edges(mu),
                    mat, cmap=CMAP, norm=norm, shading='flat', rasterized=True)
            else:
                ax.set_facecolor('#eaeaea')

            ax.set_xlim(_SIG_MIN, _SIG_MAX)
            ax.set_ylim(_MU_MIN, _MU_MAX)
            ax.set_xticks([_SIG_MIN, _SIG_MAX])
            ax.set_yticks([_MU_MIN, _MU_MAX])

            if ci == 0:
                if ri == n_rows_nr - 1:
                    ax.tick_params(axis='y', labelsize=_NR_FONT_TICK, length=2, pad=2)
                else:
                    ax.tick_params(axis='y', labelleft=False, length=2)
            else:
                ax.tick_params(axis='y', labelleft=False, length=0)

            if ri == n_rows_nr - 1 and ci == 0:
                ax.tick_params(axis='x', labelsize=_NR_FONT_TICK, length=2, pad=2)
            else:
                ax.tick_params(axis='x', labelbottom=False, length=0)

            if ri == 0:
                ax.set_title(_beta_label(ktag), fontsize=_NR_FONT_BETA, pad=8)

            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color('#888888')

    # Rho labels at fixed x position for alignment
    rho_x = gs.left - 0.08
    for ri, R in enumerate(_R_vals):
        row_pos = gs[ri, 0].get_position(fig)
        row_center_y = (row_pos.y0 + row_pos.y1) / 2
        fig.text(rho_x, row_center_y, f'$\\rho={R}$',
                 ha='center', va='center', fontsize=_NR_FONT_RHO)

    fig.text(0.50, 0.02, r'$\sigma$ (growth width)', ha='center', fontsize=_NR_FONT_AXIS)
    fig.text(0.02, 0.50, r'$\mu$ (growth center)', ha='center', va='center',
             fontsize=_NR_FONT_AXIS, rotation='vertical')

    cbar_ax = fig.add_axes([0.89, 0.12, 0.02, 0.76])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cbar_ax)
    cb.set_label(cbar_label, fontsize=_NR_FONT_CBAR)
    cb.ax.tick_params(labelsize=_NR_FONT_CBTICK, length=2)

    _save(fig, save_name)
    plt.close(fig)


if n_rows_nr > 0 and n_cols_nr > 0:
    _grid_data = {}
    for R in _R_vals:
        for ktag in _kernel_tags:
            if ktag not in _nr_grid[R]:
                continue
            data, mu, sigma = load_novel_rules(_nr_grid[R][ktag])
            if data is None:
                continue
            mat = np.full((len(mu), len(sigma)), np.nan)
            for i, m in enumerate(mu):
                for j, s in enumerate(sigma):
                    if (m, s) in data:
                        val = data[(m, s)]
                        mat[i, j] = float(val['soliton_pct']) if isinstance(val, dict) else float(val.get('soliton_pct', 'nan'))
            _grid_data[(R, ktag)] = (mat, mu, sigma)

    import yaml as _yaml
    # Build ktag → beta label mapping from eval_args.yaml files
    _beta_labels = {}
    for R in _R_vals:
        for ktag, d in _nr_grid[R].items():
            if ktag in _beta_labels:
                continue
            ea = d / 'eval_args.yaml'
            if ea.exists():
                with open(ea) as f:
                    args = _yaml.safe_load(f)
                bvals = args.get('beta', [1.0])
                _beta_labels[ktag] = r'$\beta$=' + f'[{",".join(f"{v:g}" for v in bvals)}]'

    def _beta_label(ktag):
        return _beta_labels.get(ktag, ktag)

    # --- Build final mass data ---
    _grid_mass = {}
    for R in _R_vals:
        for ktag in _kernel_tags:
            if ktag not in _nr_grid[R]:
                continue
            rows = load_csv(_nr_grid[R][ktag] / 'results.csv')
            agg = defaultdict(list)
            for r in rows:
                val = r.get('mean_final_mass', 'nan')
                if val and val != 'nan':
                    agg[(float(r['mu']), float(r['sigma']))].append(float(val))
            all_mu = np.array(sorted({float(r['mu']) for r in rows}))
            all_sigma = np.array(sorted({float(r['sigma']) for r in rows}))
            mat = np.full((len(all_mu), len(all_sigma)), np.nan)
            for i, m in enumerate(all_mu):
                for j, s in enumerate(all_sigma):
                    if (m, s) in agg:
                        mat[i, j] = np.mean(agg[(m, s)])
            _grid_mass[(R, ktag)] = (mat, all_mu, all_sigma)

    # --- Combined soliton % + final mass figure (side by side) ---
    def _plot_novel_rules_combined(sol_data, mass_data, save_name):
        plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})

        n_sections = 2  # soliton %, final mass
        panel_size = 1.8
        fig_w = n_sections * n_cols_nr * panel_size + 4.0
        fig_h = n_rows_nr * panel_size + 2.0

        fig = plt.figure(figsize=(fig_w, fig_h))
        # Outer grid: 1 row, 2 metric columns with colorbars
        outer_gs = gridspec.GridSpec(1, n_sections, figure=fig,
            wspace=0.35, left=0.06, right=0.92, bottom=0.10, top=0.88)

        # Norms
        sol_norm = Normalize(vmin=0, vmax=100)
        mass_vals = np.concatenate([mat.ravel() for mat, _, _ in mass_data.values()])
        mass_vals = mass_vals[np.isfinite(mass_vals)]
        mass_norm = LogNorm(vmin=max(mass_vals.min(), 1), vmax=mass_vals.max(), clip=True)

        sections = [
            (sol_data, sol_norm, 'Soliton %'),
            (mass_data, mass_norm, 'Mean Final Mass'),
        ]

        for si, (grid_data, norm, cbar_label) in enumerate(sections):
            inner_gs = gridspec.GridSpecFromSubplotSpec(
                n_rows_nr, n_cols_nr, subplot_spec=outer_gs[si],
                wspace=0.08, hspace=0.12)

            for ri, R in enumerate(_R_vals):
                for ci, ktag in enumerate(_kernel_tags):
                    ax = fig.add_subplot(inner_gs[ri, ci])
                    if (R, ktag) in grid_data:
                        mat, mu, sigma = grid_data[(R, ktag)]
                        ax.pcolormesh(
                            _centers_to_edges(sigma), _centers_to_edges(mu),
                            mat, cmap=CMAP, norm=norm, shading='flat', rasterized=True)
                    else:
                        ax.set_facecolor('#eaeaea')

                    ax.set_xlim(_SIG_MIN, _SIG_MAX)
                    ax.set_ylim(_MU_MIN, _MU_MAX)
                    ax.set_xticks([_SIG_MIN, _SIG_MAX])
                    ax.set_yticks([_MU_MIN, _MU_MAX])

                    if ci == 0:
                        if ri == n_rows_nr - 1:
                            ax.tick_params(axis='y', labelsize=_NR_FONT_TICK, length=2, pad=2)
                        else:
                            ax.tick_params(axis='y', labelleft=False, length=2)
                    else:
                        ax.tick_params(axis='y', labelleft=False, length=0)

                    if ri == n_rows_nr - 1 and ci == 0:
                        ax.tick_params(axis='x', labelsize=_NR_FONT_TICK, length=2, pad=2)
                    else:
                        ax.tick_params(axis='x', labelbottom=False, length=0)

                    # Beta titles on top row of each section
                    if ri == 0:
                        ax.set_title(_beta_label(ktag), fontsize=_NR_FONT_BETA, pad=6)

                    for spine in ax.spines.values():
                        spine.set_linewidth(0.4)
                        spine.set_color('#888888')

            # Rho labels at fixed x position for alignment within each section
            sec_bbox = outer_gs[si].get_position(fig)
            rho_x = sec_bbox.x0 - 0.04
            for ri, R in enumerate(_R_vals):
                row_pos = inner_gs[ri, 0].get_position(fig)
                row_center_y = (row_pos.y0 + row_pos.y1) / 2
                fig.text(rho_x, row_center_y, f'$\\rho={R}$',
                         ha='center', va='center', fontsize=_NR_FONT_RHO)

            # Colorbar to the right of each section
            cbar_x = sec_bbox.x1 + 0.008
            cbar_ax = fig.add_axes([cbar_x, sec_bbox.y0 + 0.02, 0.012, sec_bbox.y1 - sec_bbox.y0 - 0.04])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cbar_ax)
            cb.set_label(cbar_label, fontsize=_NR_FONT_CBAR)
            cb.ax.tick_params(labelsize=_NR_FONT_CBTICK, length=2)

        fig.text(0.50, 0.02, r'$\sigma$ (growth width)', ha='center', fontsize=_NR_FONT_AXIS)
        fig.text(0.01, 0.50, r'$\mu$ (growth center)', ha='center', va='center',
                 fontsize=_NR_FONT_AXIS, rotation='vertical')

        _save(fig, save_name)
        plt.close(fig)

    _plot_novel_rules_combined(_grid_data, _grid_mass, 'novel_rules_grid_combined')

    # Also save individual grids
    _plot_novel_rules_grid(
        _grid_data, Normalize(vmin=0, vmax=100),
        'Soliton %', 'novel_rules_grid_soliton_pct')
    _all_mass_vals = np.concatenate([mat.ravel() for mat, _, _ in _grid_mass.values()])
    _all_mass_vals = _all_mass_vals[np.isfinite(_all_mass_vals)]
    _plot_novel_rules_grid(
        _grid_mass,
        LogNorm(vmin=max(_all_mass_vals.min(), 1), vmax=_all_mass_vals.max(), clip=True),
        'Mean Final Mass', 'novel_rules_grid_mean_final_mass')
else:
    print('[skip] novel rules grid: no data found')

# Load per-method results from selforg eval
if not SELFORG_DIR.exists():
    print(f'[skip] selforg: no results at {SELFORG_DIR}')
    so_methods = []
else:
    so_methods = sorted([
        d.name for d in SELFORG_DIR.iterdir()
        if d.is_dir() and (d / 'results.csv').exists()
    ])
    print(f'Self-org methods found: {so_methods}')

    so_stats = []
    for method in so_methods:
        rows = load_csv(SELFORG_DIR / method / 'results.csv')
        total = len(rows)
        stable = sum(1 for r in rows if r['is_stable'] == 'True')
        unique_params = len(set(r['param_idx'] for r in rows if r['is_stable'] == 'True'))
        label, is_ref = METHOD_META.get(method, (method, False))
        so_stats.append({
            'key': method,
            'label': label,
            'is_reference': is_ref,
            'total': total,
            'stable': stable,
            'soliton_pct': 100.0 * stable / total if total > 0 else 0.0,
            'unique_params': unique_params,
        })

    # Sort by soliton rate descending
    so_stats.sort(key=lambda d: d['soliton_pct'], reverse=True)
    n_total_params = max(len(set(r['param_idx'] for r in load_csv(SELFORG_DIR / so_methods[0] / 'results.csv'))), 1)

    for s in so_stats:
        print(f"  {s['label']:22s}  soliton={s['soliton_pct']:5.1f}%  "
              f"({s['stable']}/{s['total']} episodes, {s['unique_params']} unique rules)")

if so_methods:
    so_labels = [s['label'] for s in so_stats]
    so_colors = [REFERENCE_COLOR if s['is_reference'] else OTHER_COLOR for s in so_stats]
    so_sol_pct = [s['soliton_pct'] for s in so_stats]
    so_param_pct = [100.0 * s['unique_params'] / n_total_params for s in so_stats]

    plot_bars(
        so_labels,
        {'Episode success rate (%)': so_sol_pct,
         f'Rule coverage (%)': so_param_pct},
        ylabel='Percentage (%)',
        title='Baselines Comparison',
        name='selforg_comparison',
        colors=so_colors,
        figsize=(7.5, 4.5),
    )
else:
    print('[skip] selforg plots: no data')


# ==================== VELOCITY DIRECTION TASK ====================

import json

VELOCITY_EVAL_DIR = (
    EXPERIMENTS_DIR
    / 'dqn_lenia_velocity__velocity_v3_quadrant_holdout__prompt-head'
    / 'eval_grid'
)
_vel_json = VELOCITY_EVAL_DIR / 'results.json'

if not _vel_json.exists():
    print(f'[skip] velocity direction: no results at {_vel_json}')
else:
    with open(_vel_json) as f:
        vel_results = json.load(f)

    # Extract per-cell metrics
    vel_cells = {c['name']: c for c in vel_results['cells']}
    print(f'Velocity direction: {len(vel_cells)} cells, '
          f'{vel_results["episodes_per_cell"]} episodes each')

    # --- Grouped bar chart: cosine similarity (2 groups x 2 bars) ---
    groups = ['Train solitons', 'Holdout solitons']
    bar_labels = ['Train directions', 'Holdout directions']
    cos_sims = np.array([
        [vel_cells['train_solitons__train_quads']['mean_cos_sim'],
         vel_cells['train_solitons__holdout_quads']['mean_cos_sim']],
        [vel_cells['holdout_solitons__train_quads']['mean_cos_sim'],
         vel_cells['holdout_solitons__holdout_quads']['mean_cos_sim']],
    ])
    cos_stds = np.array([
        [vel_cells['train_solitons__train_quads']['std_cos_sim'],
         vel_cells['train_solitons__holdout_quads']['std_cos_sim']],
        [vel_cells['holdout_solitons__train_quads']['std_cos_sim'],
         vel_cells['holdout_solitons__holdout_quads']['std_cos_sim']],
    ])

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(groups))
    width = 0.32
    colors_vel = ['#2563eb', '#93c5fd']  # dark / light blue

    for j, (label, color) in enumerate(zip(bar_labels, colors_vel)):
        offset = (j - 0.5) * width
        bars = ax.bar(x + offset, cos_sims[:, j], width,
                      yerr=cos_stds[:, j], capsize=3,
                      label=label, color=color,
                      edgecolor='black', linewidth=0.4)
        ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=TICK_SIZE)
    ax.set_ylabel('Cosine Similarity', fontsize=LABEL_SIZE)
    ax.set_title('Direction Steering: Generalisation', fontsize=TITLE_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.legend(fontsize=LEGEND_SIZE, loc='lower left')
    ax.set_ylim(0, 1.15)
    ax.axhline(0, color='black', lw=0.5)
    ax.grid(axis='y', alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    _save(fig, 'velocity_direction_generalisation')
    plt.close(fig)
