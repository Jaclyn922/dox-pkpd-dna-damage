"""Part 1 figures from the MATLAB results (all Part 1 figures are made here, not in MATLAB).

Run after run_fig3_pkpd (from the repository root):  python part1_pkpd/make_figures.py
Reads results/pk-pd/*.csv and data/observations.csv; writes PNG files to figures/pk-pd/.

  fit_cb.png        fitted cell counts, free Hill killing, three bound-drug inputs
  fit_kill.png      fitted cell counts, fitted k_BF, three killing functions
  cb.png            bound-drug trajectories C_B(t) of the three free-Hill models
  kill.png          effective killing rate of the three free-Hill models
  residual_1..3.png scaled residuals for each bound-drug input (fixed / zero / dynamic)
  kbf_profiles.png  profile of the fit error over fixed values of k_BF (dynamic models)
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / 'results/pk-pd'
OUT = ROOT / 'figures/pk-pd'
LETTERS = 'abcdefghi'
COLORS = ['#12658a', '#c36a10', '#98426c']
DARK = '#183448'
GAP = '#e4e9ed'

# Model ids follow summary.csv: 1-3 fixed plateau, 4-6 dynamic with k_BF = 0, 7-9 dynamic with fitted
# k_BF; within each block: linear, Hill with n = 1, Hill with fitted n.
INPUT_LABELS = ['Fixed plateau', 'Dynamic, k_BF = 0', 'Dynamic, fitted k_BF']
KILL_LABELS = ['Linear', 'Hill, n = 1', 'Hill, fitted n']

Y_LABELS = {
    'N': 'Cell count (thousands)',
    'scaled_residual': 'Scaled residual (predicted - observed)',
    'CB_nM': 'Bound drug C_B (nM)',
    'kill_h_inv': 'Effective killing rate (1/h)',
}
Y_TICKS = {
    'N': np.arange(0, 40001, 10000),
    'scaled_residual': np.linspace(-.8, .8, 5),
    'CB_nM': np.arange(0, 1001, 200),
    'kill_h_inv': np.linspace(0, .04, 5),
}
X_TICKS = np.arange(0, 751, 150)


def read(file):
    if not file.exists():
        raise SystemExit(f'{file} not found. Run run_fig3_pkpd in MATLAB first.')
    with file.open(newline='') as stream:
        return list(csv.DictReader(stream))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def group(rows):
    result = {}
    for row in rows:
        key = int(row['model_id']), int(row['panel_id'])
        result.setdefault(key, []).append(row)
    return result


def load():
    """Load the MATLAB outputs and check that the stored residuals reproduce the stored SSE."""
    summary = read(FULL / 'summary.csv')
    curves = group(read(FULL / 'curves.csv'))
    residuals = group(read(FULL / 'residuals.csv'))
    observations = {j: [] for j in range(1, 10)}
    for r in read(ROOT / 'data/observations.csv'):
        observations[LETTERS.index(r['panel']) + 1].append(r)
    for r in summary:
        sse = 0
        for j, panel in enumerate(LETTERS, 1):
            rr = residuals[int(r['model_id']), j]
            obs = observations[j]
            np.testing.assert_allclose(column(rr, 'time_h'), column(obs, 'time_h'), atol=1e-9)
            y = column(obs, 'cells')
            error = (column(rr, 'predicted_N') - y) / y.max()
            np.testing.assert_allclose(error, column(rr, 'scaled_residual'), atol=1e-12)
            part = error @ error
            assert abs(part - float(r['SSE_' + panel])) < 1e-10
            sse += part
        assert abs(sse - float(r['SSE'])) < 1e-10
    return summary, curves, residuals, observations


def figure_grid(title, ids, labels, metric, data, observations):
    """3 x 3 grid (panels a-i) with three models overlaid; same axes in every panel."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    fig.suptitle(title, x=.06, y=.97, ha='left', fontsize=18, weight='bold', color=DARK)
    y_ticks = Y_TICKS[metric]
    first = axes[0, 0]
    first.set(xticks=X_TICKS, xlim=(X_TICKS[0], X_TICKS[-1]),
              yticks=y_ticks, ylim=(y_ticks[0], y_ticks[-1]))
    if metric == 'N':
        first.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}'))
    fig.subplots_adjust(left=.075, right=.977, bottom=.10, top=.85, wspace=.24, hspace=.45)

    markers = ('o', '+', 'x')
    if metric == 'scaled_residual':
        legend = [Line2D([], [], color=c, marker=m, ls='none', label=l)
                  for c, m, l in zip(COLORS, markers, labels)]
    else:
        legend = [Line2D([], [], color=c, lw=2.4, label=l) for c, l in zip(COLORS, labels)]
    if metric == 'N':
        legend.append(Line2D([], [], marker='o', ls='none', color='white', markerfacecolor='black',
                             markeredgecolor='white', markersize=7, label='Observations'))
    legend += [Line2D([], [], color='#566775', ls=':', label='Washout'),
               Patch(facecolor=GAP, label='After last observation')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.055, .935),
               ncol=len(legend), frameon=False, fontsize=10)

    for j, ax in enumerate(axes.flat, 1):
        obs = observations[j]
        x = column(obs, 'time_h')
        wash = int(float(obs[0]['wash_h']))
        ax.axvspan(x[-1], X_TICKS[-1], color=GAP, zorder=0)
        ax.axvline(wash, color='#526573', lw=1.2, ls=':', zorder=1)
        if metric == 'scaled_residual':
            ax.axhline(0, lw=.8, color='#84939e')
        for model, color, marker in zip(ids, COLORS, markers):
            series = data[model, j]
            xx, yy = column(series, 'time_h'), column(series, metric)
            if metric == 'scaled_residual':
                ax.scatter(xx, yy, color=color, s=14, marker=marker, zorder=3)
            else:
                ax.plot(xx, yy, color=color, lw=1.8)
        if metric == 'N':
            ax.scatter(x, column(obs, 'cells'), s=18, facecolor='#181b20', edgecolor='white',
                       linewidth=.55, zorder=5, clip_on=False)
        ax.set_title(f"{LETTERS[j - 1]}   {float(obs[0]['dose_nM']):.3g} nM, {wash} h wash, {len(x)} points",
                     fontsize=12, loc='left', color=DARK, weight='bold', pad=6)
        ax.grid(axis='y', color='#d4dce2', lw=.5, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=9, length=3, labelbottom=True, labelleft=True)
    fig.supylabel(Y_LABELS[metric], x=.012, fontsize=12)
    fig.supxlabel('Time since dosing (h)', y=.045, fontsize=12)
    return fig


def kbf_profiles(summary):
    """SSE after refitting all other parameters at each fixed k_BF, for the three dynamic models."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    best = {r['model']: r for r in summary}
    params = {}
    for r in read(FULL / 'parameters.csv'):
        if r['parameter'] == 'kBF':
            params[r['model']] = float(r['estimate'])
    for ax, name, label in zip(axes, ['dynamic_linear', 'dynamic_hill1', 'dynamic_hill'], KILL_LABELS):
        prof = read(FULL / f'{name}_kbf_profile.csv')
        k, sse = column(prof, 'kBF_fixed'), column(prof, 'SSE')
        positive = k > 0
        ax.semilogx(k[positive], sse[positive], 'o-', color=COLORS[0], ms=4, lw=1.4)
        ax.axhline(sse[~positive][0], color='k', ls='--', lw=1, label='k_BF = 0')
        ax.axvline(params[name], color=COLORS[1], ls=':', lw=1.5,
                   label=f"best fit, SSE = {float(best[name]['SSE']):.3f}")
        ax.set(title=label, xlabel='Fixed k_BF (1/h)')
        ax.grid(alpha=.3)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Fit error (SSE)')
    fig.suptitle('k_BF profiles of the dynamic models', x=.06, ha='left', fontsize=15,
                 weight='bold', color=DARK)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, curves, residuals, observations = load()
    sets = [
        ('fit_cb', 'Fitted cell counts: three bound-drug inputs (Hill, fitted n)',
         [3, 6, 9], INPUT_LABELS, 'N'),
        ('fit_kill', 'Fitted cell counts: three killing functions (fitted k_BF)',
         [7, 8, 9], KILL_LABELS, 'N'),
        ('cb', 'Bound drug C_B(t) (Hill, fitted n)', [3, 6, 9], INPUT_LABELS, 'CB_nM'),
        ('kill', 'Effective killing rate (Hill, fitted n)', [3, 6, 9], INPUT_LABELS, 'kill_h_inv'),
    ]
    for k, label in enumerate(INPUT_LABELS):
        sets.append((f'residual_{k + 1}', f'Scaled residuals: {label}',
                     list(range(3 * k + 1, 3 * k + 4)), KILL_LABELS, 'scaled_residual'))
    for name, title, ids, labels, metric in sets:
        data = residuals if metric == 'scaled_residual' else curves
        fig = figure_grid(title, ids, labels, metric, data, observations)
        fig.savefig(OUT / f'{name}.png', dpi=150)
        plt.close(fig)
        print('saved', OUT / f'{name}.png')
    fig = kbf_profiles(summary)
    fig.savefig(OUT / 'kbf_profiles.png', dpi=150)
    plt.close(fig)
    print('saved', OUT / 'kbf_profiles.png')


if __name__ == '__main__':
    main()
