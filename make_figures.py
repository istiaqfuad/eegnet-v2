"""Generate the paper's figures from the canonical result files.

Figures are designed at final print size (3.46 in = one IEEE column) so fonts
render at their nominal point size when included at LaTeX columnwidth. Legends
sit outside the axes; grids are hairlines; series colors are the validated
light-mode categorical palette (gray = deliberate de-emphasis of the baseline).

Outputs (into figs/):
  fig_ablation.pdf    — alignment x TTA on IV-2a LOSO (connected dot plot,
                        3 seeds, +/- seed std)
  fig_persubject.pdf  — per-subject IV-2a LOSO, RA vs RA+IM-TTA (seed-averaged)
  fig_collapse.pdf    — class-collapse diagnostics: per-step predicted-class
                        histograms, Tent vs IM, two representative subjects
  fig_sweep.pdf       — TTA steps sweep + lambda sweep (from sweep/*.json)

Usage: python make_figures.py [--figs-dir figs]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# --- print-size design: 1 IEEE column = 3.46 in ---------------------------
COL = 3.46
plt.rcParams.update({
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
    'legend.fontsize': 6.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#c3c2b7', 'axes.linewidth': 0.6,
    'xtick.color': '#898781', 'ytick.color': '#898781',
    'axes.labelcolor': '#52514e', 'text.color': '#0b0b0b',
})
INK, MUTED = '#0b0b0b', '#898781'
# Categorical slots (validated, light surface); GRAY is de-emphasis, not a slot
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
VIOLET, MAGENTA, RED = '#4a3aa7', '#e87ba4', '#e34948'
GRAY = '#898781'


def grid(ax):
    ax.grid(axis='y', color='#e1e0d9', lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def load_groups(pattern):
    """-> {config: {seed: [per-subject accs]}} for 9-row CSVs.

    Config keys are normalized: the 'results_loso_iv2a_unified_' /
    'results_*_honest_*' filename prefix is stripped, so a file
    results_loso_iv2a_unified_v2_ra_off_s42.csv yields key 'v2_ra_off'.
    """
    data = defaultdict(dict)
    for p in glob.glob(pattern):
        cfg, seed = os.path.basename(p)[:-4].rsplit('_s', 1)
        for prefix in ('results_loso_iv2a_unified_', 'results_loso_iv2b_unified_',
                       'results_within_honest_', 'results_within-pure_honest_'):
            cfg = cfg.replace(prefix, '')
        import csv as _csv
        rows = list(_csv.DictReader(open(p)))
        if len(rows) == 9:
            data[cfg][seed] = [float(r['test_acc']) for r in rows]
    return data


def seed_mean(data, cfg):
    """Mean over seeds of the per-subject mean, +/- std over seed-means."""
    seed_means = [np.mean(v) for v in data[cfg].values()]
    return np.mean(seed_means), (np.std(seed_means, ddof=1)
                                  if len(seed_means) > 1 else 0.0)


def fig_ablation(results_dir, out):
    """Grouped bars: alignment x TTA, error caps = seed std."""
    d = load_groups(os.path.join(results_dir, 'results_loso_iv2a_unified_v2_*.csv'))
    aligns = ['none', 'ea', 'ra']
    labels = ['No alignment', 'EA', 'RA']
    series = [('off', GRAY, 'no TTA'),
              ('tent', ORANGE, 'Tent ($\\lambda{=}0$)'),
              ('im', BLUE, 'IM-TTA ($\\lambda{=}1$)')]
    x = np.arange(3)
    w = 0.24

    fig, ax = plt.subplots(figsize=(COL, 2.0))
    grid(ax)
    im_vals = None
    for i, (tta, color, name) in enumerate(series):
        m = np.array([seed_mean(d, f'v2_{a}_{tta}')[0] * 100 for a in aligns])
        e = np.array([seed_mean(d, f'v2_{a}_{tta}')[1] * 100 for a in aligns])
        ax.bar(x + (i - 1) * w, m, w, yerr=e, color=color, edgecolor='white',
               lw=0.5, capsize=1.5, error_kw=dict(elinewidth=0.7, capthick=0.7),
               zorder=3, label=name)
        if tta == 'im':
            im_vals = m
            im_err = e
    # selective labels: the series the story is about
    for xi, v, ev in zip(x, im_vals, im_err):
        ax.annotate(f'{v:.1f}', (xi, v + ev), xytext=(0, 2),
                    textcoords='offset points', ha='center', fontsize=6,
                    color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('IV-2a LOSO accuracy (%)')
    ax.set_ylim(55, 72)
    ax.set_yticks([55, 60, 65, 70])
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(-0.02, 1.0),
              ncol=3, columnspacing=0.9, handlelength=1.1,
              handletextpad=0.4, borderaxespad=0)
    fig.savefig(out)
    plt.close(fig)


def fig_persubject(results_dir, out):
    d = load_groups(os.path.join(results_dir, 'results_loso_iv2a_unified_v2_*.csv'))
    ra = np.mean([d['v2_ra_off'][s] for s in sorted(d['v2_ra_off'])], axis=0)
    raim = np.mean([d['v2_ra_im'][s] for s in sorted(d['v2_ra_im'])], axis=0)
    x = np.arange(1, 10)
    w = 0.38
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    grid(ax)
    ax.bar(x - w / 2, ra * 100, w, color=GRAY, edgecolor='white',
           lw=0.5, label='RA (no TTA)', zorder=3)
    ax.bar(x + w / 2, raim * 100, w, color=BLUE, edgecolor='white',
           lw=0.5, label='RA + IM-TTA', zorder=3)
    ax.axhline(25, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.text(9.45, 26.5, 'chance', fontsize=6, ha='right', color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f'S{i}' for i in x])
    ax.set_ylabel('LOSO accuracy (%)')
    ax.set_xlabel('Subject')
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(-0.02, 1.0),
              ncol=2, columnspacing=0.9, handlelength=1.1,
              handletextpad=0.4, borderaxespad=0)
    fig.savefig(out)
    plt.close(fig)


def fig_collapse(diag_dir, out, subjects=(2, 4)):
    """Predicted-class histogram over adaptation steps: Tent vs IM.

    2x2 grid: columns = subjects, rows = methods. 45 batch passes are
    downsampled to every third pass so bars stay resolvable at column width.
    """
    fig, axes = plt.subplots(2, 2, figsize=(COL, 2.35), sharex=True,
                             sharey=True)
    # Class palette deliberately avoids BLUE/ORANGE, which mean IM-TTA/Tent
    # in the other figures (validated order: aqua, violet, magenta, yellow)
    class_colors = [AQUA, VIOLET, MAGENTA, YELLOW]
    class_names = ['left hand', 'right hand', 'feet', 'tongue']
    methods = [('tent', 'Tent', ORANGE), ('im', 'IM-TTA', BLUE)]
    handles = None
    for r, (meth, mname, mcolor) in enumerate(methods):
        for c, subj in enumerate(subjects):
            path = os.path.join(diag_dir, f'diag_s{subj}_seed42.json')
            rec = json.load(open(path))
            hist = rec['histories'][meth]['history'][::3]
            ax = axes[r, c]
            shares = np.array([[h['pred_hist'][k] / sum(h['pred_hist'])
                                for h in hist] for k in range(4)])
            bottom = np.zeros(len(hist))
            patches = []
            for k in range(4):
                patches.append(ax.bar(range(len(hist)), shares[k], bottom=bottom,
                                      width=0.82, color=class_colors[k],
                                      edgecolor='white', lw=0.4, zorder=3)[0])
                bottom += shares[k]
            acc = rec['histories'][meth]['acc_after'] * 100
            ax.set_title(f'{acc:.1f}%', fontsize=6.5, pad=1.5,
                         color=mcolor)
            if handles is None:
                handles = patches
        axes[r, 0].set_ylabel(f'{mname}\npred. share', fontsize=6.5)
    for c, subj in enumerate(subjects):
        tag = 'hardest' if subj == 2 else 'mid'
        axes[1, c].set_xlabel(f'S{subj} ({tag})', fontsize=6.5)
    axes[0, 0].set_yticks([0, 0.5, 1.0])
    fig.legend(handles, class_names, loc='upper center', ncol=4,
               frameon=False, fontsize=6, handlelength=1.0,
               handletextpad=0.35, columnspacing=0.8,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def fig_sweep(sweep_dir, out):
    recs = [json.load(open(p)) for p in
            sorted(glob.glob(os.path.join(sweep_dir, 'sweep_s*_seed42.json')))]
    if not recs:
        return False
    steps_grid = [1, 3, 5, 10, 20]
    lam_grid = [0.0, 0.25, 0.5, 1.0, 2.0]
    no_tta = np.mean([r['no_tta_acc'] for r in recs]) * 100
    step_curves = np.array([[r['steps_sweep'][str(st)] if str(st) in r['steps_sweep']
                             else r['steps_sweep'][st] for st in steps_grid]
                            for r in recs]) * 100
    lam_curves = np.array([[r['lambda_sweep'][str(l)] if str(l) in r['lambda_sweep']
                            else r['lambda_sweep'][l] for l in lam_grid]
                           for r in recs]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.6))
    # Per-subject spread is wide (~12 points); a soft SEM band keeps the mean
    # trend legible while still showing the uncertainty.
    sem_steps = step_curves.std(0, ddof=1) / np.sqrt(len(recs))
    sem_lam = lam_curves.std(0, ddof=1) / np.sqrt(len(recs))

    panels = [
        (axes[0], steps_grid, step_curves.mean(0), sem_steps, '(a) adaptation steps',
         'adaptation steps', [str(s) for s in steps_grid], True, (0.9, 42)),
        (axes[1], lam_grid, lam_curves.mean(0), sem_lam, '(b) diversity weight $\\lambda$',
         'diversity weight $\\lambda$', ['0\n(Tent)', '0.25', '0.5', '1.0', '2.0'],
         False, (-0.12, 2.75)),
    ]
    for ax, xg, m, sem, title, xlabel, xlabels, xlog, xlim in panels:
        grid(ax)
        ax.axhline(no_tta, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=2)
        if xlog:
            ax.set_xscale('log')
        ax.set_xlim(*xlim)
        ax.fill_between(xg, m - sem, m + sem, color=BLUE, alpha=0.13,
                        lw=0, zorder=2)
        ax.plot(xg, m, '-o', ms=2.6, lw=1.2, color=BLUE,
                markerfacecolor=BLUE, markeredgecolor='white',
                markeredgewidth=0.5, zorder=3)
        ax.set_xticks(xg)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.set_ylim(58.0, 73.5)
        # direct labels inside the axes, right of the last point
        ax.annotate('IM-TTA', (xg[-1], m[-1]), xytext=(3, 3),
                    textcoords='offset points', fontsize=6, color=BLUE,
                    fontweight='bold')
        ax.annotate('no TTA', (xg[-1], no_tta), xytext=(3, -7),
                    textcoords='offset points', fontsize=6, color=MUTED)
    axes[0].set_ylabel('IV-2a LOSO accuracy (%)')
    axes[0].set_yticks([58, 62, 66, 70])
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='.')
    ap.add_argument('--diag-dir', default='collapse_diag')
    ap.add_argument('--sweep-dir', default='sweep')
    ap.add_argument('--figs-dir', default='figs')
    args = ap.parse_args()
    os.makedirs(args.figs_dir, exist_ok=True)

    fig_ablation(args.results_dir, os.path.join(args.figs_dir, 'fig_ablation.pdf'))
    print('fig_ablation.pdf done')
    fig_persubject(args.results_dir, os.path.join(args.figs_dir, 'fig_persubject.pdf'))
    print('fig_persubject.pdf done')
    if os.path.isdir(args.diag_dir):
        fig_collapse(args.diag_dir, os.path.join(args.figs_dir, 'fig_collapse.pdf'))
        print('fig_collapse.pdf done')
    if fig_sweep(args.sweep_dir, os.path.join(args.figs_dir, 'fig_sweep.pdf')):
        print('fig_sweep.pdf done')
    else:
        print('fig_sweep.pdf skipped (sweep not finished)')


if __name__ == '__main__':
    main()
