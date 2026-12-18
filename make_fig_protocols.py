"""Protocol-comparison figure for the thesis: within-subject accuracy under
Protocol A (subject-dependent, session 1 only) vs Protocol B (transfer-assisted,
cross-subject pretraining) on BCI IV-2a, arms {no-align, RA, RA + IM-TTA}.

Reads the same v2 result CSVs as make_figures.py and matches its style.
Usage: python make_fig_protocols.py [--results-dir results-marimo] [--out figs/fig_protocols.pdf]
"""
import argparse
import glob
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'figure.dpi': 150, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False,
})

C_NONE, C_RA, C_IM = '#9e9e9e', '#dd8452', '#55a868'


def load_groups(pattern):
    data = defaultdict(dict)
    for p in glob.glob(pattern):
        cfg, seed = os.path.basename(p)[:-4].rsplit('_s', 1)
        for prefix in ('results_within-pure_honest_iv2a_unified_',
                       'results_within_honest_iv2a_unified_'):
            cfg = cfg.replace(prefix, '')
        import csv as _csv
        rows = list(_csv.DictReader(open(p)))
        if len(rows) == 9:
            data[cfg][seed] = [float(r['test_acc']) for r in rows]
    return data


def seed_mean(data, cfg):
    seed_means = [np.mean(v) for v in data[cfg].values()]
    return np.mean(seed_means), (np.std(seed_means, ddof=1)
                                 if len(seed_means) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='results-marimo')
    ap.add_argument('--out', default='fig_protocols.pdf')
    args = ap.parse_args()

    pure = load_groups(os.path.join(
        args.results_dir, 'results_within-pure_honest_iv2a_unified_v2pure_*.csv'))
    trans = load_groups(os.path.join(
        args.results_dir, 'results_within_honest_iv2a_unified_v2trans_*.csv'))

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    groups = [
        ('v2pure_none_off', pure, C_NONE, 'no align'),
        ('v2pure_ra_off', pure, C_RA, 'RA'),
        ('v2pure_ra_im', pure, C_IM, 'RA + IM-TTA'),
        ('v2trans_none_off', trans, C_NONE, ''),
        ('v2trans_ra_off', trans, C_RA, ''),
        ('v2trans_ra_im', trans, C_IM, ''),
    ]
    x = np.arange(3)
    w = 0.32
    for i, (cfg, data, color, label) in enumerate(groups[:3]):
        m, s = seed_mean(data, cfg)
        ax.bar(x[i] - w/2 - 0.01, m * 100, w, yerr=s * 100, capsize=2,
               color=color, label=label, error_kw=dict(lw=0.8))
    for i, (cfg, data, color, label) in enumerate(groups[3:]):
        m, s = seed_mean(data, cfg)
        ax.bar(x[i] + w/2 + 0.01, m * 100, w, yerr=s * 100, capsize=2,
               color=color, error_kw=dict(lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(['No alignment', 'RA alignment', 'RA + IM-TTA'])
    ax.set_ylabel('IV-2a within-subject accuracy (%)')
    ax.set_title('Within-subject protocols: subject-dependent (left bars)\n'
                 'vs. transfer-assisted (right bars), 3 seeds')
    ax.set_ylim(60, 90)
    ax.legend(frameon=False, loc='upper left')
    fig.savefig(args.out)
    plt.close(fig)
    print(f'{args.out} done')


if __name__ == '__main__':
    main()
