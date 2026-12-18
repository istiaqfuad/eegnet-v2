"""Classical Riemannian baseline: tangent-space features + logistic regression,
evaluated on the SAME leakage-verified LOSO splits as the deep pipeline.

Arms: none / EA / RA alignment x (logistic regression on tangent-space features).
No deep training; standardizes the comparison against the non-deep literature.
Usage: python run_classical.py --out classical
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load_dataset, prepare_loso_data


def tangent_features(X):
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    covs = Covariances("oas").fit_transform(X.astype(np.float64))
    return TangentSpace().fit_transform(covs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='iv2a')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='classical')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, y, meta, n_classes, n_channels = load_dataset(
        args.dataset, fmin=0.5, fmax=100.0)
    subjects = sorted(int(s) for s in np.unique(meta['subject']))

    out_path = os.path.join(args.out, f'classical_{args.dataset}_seed{args.seed}.json')
    results = {}
    if os.path.exists(out_path):
        results = json.load(open(out_path))

    for align in ['none', 'ea', 'ra']:
        if align in results:
            continue
        accs = {}
        for subject in subjects:
            X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_loso_data(
                X, y, meta, subject, val_frac=0.1, seed=args.seed, align=align)
            # train on train+val (no early stopping needed for LR)
            X_fit = np.concatenate([X_tr, X_va], axis=0)
            y_fit = np.concatenate([y_tr, y_va], axis=0)
            F_fit = tangent_features(X_fit)
            F_te = tangent_features(X_te)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(F_fit, y_fit)
            acc = float(clf.score(F_te, y_te))
            accs[str(subject)] = acc
            print(f'[classical] {args.dataset} {align} S{subject}: {acc:.4f}', flush=True)
        results[align] = accs
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=1)
    print('[classical] DONE', {a: float(np.mean(list(v.values()))) for a, v in results.items()})


if __name__ == '__main__':
    main()
