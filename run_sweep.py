"""E4 — TTA hyperparameter sweeps on reused LOSO models.

Trains one RA-aligned LOSO model per subject (official protocol), then sweeps:
  - adaptation steps in {1, 3, 5, 10, 20} at div=1
  - diversity weight (lambda) in {0, 0.25, 0.5, 1, 2} at steps=5
Each setting adapts the SAME trained model (tent_adapt deep-copies), so the
sweep isolates the adaptation hyperparameters from training variance.

Usage: python run_sweep.py --out sweep
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import load_dataset, prepare_loso_data, BCIDataset
from model import UnifiedEEGNet
from train import _build_optim_sched, tent_adapt, evaluate
import torch.nn as nn


def train_loso_model(X_tr, y_tr, X_va, y_va, device, seed, n_classes, n_channels,
                     epochs=500, patience=150):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = UnifiedEEGNet(n_classes=n_classes, n_channels=n_channels).to(device)
    tr_ld = DataLoader(BCIDataset(X_tr, y_tr, augment=True, use_sr=True),
                       batch_size=64, shuffle=True)
    va_ld = DataLoader(BCIDataset(X_va, y_va, augment=False, use_sr=False),
                       batch_size=64, shuffle=False)
    opt, sched = _build_optim_sched(model, 0.001, 0.02, 0.005, epochs, len(tr_ld))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc, best_state, no_imp = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        va_acc = evaluate(model, va_ld, device)
        if va_acc > best_acc:
            best_acc, best_state, no_imp = va_acc, \
                {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--align', default='ra')
    ap.add_argument('--out', default='sweep')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    X, y, meta, n_classes, n_channels = load_dataset('iv2a', fmin=0.5, fmax=100.0)
    subjects = sorted(int(s) for s in np.unique(meta['subject']))

    steps_grid = [1, 3, 5, 10, 20]
    lam_grid = [0.0, 0.25, 0.5, 1.0, 2.0]

    for subject in subjects:
        out_path = os.path.join(args.out, f'sweep_s{subject}_seed{args.seed}.json')
        if os.path.exists(out_path):
            print(f'[sweep] skip subject {subject} (exists)')
            continue
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_loso_data(
            X, y, meta, subject, val_frac=0.1, seed=args.seed, align=args.align)
        te_ld = DataLoader(BCIDataset(X_te, y_te, augment=False, use_sr=False),
                           batch_size=64, shuffle=False)

        print(f'\n[sweep] subject {subject}: training LOSO model...')
        model = train_loso_model(X_tr, y_tr, X_va, y_va, device, args.seed,
                                 n_classes, n_channels)
        no_tta = evaluate(model, te_ld, device)

        rec = {'subject': subject, 'align': args.align, 'seed': args.seed,
               'no_tta_acc': no_tta, 'steps_sweep': {}, 'lambda_sweep': {}}
        for st in steps_grid:
            acc = evaluate(tent_adapt(model, te_ld, device, steps=st, div_weight=1.0),
                           te_ld, device)
            rec['steps_sweep'][st] = acc
        for lam in lam_grid:
            acc = evaluate(tent_adapt(model, te_ld, device, steps=5, div_weight=lam),
                           te_ld, device)
            rec['lambda_sweep'][lam] = acc
        with open(out_path, 'w') as f:
            json.dump(rec, f, indent=1)
        print(f'[sweep] subject {subject}: no-TTA {no_tta:.4f} | '
              f"steps {rec['steps_sweep']} | lambda {rec['lambda_sweep']}")


if __name__ == '__main__':
    main()
