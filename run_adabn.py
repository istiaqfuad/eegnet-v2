"""AdaBN control arm: BN-statistics reset WITHOUT any gradient adaptation.

For each IV-2a LOSO subject (RA alignment), train the standard model, then
evaluate three arms on the target session:
  - no-TTA       : frozen model, source running statistics (standard eval)
  - BN-reset     : frozen model, BN switched to target-batch statistics,
                   ZERO gradient steps (the AdaBN-style null)
  - IM-TTA       : five gradient steps on BN affine (the full method)

Separates the effect of statistic re-estimation from the effect of the
information-maximization update. Usage: python run_adabn.py --out adabn
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_dataset, prepare_loso_data, BCIDataset
from model import UnifiedEEGNet
from train import _build_optim_sched, tent_adapt, evaluate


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


def bn_reset_eval(model, loader, device):
    """Evaluate with BN using target-batch statistics, no gradients, no
    parameter changes: the AdaBN-style null."""
    import copy
    m = copy.deepcopy(model)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.track_running_stats = False
            mod.running_mean = None
            mod.running_var = None
    m.eval()
    return evaluate(m, loader, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--align', default='ra')
    ap.add_argument('--out', default='adabn')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    X, y, meta, n_classes, n_channels = load_dataset('iv2a', fmin=0.5, fmax=100.0)
    subjects = ([int(s) for s in args.subjects.split(',') if s.strip()]
                if args.subjects else sorted(int(s) for s in np.unique(meta['subject'])))

    for subject in subjects:
        out_path = os.path.join(args.out, f'adabn_s{subject}_seed{args.seed}.json')
        if os.path.exists(out_path):
            print(f'[adabn] skip subject {subject} (exists)')
            continue
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_loso_data(
            X, y, meta, subject, val_frac=0.1, seed=args.seed, align=args.align)
        te_ld = DataLoader(BCIDataset(X_te, y_te, augment=False, use_sr=False),
                           batch_size=64, shuffle=False)

        print(f'\n[adabn] subject {subject}: training LOSO model...')
        model = train_loso_model(X_tr, y_tr, X_va, y_va, device, args.seed,
                                 n_classes, n_channels)
        no_tta = evaluate(model, te_ld, device)
        bn_reset = bn_reset_eval(model, te_ld, device)
        im = evaluate(tent_adapt(model, te_ld, device, steps=5, div_weight=1.0),
                      te_ld, device)

        rec = {'subject': subject, 'align': args.align, 'seed': args.seed,
               'no_tta': no_tta, 'bn_reset': bn_reset, 'im_tta': im}
        with open(out_path, 'w') as f:
            json.dump(rec, f, indent=1)
        print(f'[adabn] S{subject}: no-TTA {no_tta:.4f} | BN-reset {bn_reset:.4f} '
              f'| IM-TTA {im:.4f}')


if __name__ == '__main__':
    main()
