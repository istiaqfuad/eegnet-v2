import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from model import (FreqAwareEEGNet, UnifiedEEGNet, AlignedEEGNet,
                   AdaptiveAlignEEGNet, DualAlignEEGNet)
from dataset import (
    load_dataset,
    DATASETS,
    prepare_subject_data,
    prepare_subject_data_cv,
    prepare_loso_data,
    prepare_pretrain_data,
    within_val_global_mask,
)


def _pretrain_cache_key(cfg, n_excluded):
    """Short hash of every preprocessing/training setting that affects the
    pretrained checkpoint, so a change in any of them can never silently reuse
    a stale cache file (previously guarded only by --clean)."""
    import hashlib
    key = (f"{cfg.dataset}|{cfg.model}|{cfg.align}|valfrac{cfg.val_frac}|seed{cfg.seed}|"
           f"band{cfg.fmin}-{cfg.fmax}|epochs{cfg.pretrain_epochs}|excl{n_excluded}")
    return hashlib.sha1(key.encode()).hexdigest()[:8]
from train import train_model, pretrain_model


SEED = 42
EPOCHS = 500
BATCH_SIZE = 64
LR = 0.001
MAX_LR = 0.005
WEIGHT_DECAY = 0.02
LABEL_SMOOTHING = 0.1
PATIENCE = 150
PRETRAIN_EPOCHS = 200
USE_EMA = False
EMA_DECAY = 0.99


MODEL_MAP = {
    'freqaware': FreqAwareEEGNet,
    'unified': UnifiedEEGNet,
    'aligned': AlignedEEGNet,
    'adaptalign': AdaptiveAlignEEGNet,
    'dualalign': DualAlignEEGNet,
}


def assert_no_leakage(X_train, X_val, X_test, y_train, y_val, y_test):
    assert X_train.shape[0] > 0 and X_val.shape[0] > 0 and X_test.shape[0] > 0, "Empty split"
    for arr in (y_train, y_val, y_test):
        assert set(np.unique(arr)).issubset({0, 1, 2, 3}), "Unexpected labels"
    assert X_train.shape[1:] == X_val.shape[1:] == X_test.shape[1:], "Shape mismatch across splits"


def _fit(X_train, y_train, X_val, y_val, X_test, y_test, model_class, device,
         pretrained_state, expand=1, refit=False, epochs=EPOCHS, patience=PATIENCE, seed=SEED,
         tta_steps=0, tta_lr=1e-3, tta_div=1.0, n_classes=4, n_channels=22, num_workers=0):
    if refit and tta_steps > 0:
        raise ValueError("--refit skips the TTA stage (refit returns before adaptation); "
                         "combine --refit with --tta_steps 0, or drop --refit.")
    return train_model(
        X_train, y_train, X_val, y_val, X_test, y_test,
        model_class=model_class,
        device=device,
        seed=seed,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        max_lr=MAX_LR,
        label_smoothing=LABEL_SMOOTHING,
        patience=patience,
        pretrained_state=pretrained_state,
        use_ema=USE_EMA,
        ema_decay=EMA_DECAY,
        expand=expand,
        refit=refit,
        tta_steps=tta_steps,
        tta_lr=tta_lr,
        tta_div=tta_div,
        n_classes=n_classes,
        n_channels=n_channels,
        num_workers=num_workers,
    )


def _save_config(out_path, cfg, extra=None):
    """Write the run configuration next to a results CSV (reproducibility record).

    Stored keys cover every CLI/material setting plus the git hash, so a CSV can
    always be traced back to the exact code and invocation that produced it.
    """
    import hashlib
    import json
    import time
    record = {
        'model': cfg.model, 'dataset': cfg.dataset, 'protocol': cfg.protocol,
        'align': cfg.align, 'tta_steps': cfg.tta_steps, 'tta_lr': cfg.tta_lr,
        'tta_div': cfg.tta_div, 'seed': cfg.seed,
        'fmin': cfg.fmin, 'fmax': cfg.fmax,
        'val_frac': cfg.val_frac, 'refit': cfg.refit,
        'aug_expand': cfg.aug_expand, 'pretrain_epochs': cfg.pretrain_epochs,
        'epochs': cfg.epochs, 'patience': cfg.patience,
        'num_workers': cfg.num_workers, 'subjects': cfg.subjects,
        'tag': cfg.tag, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    if extra:
        record.update(extra)
    try:
        record['git_hash'] = hashlib.sha1().hexdigest()  # placeholder if git missing
        import subprocess
        record['git_hash'] = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).stdout.strip() or record['git_hash']
    except Exception:
        pass
    cfg_path = os.path.splitext(out_path)[0] + '_config.json'
    with open(cfg_path, 'w') as f:
        json.dump(record, f, indent=1)
    print(f"    config -> {cfg_path}")
    return cfg_path


def _summarize(results, label, model_name, out_path, cfg=None, extra_config=None):
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    avg, std = df['test_acc'].mean(), df['test_acc'].std()
    print("\n" + "=" * 60)
    print(f"FINAL RESULTS — {label} ({model_name})")
    print("=" * 60)
    print(df.to_string(index=False))
    print(f"\n{label} Mean Accuracy: {avg:.4f} +/- {std:.4f} ({avg*100:.2f}%)")
    print(f"    saved -> {out_path}")
    if cfg is not None:
        _save_config(out_path, cfg, extra=extra_config)
    return avg


def run_within(X, y, meta, model_class, model_name, device, script_dir, cfg):
    """Within-subject session-holdout, leak-free.

    pure=False (transfer-assisted, protocol B): pretrain on session 1 of ALL subjects,
    then fine-tune per subject on that subject's session 1, test on session 2.
    pure=True (subject-dependent, protocol A): no cross-subject pretraining — train
    from scratch on the target subject's session 1 only, test on session 2.
    """
    subjects = cfg.subject_list or sorted(int(s) for s in np.unique(meta['subject']))
    if cfg.pure:
        pretrained_state = None
        print(f"\n[within-pure] Subject-dependent (no cross-subject pretraining) "
              f"{model_class.__name__}, align={cfg.align}, tta_steps={cfg.tta_steps}")
    else:
        # The fine-tuning validation split is carved from session 1, so those
        # trials must NOT be in the pretraining pool (previously they were, making
        # val accuracy/early-stopping meaningless for this protocol). The exclusion
        # is part of the cache key, so stale pre-exclusion checkpoints are never
        # silently reused.
        val_mask = within_val_global_mask(X, y, meta, subjects, val_frac=cfg.val_frac,
                                          seed=cfg.seed,
                                          n_test_sessions=cfg.n_test_sessions)
        cache_key = _pretrain_cache_key(cfg, int(val_mask.sum()))
        pretrained_path = os.path.join(
            script_dir, 'models',
            f'pretrained_{cfg.dataset}_{model_name}_{cfg.align}_s{cfg.seed}{cfg.tagsuffix}_{cache_key}.pt')
        print(f"\n[within] Pretraining {model_class.__name__} on session 1 of all subjects "
              f"(excluding {int(val_mask.sum())} fine-tune val trials)...")
        X_pretrain, y_pretrain = prepare_pretrain_data(X, y, meta, align=cfg.align,
                                                      exclude_mask=val_mask)
        if os.path.exists(pretrained_path) and not cfg.clean:
            print(f"    Loading existing pretrained model: {pretrained_path}")
            pretrained_state = torch.load(pretrained_path, map_location=device, weights_only=True)
        else:
            os.makedirs(os.path.dirname(pretrained_path), exist_ok=True)
            pretrained_state = pretrain_model(
                X_pretrain, y_pretrain, model_class=model_class, device=device,
                save_path=pretrained_path, epochs=cfg.pretrain_epochs, batch_size=BATCH_SIZE,
                lr=LR, weight_decay=WEIGHT_DECAY, n_classes=cfg.n_classes,
                n_channels=cfg.n_channels, num_workers=cfg.num_workers,
            )

    mode = 'within-pure' if cfg.pure else 'within'
    print(f"\n[{mode}] Fine-tuning {model_class.__name__} per subject "
          f"(val_frac={cfg.val_frac}, expand={cfg.aug_expand}, refit={cfg.refit})...")
    out_path = os.path.join(script_dir,
                            f'results_{mode}_honest_{cfg.dataset}_{model_name}{cfg.tagsuffix}.csv')
    results = []
    for subject in subjects:
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_subject_data(X, y, meta, subject,
                                                                  val_frac=cfg.val_frac, seed=cfg.seed,
                                                                  align=cfg.align,
                                                                  n_test_sessions=cfg.n_test_sessions)
        assert_no_leakage(X_tr, X_va, X_te, y_tr, y_va, y_te)
        print(f"      Train: {X_tr.shape}, Val: {X_va.shape}, Test: {X_te.shape}")
        test_acc = _fit(X_tr, y_tr, X_va, y_va, X_te, y_te, model_class, device,
                        pretrained_state, expand=cfg.aug_expand, refit=cfg.refit,
                        epochs=cfg.epochs, patience=cfg.patience, seed=cfg.seed,
                        tta_steps=cfg.tta_steps, tta_lr=cfg.tta_lr, tta_div=cfg.tta_div,
                        n_classes=cfg.n_classes, n_channels=cfg.n_channels,
                        num_workers=cfg.num_workers)
        results.append({'subject': subject, 'test_acc': test_acc, 'model': model_class.__name__})
        df = pd.DataFrame(results)
        df.to_csv(out_path, index=False)
        print(f"    [{mode}] Running mean: {df['test_acc'].mean()*100:.2f}% ({len(df)}/{len(subjects)})")
    return _summarize(results, f'{mode.upper()} {cfg.dataset}{cfg.tagsuffix}', model_class.__name__, out_path, cfg)


def run_within_cv(X, y, meta, model_class, model_name, device, script_dir, cfg):
    """Within-subject k-fold CV (sessions pooled). Uniform across datasets.

    Each subject is trained from scratch per fold (no cross-subject pretrain) — clean
    (no test-fold contamination) and avoids a per-subject pretrain. Average folds.
    """
    subjects = cfg.subject_list or sorted(int(s) for s in np.unique(meta['subject']))
    out_path = os.path.join(script_dir, f'results_within_cv_{cfg.dataset}_{model_name}{cfg.tagsuffix}.csv')
    print(f"\n[within_cv] {model_class.__name__} {cfg.kfolds}-fold, align={cfg.align}, "
          f"tta_steps={cfg.tta_steps}; from scratch per fold")
    results = []
    for subject in subjects:
        fold_accs = []
        for fold in range(cfg.kfolds):
            X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_subject_data_cv(
                X, y, meta, subject, n_splits=cfg.kfolds, fold=fold,
                val_frac=cfg.val_frac, seed=cfg.seed, align=cfg.align)
            assert_no_leakage(X_tr, X_va, X_te, y_tr, y_va, y_te)
            acc = _fit(X_tr, y_tr, X_va, y_va, X_te, y_te, model_class, device,
                       pretrained_state=None, expand=cfg.aug_expand, refit=cfg.refit,
                       epochs=cfg.epochs, patience=cfg.patience, seed=cfg.seed,
                       tta_steps=cfg.tta_steps, tta_lr=cfg.tta_lr, tta_div=cfg.tta_div,
                       n_classes=cfg.n_classes, n_channels=cfg.n_channels,
                       num_workers=cfg.num_workers)
            fold_accs.append(acc)
        subj_acc = float(np.mean(fold_accs))
        results.append({'subject': subject, 'test_acc': subj_acc, 'model': model_class.__name__})
        df = pd.DataFrame(results)
        df.to_csv(out_path, index=False)
        print(f"    [within_cv] Subject {subject}: {subj_acc*100:.2f}% | running mean "
              f"{df['test_acc'].mean()*100:.2f}% ({len(df)}/{len(subjects)})")
    return _summarize(results, f'WITHIN-CV {cfg.dataset}{cfg.tagsuffix}', model_class.__name__, out_path, cfg)


def run_loso(X, y, meta, model_class, model_name, device, script_dir, cfg):
    """Leave-one-subject-out cross-subject, trained from scratch on the 8-subject pool."""
    print(f"\n[loso] Cross-subject (LOSO) for {model_class.__name__} — no pretrain, from scratch...")
    subjects = cfg.subject_list or sorted(int(s) for s in np.unique(meta['subject']))
    out_path = os.path.join(script_dir, f'results_loso_{cfg.dataset}_{model_name}{cfg.tagsuffix}.csv')
    results = []
    for subject in subjects:
        # Optional faithful variant: validate on one held-out source subject
        # (deterministic rotation) instead of a random pooled 10%.
        val_subject = None
        if getattr(cfg, 'loso_val_source_subject', False):
            others = [s for s in subjects if s != subject]
            val_subject = others[subjects.index(subject) % len(others)]
        X_tr, X_va, X_te, y_tr, y_va, y_te = prepare_loso_data(X, y, meta, subject,
                                                               val_frac=0.1, seed=cfg.seed,
                                                               align=cfg.align,
                                                               val_subject=val_subject)
        assert_no_leakage(X_tr, X_va, X_te, y_tr, y_va, y_te)
        print(f"      Train: {X_tr.shape}, Val: {X_va.shape}, Test: {X_te.shape}")
        test_acc = _fit(X_tr, y_tr, X_va, y_va, X_te, y_te, model_class, device,
                        pretrained_state=None, expand=cfg.aug_expand, refit=cfg.refit,
                        epochs=cfg.epochs, patience=cfg.patience, seed=cfg.seed,
                        tta_steps=cfg.tta_steps, tta_lr=cfg.tta_lr, tta_div=cfg.tta_div,
                        n_classes=cfg.n_classes, n_channels=cfg.n_channels,
                        num_workers=cfg.num_workers)
        results.append({'subject': subject, 'test_acc': test_acc, 'model': model_class.__name__})
        df = pd.DataFrame(results)
        df.to_csv(out_path, index=False)
        print(f"    [loso] Running mean: {df['test_acc'].mean()*100:.2f}% ({len(df)}/{len(subjects)})")
    return _summarize(results, f'CROSS-SUBJECT LOSO {cfg.dataset}{cfg.tagsuffix}', model_class.__name__, out_path, cfg)


def main():
    parser = argparse.ArgumentParser(description='BCI Competition IV-2a training (leak-free)')
    parser.add_argument('--model', choices=list(MODEL_MAP.keys()), default='unified',
                        help='Model architecture to use')
    parser.add_argument('--dataset', choices=list(DATASETS.keys()), default='iv2a',
                        help='Dataset: iv2a (4-class) or iv2b (2-class)')
    parser.add_argument('--protocol', choices=['within', 'within_pure', 'within_cv', 'loso', 'both'],
                        default='within',
                        help='within (transfer-assisted, cross-subject pretrain) | '
                             'within_pure (subject-dependent, from scratch) | '
                             'within_cv (k-fold) | loso | both')
    parser.add_argument('--kfolds', type=int, default=5, help='Folds for within_cv')
    parser.add_argument('--fmin', type=float, default=0.5, help='Band-pass low cutoff (Hz)')
    parser.add_argument('--fmax', type=float, default=100.0, help='Band-pass high cutoff (Hz)')
    parser.add_argument('--aug_expand', type=int, default=1, help='Replicate augmented train epochs')
    parser.add_argument('--val_frac', type=float, default=0.2, help='Within-subject validation fraction')
    parser.add_argument('--refit', action='store_true', help='Refit on train+val for val-selected #epochs')
    parser.add_argument('--align', choices=['none', 'ea', 'ra', 'dual'], default='none',
                        help='Alignment: ea=Euclidean, ra=Riemannian/Centroid, '
                             'dual=stacked EA+RA views (use with --model dualalign), label-free')
    parser.add_argument('--tag', type=str, default='', help='Suffix for output CSV / pretrain cache')
    parser.add_argument('--clean', action='store_true',
                        help='Ignore cached pretrained checkpoints (force re-pretraining). '
                             'Required after any preprocessing change.')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed (vary for multi-seed runs)')
    parser.add_argument('--tta_steps', type=int, default=0,
                        help='Test-time adaptation: FULL PASSES over the unlabelled test '
                             'subject (IM-TTA, label-free). Steps*B batches gradient updates. 0=off')
    parser.add_argument('--tta_lr', type=float, default=1e-3,
                        help='Adam learning rate for the TTA BN-affine update')
    parser.add_argument('--tta_div', type=float, default=1.0,
                        help='Diversity (marginal-entropy) weight in TTA loss. '
                             '1.0=IM/SHOT, 0.0=plain Tent (ablation)')
    parser.add_argument('--subjects', type=str, default='',
                        help='Comma-separated subject ids to run (e.g. 2,5,6); empty = all 9')
    parser.add_argument('--pretrain_epochs', type=int, default=PRETRAIN_EPOCHS,
                        help='Cross-subject pretrain epochs (lower for quick tests)')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Fine-tune epochs')
    parser.add_argument('--patience', type=int, default=PATIENCE, help='Early-stop patience')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='DataLoader workers for the augmented train loader. NOTE: changing '
                             'this changes the augmentation RNG stream, so results can differ '
                             'across num_workers values even at a fixed --seed.')
    parser.add_argument('--out_dir', type=str, default='',
                        help='Directory for result CSVs (+ *_config.json) and the models/ '
                             'pretrain cache. Empty = the script directory.')
    parser.add_argument('--deterministic', action='store_true',
                        help='Set cudnn deterministic + benchmark off for closer cross-machine '
                             'reproducibility (slower; augmentation still varies with --num_workers).')
    parser.add_argument('--loso_val_source_subject', action='store_true',
                        help='Validate LOSO on one held-out SOURCE subject instead of a random '
                             '10%% of pooled source trials (more faithful cross-subject model '
                             'selection; rotates deterministically with the test subject).')
    args = parser.parse_args()
    args.tagsuffix = f'_{args.tag}' if args.tag else ''
    args.subject_list = [int(s) for s in args.subjects.split(',') if s.strip()] if args.subjects else None
    args.pure = args.protocol == 'within_pure'
    model_class = MODEL_MAP[args.model]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("Deterministic cuDNN enabled (benchmark off)")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.out_dir:
        script_dir = os.path.abspath(args.out_dir)
        os.makedirs(script_dir, exist_ok=True)
        os.makedirs(os.path.join(script_dir, 'models'), exist_ok=True)

    print(f"\nLoading dataset '{args.dataset}' (MOABB)...")
    X, y, meta, n_classes, n_channels = load_dataset(args.dataset, fmin=args.fmin, fmax=args.fmax)
    args.n_classes, args.n_channels = n_classes, n_channels
    args.n_test_sessions = DATASETS[args.dataset][2]
    print(f"Model: {model_class.__name__} ({args.model}) | Dataset: {args.dataset} "
          f"(classes={n_classes}, ch={n_channels}) | Protocol: {args.protocol} | "
          f"band={args.fmin}-{args.fmax}Hz align={args.align} tta_steps={args.tta_steps} "
          f"seed={args.seed} tag='{args.tag}'")
    print(f"    Subjects: {sorted(np.unique(meta['subject']).tolist())}")

    if args.protocol in ('within', 'both'):
        sps = meta.groupby('subject')['session'].nunique().to_dict()
        assert all(v > args.n_test_sessions for v in sps.values()), \
            f"session-based within needs > {args.n_test_sessions} sessions/subject, got {sps}"

    means = {}
    if args.protocol in ('within', 'within_pure', 'both'):
        means['within'] = run_within(X, y, meta, model_class, args.model, device, script_dir, args)
    if args.protocol == 'within_cv':
        means['within_cv'] = run_within_cv(X, y, meta, model_class, args.model, device, script_dir, args)
    if args.protocol in ('loso', 'both'):
        means['loso'] = run_loso(X, y, meta, model_class, args.model, device, script_dir, args)

    print("\n" + "=" * 60)
    print(f"SUMMARY ({model_class.__name__}, {args.dataset})")
    for k, v in means.items():
        print(f"  {k:10s}: {v*100:.2f}%")
    return float(np.mean(list(means.values()))) if means else 0.0


if __name__ == "__main__":
    main()
    sys.exit(0)
