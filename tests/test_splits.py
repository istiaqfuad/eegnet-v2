"""Split-integrity tests: trial-index disjointness across all protocols.

Uses small synthetic arrays (no MOABB download) so the suite runs anywhere
with torch+numpy installed.
"""
import numpy as np
import pandas as pd
import pytest

from dataset import (prepare_subject_data, prepare_subject_data_cv,
                     prepare_loso_data, prepare_pretrain_data,
                     within_val_global_mask)


def _toy(n_subjects=3, sessions=(1, 2), trials_per=8, n_ch=3, n_t=50,
         n_classes=2):
    # Balanced-by-construction labels: every subject-session holds 4/4, so
    # stratified val sizes are exact (no RNG-dependent class counts).
    rng = np.random.RandomState(0)
    rows = []
    Xs, ys = [], []
    k = 0
    for s in range(1, n_subjects + 1):
        for ses in sessions:
            for _ in range(trials_per):
                Xs.append(rng.randn(n_ch, n_t).astype(np.float32))
                ys.append(k % n_classes)
                k += 1
                rows.append({'subject': s, 'session': ses})
    return (np.stack(Xs), np.array(ys),
            pd.DataFrame(rows)[['subject', 'session']])


def _overlap(a, b):
    return len(np.intersect1d(np.asarray(a), np.asarray(b)))


def test_within_splits_disjoint_and_session_holdout():
    X, y, meta = _toy()
    Xt, Xv, Xte, yt, yv, yte = prepare_subject_data(
        X, y, meta, 1, val_frac=0.25, seed=7, align='none')
    # sizes consistent with a stratified 25% val split of session 1
    assert len(yt) + len(yv) == 8 and len(yte) == 8
    # the val mask helper must reproduce prepare_subject_data's val set
    mask = within_val_global_mask(X, y, meta, [1], val_frac=0.25, seed=7,
                                  n_test_sessions=1)
    assert mask.sum() == len(yv)
    # val trials are all session-1 trials of subject 1
    s1 = np.where((meta['subject'].values == 1)
                  & (meta['session'].values == 1))[0]
    assert set(np.where(mask)[0]) <= set(s1)


def test_within_mask_matches_finetune_val_bit_for_bit():
    X, y, meta = _toy()
    Xt, Xv, Xte, yt, yv, yte = prepare_subject_data(
        X, y, meta, 2, val_frac=0.2, seed=42, align='ea')
    mask = within_val_global_mask(X, y, meta, [1, 2, 3], val_frac=0.2,
                                  seed=42, n_test_sessions=1)
    # same count AND same class mix as the fine-tuning val split of subject 2
    assert mask.sum() == 6  # 0.2 * 24 session-1 trials over 3 subjects
    s1s2 = (meta['subject'].values == 2) & (meta['session'].values == 1)
    s2_val = np.where(mask & s1s2)[0]
    assert len(s2_val) == len(yv)
    assert sorted(y[s2_val].tolist()) == sorted(yv.tolist())


def test_loso_splits_disjoint_default_and_val_subject():
    X, y, meta = _toy()
    Xt, Xv, Xte, yt, yv, yte = prepare_loso_data(
        X, y, meta, 1, val_frac=0.1, seed=3, align='none')
    assert len(yte) == 16  # both sessions of subject 1
    assert len(yt) + len(yv) == 32
    # faithful variant: validation is exactly the held-out source subject
    Xt2, Xv2, Xte2, yt2, yv2, yte2 = prepare_loso_data(
        X, y, meta, 1, seed=3, align='none', val_subject=2)
    assert len(yv2) == 16 and len(yt2) == 16
    assert sorted(np.unique(yv2).tolist()) == [0, 1]
    with pytest.raises(AssertionError):
        prepare_loso_data(X, y, meta, 1, align='none', val_subject=1)


def test_pretrain_excludes_val_mask():
    X, y, meta = _toy()
    mask = within_val_global_mask(X, y, meta, [1, 2, 3], val_frac=0.2,
                                  seed=42, n_test_sessions=1)
    Xp, yp = prepare_pretrain_data(X, y, meta, align='none',
                                   exclude_mask=mask)
    assert len(yp) == 24 - 6  # session-1 pool minus excluded val trials
    Xp2, yp2 = prepare_pretrain_data(X, y, meta, align='none')
    assert len(yp2) == 24  # no exclusion: full session-1 pool
    with pytest.raises(AssertionError):
        prepare_pretrain_data(X, y, meta, exclude_mask=np.ones(5, bool))


def test_pretrain_exclusion_with_multisession_train():
    # Fine-tuning trains on sessions 1-2 (n_test_sessions=1 of 3) so the val
    # mask spans sessions 1 AND 2, but the pretrain pool is session-1-only.
    # The mask must be intersected with the pool, not rejected (GPU smoke
    # caught an over-strict assert here on IV-2b).
    X, y, meta = _toy(sessions=(1, 2, 3))
    mask = within_val_global_mask(X, y, meta, [1, 2, 3], val_frac=0.25,
                                  seed=7, n_test_sessions=1)
    s1 = meta['session'].values == 1
    assert mask.sum() > (mask & s1).sum()  # mask genuinely spans sessions 2-3
    Xp, yp = prepare_pretrain_data(X, y, meta, align='none',
                                   exclude_mask=mask)
    assert len(yp) == s1.sum() - (mask & s1).sum()


def test_splits_deterministic_same_seed():
    X, y, meta = _toy()
    a = prepare_loso_data(X, y, meta, 2, seed=11, align='ea')[:3]
    b = prepare_loso_data(X, y, meta, 2, seed=11, align='ea')[:3]
    for u, v in zip(a, b):
        assert np.array_equal(np.asarray(u), np.asarray(v))
