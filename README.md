# Aligned EEGNet + IM-TTA — Motor Imagery decoding (BCI IV-2a & IV-2b)

A compact pipeline for motor-imagery EEG: align each recording's covariance, run it through a
small EEGNet-style network, then adapt the model to the target subject at test time. It runs on
two BCI Competition IV datasets — IV-2a (4-class, 22 channels) and IV-2b (2-class, 3 channels),
9 subjects each — using the usual session-holdout and leave-one-subject-out (LOSO) protocols.

## Results

Seed-matched 3-seed means (seeds 42/1/2; ± is the sample std across seeds).
Every row below is a 3-seed mean, so gains are seed-matched. Source CSVs:
`results-marimo/results_{loso,within...}*.csv`; regenerate the table with
`python make_tables.py --results-dir results-marimo --out-dir tables`.

| Method | IV-2a within (transfer) | IV-2a LOSO | IV-2b within | IV-2b LOSO |
|---|---|---|---|---|
| baseline (no alignment) | 76.4 ± 0.8 | 60.3 ± 1.1 | 85.4 ± 0.6 | 77.2 ± 0.4 |
| + RA alignment | 80.1 ± 2.5 | 64.7 ± 0.7 | 85.4 ± 0.7 | 76.6 ± 0.2 |
| **+ RA + IM-TTA** | **83.5 ± 1.1** | **68.1 ± 0.3** | 85.5 ± 1.0 | **79.3 ± 0.3** |

Seed-matched gains of RA + IM-TTA over the no-alignment baseline: within-subject
+7.1 (76.4 → 83.5) and LOSO +7.8 (60.3 → 68.1) on IV-2a; LOSO +2.2 on IV-2b
(77.2 → 79.3). IM-TTA alone (over RA): +3.3 within, +3.4 LOSO on IV-2a.

Protocol notes (see [ARCHITECTURE.md](ARCHITECTURE.md) and the paper §III-E):
within-subject "transfer" (protocol B) pretrains on session 1 of all nine subjects,
then fine-tunes per subject — it is the stronger protocol, not like-for-like with
subject-dependent literature. The like-for-like subject-dependent number (protocol A,
`--protocol within_pure`, from scratch) is 76.9 for RA + IM-TTA. LOSO trains on both
sessions of eight subjects and tests on both sessions of the held-out ninth. A
validation split carved from the training data picks the checkpoint; the test set is
scored once at the end. Pretraining excludes each subject's fine-tuning validation
trials (see `within_val_global_mask`); LOSO validation is a random 10% of pooled
source trials unless `--loso_val_source_subject` holds out one source subject instead.

The TTA step is transductive and label-free: alignment reference, BN statistics and
adaptation all read the target session's unlabelled trials. Both test sets are
class-balanced by design, which flatters the diversity term (uniform-class prior).

Within-subject helps IV-2a and is neutral on IV-2b, where RA-alone (85.4) is best and
alignment slightly hurts LOSO (77.2 unaligned vs 76.6 aligned on 3 channels). For
context, recent within-subject IV-2a results: CTNet 82.5, MSCARNet 82.7,
EEGEncoder 86.5 — subject-dependent numbers, comparable to our protocol-A 76.9, not
to the transfer-assisted 83.5. IV-2b Tent (entropy-only, full 9-subject × 3-seed GPU grid):
77.9 ± 0.9 / 77.0 ± 0.4 / 77.2 ± 0.6 (none/EA/RA) — archived as
`results-marimo/results_loso_iv2b_*_tent_s{42,1,2}.csv` and wired into `make_tables.py`.
Full tables and ablations are in [RESULTS.md](RESULTS.md).

## How it works

1. **Alignment** — whiten each recording by its mean spatial covariance, either Euclidean (`ea`)
   or Riemannian/centroid (`ra`). It's computed from the signals alone, so it applies the same way
   to training and test data.
2. **Backbone** — `UnifiedEEGNet`, a small EEGNet-style CNN (~34k parameters).
3. **IM-TTA** — at inference, the model adapts to the target subject's unlabelled trials by
   information maximization: it sharpens each prediction while keeping the overall class mix
   balanced, which stops it from collapsing onto a single class. This is the main driver of the
   cross-subject improvement.

[ARCHITECTURE.md](ARCHITECTURE.md) walks through the whole pipeline in detail.

## Reproduce

```bash
uv sync
# both protocols at once, the RA + IM-TTA setup
python main.py --dataset iv2a --protocol both --align ra --tta_steps 5 --tta_div 1.0 --seed 42
python main.py --dataset iv2b --protocol both --align ra --tta_steps 5 --tta_div 1.0 --seed 42
```

Flags: `--dataset {iv2a,iv2b}` · `--protocol {within, within_pure, within_cv, loso, both}`
(`within` = transfer-assisted protocol B; `within_pure` = subject-dependent protocol A) ·
`--align {none,ea,ra,dual}` (dual needs `--model dualalign`) · `--tta_steps N`
(full passes over the target session) · `--tta_lr` · `--tta_div {1 = info-max, 0 = entropy-only}` ·
`--seed` · `--out_dir` · `--deterministic` · `--loso_val_source_subject` ·
`--subjects 2,5` (subset) · `--num_workers` (changing it changes the augmentation
RNG stream, so keep it fixed across seeds).

The headline numbers are 3-seed means — repeat with `--seed 1` and `--seed 2`
(or `SEEDS="42 1 2" bash run_e1.sh` / `bash run_e2e3.sh`, or everything at once
with `bash run_all.sh`). Single-seed runs land near, not on, the table means
(e.g. seed-42 IV-2a LOSO RA + IM-TTA is 68.2 vs the 68.1 table mean).

## Layout

- `model.py` — `UnifiedEEGNet` and the alignment-model variants
- `dataset.py` — MOABB loader, dataset registry (iv2a/iv2b), session-holdout splits, EA/RA alignment
- `train.py` — training loop, validation-based checkpointing, `tent_adapt` (the test-time adaptation)
- `main.py` — entry point: datasets, protocols, alignment, TTA, multi-seed runs
- `run_all.sh` (E1+E2+E3 + tables), `run_e1.sh`, `run_e2e3.sh` — full grids (`SEEDS=`, `OUT_DIR=` overridable)
- `make_tables.py` + `specs/v2.json` — paper tables generated from archived CSVs (never hand-typed)
- `tests/` — `pytest` suite: TTA budget, split disjointness, determinism
- `ARCHITECTURE.md` / `RESULTS.md` — method writeup and full results
- `results/` — per-run CSVs and training logs (see `results/README.md`)

## License

This project is licensed under the [Apache License 2.0](LICENSE).
