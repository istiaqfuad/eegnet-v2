# Results — BCI Competition IV-2a (4-class Motor Imagery)

All numbers are test accuracies, 3-seed means (seeds 42/1/2) unless noted. "±" is the
sample std across seeds (ddof=1) — not across subjects and not the population std.
Model selection and early stopping use a held-out validation split carved from the
training data; the test set is scored once, at the end, on the
validation-selected checkpoint (`train.py::train_model`). Every table below is
regenerable from its source CSVs via `make_tables.py --results-dir results-marimo`
(spec `specs/v2.json`); the CSV is the source of truth, not this file.

Backbone: `UnifiedEEGNet` (EEGNet-style, 34,132 params). Dataset: BNCI2014-001, 9 subjects,
22 channels, 1000 samples @ 250 Hz, broadband 0.5–100 Hz (MOABB `MotorImagery`).

---

## 1. Headline — one unified method (RA + EEGNet + IM-TTA)

| Setting | Protocol | Accuracy |
|---|---|---|
| **Within-subject (transfer, protocol B)** | session 1 → train/val, session 2 → test | **83.46% ± 1.08** (RA + IM-TTA, 3 seeds) |
| **Cross-subject** | leave-one-subject-out (LOSO) | **68.11% ± 0.32** (RA + IM-TTA, 3 seeds) |

A single pipeline — Riemannian/Centroid alignment + UnifiedEEGNet + **source-free
Information-Maximization Test-Time Adaptation (IM-TTA)**. Seed-matched gains over the
no-alignment baseline: within-subject +7.1 (76.4→83.5), cross-subject +7.8 (60.3→68.1).
IM-TTA over RA alone: +3.3 within (80.1→83.5), +3.4 cross-subject (64.7→68.1).
EA-vs-RA alignment is reported as an ablation (§2, §3).
The transfer-assisted 83.5 is NOT like-for-like with subject-dependent literature
(CTNet 82.5 / MSCARNet 82.7 / EEGEncoder 86.5); the like-for-like protocol-A number is
76.9 (see §2).

---

## 1b. Multi-dataset benchmark (literature protocols)

Same method (RA + UnifiedEEGNet + IM-TTA) on two datasets, each with its **standard
session-holdout** protocol (no session pooling): IV-2a = train session 1 / test session 2;
IV-2b = train sessions 1–3 / test sessions 4–5. LOSO = leave-one-subject-out.

| Method | IV-2a within (transfer) | IV-2a LOSO | IV-2b within | IV-2b LOSO |
|---|---|---|---|---|
| baseline (no align) | 76.4 ± 0.8 | 60.3 ± 1.1 | 85.4 ± 0.6 | 77.2 ± 0.4 |
| + RA alignment | 80.1 ± 2.5 | 64.7 ± 0.7 | 85.4 ± 0.7 | 76.6 ± 0.2 |
| **+ RA + IM-TTA** | **83.5 ± 1.1** | **68.1 ± 0.3** | 85.5 ± 1.0 | **79.3 ± 0.3** |

(All 3-seed means, v2 archive `results-marimo/`.) **IM-TTA's gain is consistent cross-subject**
(LOSO: IV-2a +3.4, IV-2b +2.2 over RA) and dataset-dependent within-subject (helps IV-2a +3.3,
neutral on IV-2b 2-class where RA-alone 85.4 ties). Alignment helps IV-2a everywhere but
slightly hurts IV-2b LOSO (77.2 unaligned vs 76.6 aligned). IV-2b Tent (entropy-only, full
9-subject × 3-seed GPU grid): 77.9 ± 0.9 / 77.0 ± 0.4 / 77.2 ± 0.6 (none/EA/RA) —
helps +0.6–0.8 over no-TTA without collapsing, with IM-TTA adding a further +1.5–2.1 beyond it.
IV-2b is 2-class/3-ch (chance 50%); IV-2a is 4-class/22-ch (chance 25%).
Sources: `results-marimo/results_*_iv2b_*`.

## 2. Within-subject (session-to-session)

Train = session 1 (stratified 80/20 train/val), Test = session 2. Two protocols:
(A) **subject-dependent** (`--protocol within_pure`): train from scratch on the target
subject's session 1 — like-for-like with subject-dependent literature;
(B) **transfer-assisted** (`--protocol within`): pretrain on session 1 of all subjects
(excluding each subject's own fine-tuning val trials — see `within_val_global_mask`),
then fine-tune per subject. Session 2 is never seen during training in either protocol.
All means below are 3-seed (42/1/2) from `results-marimo/`.

| Config | Protocol A (pure) | Protocol B (transfer) |
|---|---|---|
| Baseline UnifiedEEGNet (no alignment) | 71.5 | 76.4 ± 0.8 |
| + Riemannian/Centroid Alignment (RA) | 74.3 | 80.1 ± 2.5 |
| **+ RA + IM-TTA (unified method)** | **76.9** | **83.5 ± 1.1** |

Reference SOTA (subject-dependent 4-class protocol): CTNet 82.52 · MSCARNet 82.66 ·
EEGEncoder 86.46 — comparable to our protocol-A 76.9, NOT to the transfer-assisted 83.5.
Older single-seed rows (`*_base9*`, `*_ea9*`, `*_wratta*` under `results/{fedora,hcilab}/`,
e.g. EA 82.67 ± 0.63 over 6 seeds) are superseded by the seed-matched v2 grid above and
kept only for provenance.

### 2.1 Within-subject ablations (negative / neutral — justify "EA, not X")
Probe on subjects {2,3,5}; baseline (no align) on those = 62.5 / 89.2 / 67.0.

| Lever | S2 | S3 | S5 | Verdict |
|---|---|---|---|---|
| band-pass 4–40 Hz | 52.1 | 91.0 | 55.6 | hurts (broadband best) |
| band-pass 8–30 Hz | 48.6 | 86.5 | 42.4 | hurts more |
| aug-expand ×3 | 60.1 | 89.2 | 57.6 | hurts |
| refit on train+val | — | — | — | hurts (exp1) |
| learnable spatial align (on EA) | 74.3 | 94.8 | 76.4 | neutral vs EA (71.5/95.8/78.5) |
| per-trial adaptive align (on EA) | 67.4 | 93.8 | 70.1 | hurts |
| dual EA+RA fusion | 74.7 | 94.8 | 72.6 | hurts vs EA |
| FreqAware gated-freq-attn + EA | negative | | | hurts |

Conclusion: within-subject is saturated at ~82.7%; EA is the decisive lever, learnable/adaptive
spatial-alignment and frequency tricks do not improve on it.

---

## 3. Cross-subject (LOSO) — main contribution

Train on 8 subjects (both sessions, stratified val), test on the held-out subject (both
sessions), per-subject alignment, trained from scratch.

### 3.1 Alignment × TTA matrix (full-9, v2 archive, 3 seeds each)
| Alignment | no TTA | + IM-TTA |
|---|---|---|
| none | 60.35 ± 1.06 | 66.54 ± 0.36 (+6.2) |
| EA | 64.99 ± 1.30 | 68.22 ± 1.18 |
| **RA** | 64.70 ± 0.67 | **68.11 ± 0.32** |
| EA↔RA subject-gap (seed 42, older snapshot) | superseded — see text |

- Alignment alone: +4.6 (EA) / +4.4 (RA) over no-align.
- IM-TTA alone (no align): +6.2.
- Combined (RA + IM-TTA): **+7.8** over baseline — the two levers overlap
  (subadditive: 4.4 + 6.2 > 7.8), each fixing part of what the other would fix alone.

RA+IM-TTA seeds: 68.17 / 68.40 / 67.77. Per-subject across-seed means (RA → RA+IM-TTA):
S1 77.7→78.6 · S2 45.7→46.9 · S3 85.6→85.2 · S4 52.0→59.8 · S5 52.1→60.0 · S6 57.3→59.4 ·
S7 71.8→74.3 · S8 74.1→76.9 · S9 66.0→71.9. IM-TTA improves 8/9 subjects (S3, at the
dataset ceiling, is the exception); over Tent it improves 9/9 on these means.
S4 and S5 each gain ~7.8 points.

Sources: `results-marimo/results_loso_iv2a_unified_v2_{none,ea,ra}_{off,im}_s{42,1,2}.csv`.
Older `results/{fedora,hcilab}/` rows (none 59.12, EA 64.58, RA 64.12–64.80,
RA+IM 67.28/67.96/68.25, gap row above) are superseded snapshots kept for provenance.

### 3.2 TTA-design ablation — the diversity term is essential
IM-TTA loss = E[H(p)] − div·H(E[p]); `div=0` is plain Tent (entropy-only).

| TTA loss | LOSO (EA, v2, 3 seeds) | Source |
|---|---|---|
| no TTA | 64.99 ± 1.30 | `results_loso_iv2a_unified_v2_ea_off_s{42,1,2}.csv` |
| plain Tent (div=0) | **64.13 ± 0.70** | `..._v2_ea_tent_s{42,1,2}.csv` |
| IM-TTA (div=1) | **68.22 ± 1.18** | `..._v2_ea_im_s{42,1,2}.csv` |

Plain entropy-min ≈ no TTA (the anti-collapse diversity term is what converts TTA into a
+4.1 pp gain on the EA arm; without it, prediction collapse on hard subjects cancels the
benefit). Older `results/{fedora,hcilab}/` values (64.58 / 64.51 / 66.68) are superseded.

### 3.3 TTA-steps sensitivity (RA + IM-TTA, seed 42, single-seed pilot)
| steps | 1 | 5 | 10 | 20 |
|---|---|---|---|---|
| LOSO | 66.78 | 67.28 | 68.17 | 67.98 |

Single-seed pilot only: the 0.5–0.7 pp run-to-run noise is the same size as the
"rise", so no saturation claim is supported — treat steps=5 (used throughout) as a
fixed a-priori choice, not a tuned optimum. Older snapshot sources: `_rs1`,
`_lratta9` (steps=5), `_rs10`, `_rs20`.

---

## 4. Method (novelty)

`tent_adapt` (`train.py`): label-free, source-free test-time adaptation. After training on the
aligned source subjects, adapt **only the BatchNorm affine parameters** on the held-out
subject's **unlabelled** trials (BN on batch statistics) by minimising
**L = E[H(p)] − H(E[p])** (Information Maximization / SHOT-style). The marginal-entropy term
prevents the collapse that plain Tent suffers on hard MI subjects. It uses no labels — a
transductive step that fits LOSO naturally, since the target subject's unlabelled EEG is already
available. To our knowledge this is the first use of source-free information-maximization
test-time adaptation for cross-subject MI-BCI, paired with Euclidean/Riemannian alignment.

CLI: `--align {none,ea,ra}` · `--tta_steps N` · `--tta_div {1=IM,0=Tent}`.

---

## 5. Reproduce

```bash
bash run_all.sh                 # E1+E2+E3 grids (seeds 42/1/2) + regenerate tables
bash run_all.sh --tables-only   # tables from archived CSVs, no training
# single runs (repeat per seed for table means):
python main.py --model unified --protocol within_pure --align ra --tta_steps 5 --tta_div 1.0 --seed 42
python main.py --model unified --protocol loso --align ra --tta_steps 5 --tta_div 1.0 --seed 42
# ablations
python main.py --model unified --protocol loso --align none --tta_steps 5            # none+IM-TTA
python main.py --model unified --protocol loso --align ea --tta_steps 5 --tta_div 0  # plain Tent
```

Seeds 42/1/2 used for multi-seed means. `SEEDS="42" bash run_e1.sh` runs a single-seed
smoke test. Hardware: RTX 2070 SUPER (fedora), GTX 1050 Ti (hci-lab). The two boxes'
archived CSVs agree closely, but 32 of 35 shared files are bit-identical to 16 digits
with no `cudnn.deterministic` flag set — consistent with copied rather than independently
replicated runs — so treat them as one replicate, not two, until re-run with
`--deterministic`. The "EA removes cross-GPU variance" claim is withdrawn pending that.
