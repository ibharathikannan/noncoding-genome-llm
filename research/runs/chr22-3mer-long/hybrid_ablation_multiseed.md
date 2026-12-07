# Rung D — Parallel Hybrid Ablation (fusion_head=linear)

- **Dataset:** `data/promoters_chr22_shuf3.csv` | **Checkpoint:** `runs/chr22-3mer-long/checkpoint.pt`
- **Seeds:** 42, 43, 44, 45, 46 | **Folds:** 10

## 1. Five-arm summary (means across seeds)

| Arm | Total Params | Trainable Params | AUROC | AUPRC | F1 | MCC | Collapsed folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D CNN baseline (E=128, F=128) | 263,937 | 263,937 | 0.8888 | 0.8984 | 0.8017 | 0.6024 | 0/50 |
| 1D CNN width-matched (E=256, F=296) | 1,173,473 | 1,173,473 | 0.9131 | 0.9203 | 0.8249 | 0.6500 | 0/50 |
| Rung D: Parallel Hybrid (both trainable) | 1,172,481 | 1,172,481 | 0.8359 | 0.8443 | 0.7537 | 0.4951 | 0/50 |
| Rung D ablation: Frozen LOGO + trainable CNN | 1,172,481 | 267,009 | 0.8492 | 0.8595 | 0.7630 | 0.5189 | 0/50 |
| Rung D ablation: Trainable LOGO + frozen CNN | 1,172,481 | 908,929 | 0.7491 | 0.7506 | 0.6914 | 0.3665 | 0/50 |

## 2. Key paired contrasts (AUROC & MCC)

| Question | Comparison (B − A) | Δ AUROC (sd) | AUROC wins (p) | Δ MCC (sd) | MCC wins (p) |
|---|---|---:|---:|---:|---:|
| Beats standalone 1D CNN bar? | `hybrid_parallel` − `cnn_1d_baseline` | **-0.0529** (0.0083) | 0/5 (1.000) | **-0.1073** (0.0169) | 0/5 (1.000) |
| Beats width-matched 1D CNN control? | `hybrid_parallel` − `cnn_1d_width_matched` | **-0.0772** (0.0067) | 0/5 (1.000) | **-0.1549** (0.0234) | 0/5 (1.000) |
| Does fine-tuning LOGO help over frozen LOGO? | `hybrid_parallel` − `hybrid_freeze_logo` | **-0.0133** (0.0123) | 1/5 (0.969) | **-0.0238** (0.0280) | 1/5 (0.969) |
| Does trainable CNN help over frozen CNN? | `hybrid_parallel` − `hybrid_freeze_cnn` | **+0.0868** (0.0073) | 5/5 (0.031) | **+0.1286** (0.0158) | 5/5 (0.031) |
| Does frozen LOGO still help standalone CNN? | `hybrid_freeze_logo` − `cnn_1d_baseline` | **-0.0396** (0.0065) | 0/5 (1.000) | **-0.0835** (0.0200) | 0/5 (1.000) |

## 3. How to read this

The result is negative, and the controls are what make it trustworthy rather
than merely disappointing.

- **The fair bar was set before the run and the hybrid missed it.** A
  width-matched 1D CNN (1,173,473 params, 0.08% off the hybrid's 1,172,481)
  reaches 0.9131 AUROC against the hybrid's 0.8359. The hybrid loses by
  0.0772 on 0 of 5 seeds. It also loses to the *small* 263,937-parameter CNN
  by 0.0529, again 0/5. So this is not a parameter-budget artefact in either
  direction: the CNN wins at equal size and at a quarter of the size.
- **The learning-rate grid is not the explanation.** The hybrid was given an
  extended grid including the CNN's preferred 3e-03 and chose it on most
  folds, so the CNN branch inside the hybrid was not starved by a grid tuned
  for the transformer. That was the obvious confound and it is closed.
- **The LOGO branch is not neutral, it is harmful.** Frozen LOGO plus a
  trainable CNN scores 0.8492 against 0.8888 for the same CNN alone -- same
  grid, same folds, same branch. Concatenating 768 frozen transformer
  features into the fusion head costs the CNN 0.0396 AUROC. Late fusion here
  is dilution, not complementarity.
- **All the signal is in the CNN branch.** Freezing the CNN costs 0.0868
  (5/5, p=0.031); freezing LOGO costs nothing -- it is worth +0.0133, i.e.
  fine-tuning the transformer branch makes the hybrid slightly worse.
- **One variant is untested:** `fusion_head="mlp"`. Given a 0.0772 deficit at
  0/5 seeds, a nonlinear fusion head is unlikely to close it, and the
  frozen-branch contrasts say the problem is what the LOGO branch contributes
  rather than how it is combined. Worth a line in the write-up, not a run.

The honest conclusion for the ladder: **C was the last rung that helped.**
Rung D answers "are convolution and pretrained attention complementary on
this task?" with no.
