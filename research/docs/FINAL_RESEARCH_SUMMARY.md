# P8 Final Research Summary — Non-Coding Genome Modeling & DNA Benchmark Audits

**Project:** NUS-ISS MTech (AI Systems) Practice Module P8 — *Interpretation of the non-coding genome using deep learning and a large language model*  
**Supervisors:** A/Prof Chua Chin Heng Matthew & Dr Nguyen Quoc Khanh Le (Dept. of Biomedical Informatics, NUS)  
**Repository:** `https://github.com/ibharathikannan/noncoding-genome-llm` (`main`, 80/80 unit tests passing)  
**Interactive Reference:** `research/notebooks/LOGO_P8_Control_Center.ipynb` (Parts 1–14, all outputs saved)

---

## Executive Summary

Across **five independent DNA sequence benchmarks** (chr22 promoters, `iEnhancer-2L` Layers 1 & 2, and three `iDNA-MS` DNA methylation tasks) and **four model families** (67-parameter composition baselines, 0.91M-parameter LOGO Transformers, 0.26M–1.17M 1D CNNs, and a 53.5M whole-genome foundation model `Nucleotide Transformer v2 50M`), this work establishes:

1. **Two widely cited DNA benchmarks are severely confounded by sequence composition and/or verbatim data leakage:**
   - **Enhancer (`iEnhancer-2L` benchmark — Liu et al., *Bioinformatics* 2016; independent test set in Liu et al. 2018; evaluated by Tan, Le, Yeh & Chua, *Cells* 2019):** A **1-parameter GC-content threshold** achieves **`0.8148` AUROC** on Layer 1 — matching `iEnhancer-EL` (`0.8173`, Liu et al. 2018) and beating Tan et al.'s CNN ensemble (`0.7704`, *Cells* 2019, 8(7):767, Table 8, p. 12) on the same 400-sequence independent set. Even 53.5M whole-genome `NT-v2` caps at **`0.8181`**.
   - **Verbatim train/test leakage in the community `iEnhancer-2L` split:** Despite Liu et al. (2016/2018) reporting `CD-HIT` filtering, the widely reused community split that many groups (including our own lab in Tan et al., 2019) evaluated on contains **100/100 strong test enhancers verbatim inside the training set** (`25%` of Layer 1 test; **`50%` of Layer 2 test**; all 100 duplicates are positives, 0 negatives; verified across 3 public copies — see `LITERATURE_AND_CITATIONS_AUDIT.md`). Quantifying raw vs. deduplicated training across 5 seeds shows this split defect is **not cosmetic**: a 264K 1D CNN inflates by **`+0.0385` AUROC** (`0.8062 → 0.8447`, `5/5`, `p = 0.031`) on Layer 1 — **inverting the model ranking** from below 1-param GC to #1 — and by **`+0.2654` AUROC (`+0.2233` MCC)** (`0.6179 → 0.8833`, `5/5`, `p = 0.031`) on Layer 2, while 67-param LR barely moves (`+0.0033` / `+0.0188`).
   - **Chr22 Promoters (`hg19` + EPDnew):** A 67-parameter composition LR hits **`0.8727` AUROC** on unshuffled promoters (`baseline_suite.json`) and **`0.2372`** under ungrouped `shuf3` CV (anti-correlated leakage from paired trinucleotide shuffles; documented in `research/src/logo/train.py#L326-L330`); pair-grouped nested CV restores exact `0.5000` chance.
2. **Readout design (`[CLS]` vs. `[CLS] ⊕ mean ⊕ max` pooled linear) generalizes across model scales:**
   - On 0.91M chr22-pretrained LOGO (`promoters_chr22_shuf3`), adding `+512` params (`+0.06%`) raises AUROC from **`0.6411 → 0.7775`** (`+0.1364`, `5/5`, `p = 0.031`), doubles MCC (`0.1983 → 0.4116`), and eliminates fold collapse (`4/50 → 0/50`).
   - On 53.5M whole-genome `NT-v2 50M` (`promoters_chr22_shuf3`, 30 folds), the same pooled linear head (`+1,024` params) still improves every metric on **`3/3` seeds**: AUROC **`0.9593 → 0.9658`** (`+0.0064`), AUPRC **`0.9668 → 0.9721`**, MCC **`0.7690 → 0.7862`** (`+0.0171`), `0/30` collapsed.
   - On low-label DNA methylation, Pooled Linear beats `[CLS]` by **`+0.0564`** on 100-label `5hmC` and **`+0.0428`** on 250-label `4mC` (both `5/5`, `p = 0.031`).
3. **Where chr22 pretraining helps vs. fails (honest boundary mapping):**
   - Pretraining on 1.6% of the human genome (`chr22-3mer-long`, eval MLM accuracy **`0.1540`** vs. paper's `0.894`) **buys sample efficiency on 100-label Enhancer** (`+0.0485` over Scratch Pooled LOGO, `+0.0378` over 1D CNN; both `5/5`, `p = 0.031`).
   - On **all three 41-nt DNA methylation benchmarks**, chr22 pretraining suffers **negative transfer** relative to a Scratch Pooled LOGO of identical architecture (`6mA`: `−0.0381` [1/5], `−0.0864` [0/5], `−0.0626` [0/5], `−0.0066` [0/5]; `4mC`: `−0.0471` [0/5], `−0.0314` [1/5], `−0.0575` [0/5], `−0.0385` [0/5]; `5hmC` at 250 labels: `−0.1160` [0/5]).
   - On **long 600 bp `shuf3` promoters**, whole-genome `NT-v2 50M` (`0.9658` AUROC / `0.7862` MCC) beats both width-matched 1D CNN (`0.9131` / `0.6500`) and chr22 LOGO (`0.7775` / `0.4116`), consistent with incomplete chr22 pretraining being a primary bottleneck on long regulatory sequences.
   - Conversely, on **short 41-nt center-aligned methylation**, compact 0.9M 3-mer positional Transformers beat both 1D CNN (`+0.2813` AUROC at 500-label `5hmC`, `5/5`, `p = 0.031`) and 53.5M 6-mer `NT-v2` (`0.9464` vs. `0.8385` at 500-label `5hmC`; `0.7212` pretrained / `0.7597` scratch vs. `0.6829` at full yeast `4mC`).

---

## 1. Quantified `iEnhancer-2L` Leakage & Composition Audit

![iEnhancer-2L Leakage & Composition Audit](figures/fig1_enhancer_leakage_audit.png)

*Source files:* `research/runs/external_validation/{composition_audit,external_validation,enhancer_raw,enhancer_layer2_dedup,enhancer_layer2_raw}.json` (5 seeds `42–46`, `full` train budget).

| Task (Leaked Test Fraction) | Arm | Dedup AUROC | Raw AUROC | **Δ AUROC (Raw − Dedup)** | Raw > Dedup | Dedup MCC | Raw MCC | **Δ MCC** |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|
| **Layer 1** (`100/400` = 25% test) | `1-param GC only` | 0.8148 | 0.8148 | +0.0000 | — | — | — | — |
| | `67-param Comp LR` | 0.8133 | 0.8166 | +0.0033 | 5/5 | 0.4912 | 0.5201 | +0.0289 |
| | `LOGO [CLS] Linear` | 0.8123 | 0.8195 | +0.0072 | 5/5 | 0.4953 | 0.5141 | +0.0188 |
| | `LOGO Pooled Linear` | 0.8151 | 0.8235 | +0.0084 | 5/5 | 0.4979 | 0.5039 | +0.0060 |
| | `Scratch Pooled Linear` | 0.8109 | 0.8163 | +0.0054 | 4/5 | 0.4852 | 0.4968 | +0.0116 |
| | **`1D CNN Baseline (264K)`** | **0.8062** | **0.8447** | **`+0.0385` (`p = 0.031`)** | **5/5** | **0.4726** | **0.5261** | **`+0.0535`** |
| **Layer 2** (`100/200` = 50% test) | `1-param GC only` | 0.6231 | 0.6231 | +0.0000 | — | — | — | — |
| | `67-param Comp LR` | 0.6715 | 0.6903 | +0.0188 | 5/5 | 0.2334 | 0.2309 | −0.0025 |
| | `LOGO [CLS] Linear` | 0.6481 | 0.6497 | +0.0017 | 3/5 | 0.2051 | 0.2578 | +0.0527 |
| | `LOGO Pooled Linear` | 0.6537 | 0.6703 | +0.0166 | 5/5 | 0.2069 | 0.2565 | +0.0497 |
| | `Scratch Pooled Linear` | 0.6160 | 0.6832 | **`+0.0672` (`p = 0.031`)** | 5/5 | 0.1791 | 0.3171 | `+0.1380` |
| | **`1D CNN Baseline (264K)`** | **0.6179** | **0.8833** | **`+0.2654` (`p = 0.031`)** | **5/5** | **0.1495** | **0.3728** | **`+0.2233`** |

**Mechanism:** A 67-parameter linear composition model cannot memorize individual 200 bp strings (`+0.0033` on Layer 1). A 264K 1D CNN with k-mer motif filters memorizes the 100 verbatim strong enhancers in `train`, inflating Layer 1 by **`+0.0385` AUROC** (reversing its rank from worst to #1) and Layer 2 by **`+0.2654` AUROC** (jumping 21 points above published Tan et al. *Cells* 2019, Table 8, p. 12: `0.6714` purely from memorization). Full literature search and citations are logged in `research/docs/LITERATURE_AND_CITATIONS_AUDIT.md`.

---

## 2. Chr22 `shuf3` Promoter Architecture & Pretraining Ladder

![Chr22 shuf3 Promoter Architecture Ladder](figures/fig2_promoter_architecture_ladder.png)

*Source files:* `research/runs/chr22-3mer-long/{pooled_ablation,pooling_controls,hybrid_ablation}_multiseed.json` (5 seeds × 10 pair-grouped folds = 50 folds) and `research/runs/priority2_ntv2/ntv2_comparator.json` (3 seeds × 10 folds = 30 folds).

| Arm | Params | AUROC | AUPRC | F1 | MCC | Collapsed Folds |
| :--- |---:|---:|---:|---:|---:|---:|
| 67-param Comp LR | 68 | 0.5000 | — | — | 0.0000 | — |
| Rung A: LOGO Pretrained `[CLS]` Linear | 905,729 | 0.6411 | 0.6418 | 0.6329 | 0.1983 | 4/50 |
| Control 1: LOGO Pretrained `[CLS]` MLP | 971,521 | 0.6602 | — | — | 0.2257 | 1/50 |
| Control 3: LOGO Scratch Pooled MLP* | 1,102,593 | 0.6938 | — | — | 0.2795 | 15/50 |
| Rung C MLP: LOGO Pretrained Pooled MLP | 1,102,593 | 0.7618 | — | — | 0.3808 | 0/50 |
| **Rung C Linear: LOGO Pretrained Pooled Linear** | **906,241** | **0.7775** | **0.7787** | **0.7109** | **0.4116** | **0/50** |
| Rung D: Parallel Hybrid (LOGO + 1D CNN) | 1,172,481 | 0.8359 | — | — | 0.4951 | 0/50 |
| 1D CNN Baseline (scratch) | 263,937 | 0.8888 | — | — | 0.6024 | 0/50 |
| 1D CNN Width-Matched (scratch, `E=256, F=296`) | 1,173,473 | 0.9131 | 0.9203 | 0.8249 | 0.6500 | 0/50 |
| `NT-v2 50M` `[CLS]` Linear (whole-genome) | 53,534,914 | 0.9593 | 0.9668 | 0.8744 | 0.7690 | 0/30 |
| **`NT-v2 50M` Pooled Linear (Rung C head)** | **53,535,938** | **0.9658** | **0.9721** | **0.8797** | **0.7862** | **0/30** |

*\*Note: Promoter Scratch control used an MLP head (no `logo_scratch_pooled_linear` arm was run on promoters); Rung B (`Conv1D(2,3,5)`) failed to replicate across checkpoints (`chr22-3mer-long` `+0.0273` all 5 seeds / `+0.0181` on 3 clean seeds; `chr22-3mer-v2` `+0.0090` all 5 seeds / `+0.0046` on 2 clean seeds).*

---

## 3. Low-Label Sample-Efficiency Curves Across 4 External Benchmarks

![Low-Label Sample-Efficiency Curves](figures/fig3_low_label_curves.png)

*Collapse accounting:* `NT-v2 50M` had `1/3` collapsed runs on `enhancer_layer1` (`b=100` and `b=500`) and `2/3` collapsed on `methyl_4mC_Scerevisiae` (`b=100`); `1D CNN` had `2/5` collapsed on `methyl_5hmC_Hsapiens` (`b=100`). All collapsed points are highlighted in Fig. 3 and tabulated in `research/runs/external_validation/external_validation.md` and `research/runs/priority2_ntv2/ntv2_comparator.md`.

---

## 4. Reproducibility & Verification Commands

```bash
# 1. Install dependencies (including transformers==4.49.0 for Priority 2 NT-v2 50M)
pip install -r research/requirements.txt

# 2. Run all 80 unit tests
python -m pytest research/tests -q

# 3. Fetch & verify all 5 external datasets (~13s; research/data/ is gitignored)
python research/scripts/fetch_external_datasets.py

# 4. Run 67-param composition-shortcut audit (~10s)
python research/scripts/audit_external_composition.py
```
