# Literature Priority & Exact Citations Audit (`iEnhancer-2L` Leakage & Summary Numbers)

**Date:** 8 December 2026  
**Scope:** (1) Check whether the 100/100 verbatim strong-enhancer train/test overlap in `iEnhancer-2L` has been reported in published literature; (2) document what the original papers claim about redundancy removal (`CD-HIT`); (3) lock exact citations for every benchmark number in `FINAL_RESEARCH_SUMMARY.md`.

---

## 1. Literature Search Summary (Web / PubMed / bioRxiv / GitHub)

Five targeted queries were executed on 8 December 2026:
1. `"iEnhancer-2L" "data leakage" OR "train-test leakage" OR "test set leakage" OR "overlapping sequences"`
2. `"iEnhancer-EL" "independent test" "duplicate" OR "overlap" OR "leakage" OR "redundant"`
3. `"iEnhancer" "100" "strong" "training" "independent" "duplicate" OR "leakage" OR "identical"`
4. `"iEnhancer-2L" "duplicated" OR "duplicates" OR "identical sequences" OR "exact match"`
5. `"iEnhancer-EL" "duplicated" OR "duplicates" OR "identical sequences" OR "in the training set"`

### Outcome
- **No published paper surfaced reporting the 100/100 verbatim strong-enhancer train/test overlap** in `iEnhancer-2L` / `iEnhancer-EL`.
- Instead, the literature consistently repeats that **`CD-HIT` (`cd-hit-est`, `< 80%` pairwise sequence identity)** was applied by Liu et al. (2016, *Bioinformatics* 32:362–369; 2018, *Bioinformatics* 34:3835–3842) to remove redundancy and construct a strictly unseen 400-sequence independent test set (`100` strong, `100` weak, `200` non-enhancer).
- **Pre-submission caveat:** Web search summaries do not exhaustively index full-text supplementary notes or GitHub issue threads. Before journal submission, perform a final manual Google Scholar / EuropePMC full-text check for `"iEnhancer-2L"` combined with `"leakage"`, `"100 strong"`, and `"duplicate"`.

---

## 2. What the Original Papers Claim About Redundancy & Independent Evaluation

- **Liu et al. (2016, `iEnhancer-2L`, *Bioinformatics* 32(3):362–369) — Dataset Source:** Originators of the `2,968`-sequence benchmark (`742` strong + `742` weak + `1,484` non-enhancers). **Verified against the full text:** this paper defines **no independent test set** — §2.1 argues *"there is no need to separate a benchmark dataset into a training dataset and a testing dataset ... if it is examined by the jackknife test"*, and all results are jackknife on the benchmark (Table 1: Layer I Acc `76.89%`, MCC `0.54`, AUC `0.85`; Layer II Acc `61.93%`, MCC `0.24`, AUC `0.66`). **Those figures are therefore not comparable to any independent-test-set number in this report.** On redundancy, §2.1 states only: *"the CD-HIT software ... was used by setting the cutoff threshold at 80% to remove those DNA fragments with high sequence similarity (note that the most stringent cutoff threshold for DNA sequences allowed by CD-HIT was 75%)"* — **the paper does not state whether that filtering was applied within each subset or across splits**, so the scope of the guarantee is undocumented at source.
- **Liu et al. (2018, `iEnhancer-EL`, *Bioinformatics* 34(22):3835–3842) — Independent Set:** Source of the `400`-sequence independent test set (`100` strong, `100` weak, `200` non-enhancers) that every number in this report uses.
- **Tan, Le, Yeh & Chua (2019, *Cells* 8(7):767, Section 3.1, p. 5) — Downstream Method Evaluated on `iEnhancer-2L`:** Our supervisors' prior work evaluated a deep CNN/RNN ensemble on Liu et al.'s community benchmark (inheriting the published split verbatim) and relied on the independent test set as their primary evaluation:
  > *"The dataset used in this study was taken from Liu et al. [11] and subsequently also used in later published works [10,12–14]... In our study, we have opted to rely mainly on the first, the independent dataset test... While this would affect the model selection process to obtain the best model, it does not compromise the final evaluation of the selected model, which is based on the independent dataset."*

### Three-Source Empirical Verification of the 100/100 Verbatim Overlap
The exact 100/100 strong-enhancer overlap (0/100 weak, 0/200 non-enhancer) was independently verified across three public copies of the benchmark:
1. **Tan et al. (2019) official repositories:** `tkokkeng/DeployEnhancerModel/data/enhancer.csv` (1,484 training positives) vs. `tkokkeng/KE5006-AppliedResearch/DataExploration/preprocessing1.ipynb` (Cell 62 output showing `indep_df.iloc[0]` = `ATGCTGCCAGAAGGAAAAGGGGTGGAATTAATGAAACTGGAAGGTT...`, which appears verbatim in `enhancer.csv`).
2. **`chen-bioinfo/iEnhancer-ELM`:** `For the first dataset/dataset/original_enhancer_{train,ind}.txt` — `100` exact train/test duplicates.
3. **`lftxd1/iEnhancer-DLRA`:** `datasets/{strong,weak,non}_{train,test}.txt` — `100/100` `strong_test` sequences appear verbatim in `strong_train`, and `1,484/1,484` training positives match Tan et al.'s `enhancer.csv` verbatim.

---

## 3. Exact Citations for Summary Numbers

| Number in `FINAL_RESEARCH_SUMMARY.md` | Exact Source |
| :--- | :--- |
| **`0.6714`** (Tan et al. Layer 2 AUC) | Tan, Le, Yeh & Chua (*Cells* 2019, 8(7):767), **Table 7 (p. 10) & Table 8 (p. 12)**: Layer 2 `Ours` — Acc `68.49%`, MCC `0.312`, Sn `83.15%`, Sp `45.61%`, AUC **`67.14%`**. |
| **`0.7704`** (Tan et al. Layer 1 AUC) | Tan, Le, Yeh & Chua (*Cells* 2019, 8(7):767), **Table 7 (p. 10) & Table 8 (p. 12)**: Layer 1 `Ours` — Acc `75.50%`, MCC `0.510`, Sn `75.5%`, Sp `76.0%`, AUC **`77.04%`**. |
| **`0.8173`** (`iEnhancer-EL` Layer 1 AUC) | Tan, Le, Yeh & Chua (*Cells* 2019, 8(7):767), **Table 8 (p. 12)** citing Liu et al. (2018): Acc `74.75%`, MCC `0.496`, AUC **`81.73%`**. |
| **`0.2372`** (Ungrouped `shuf3` Comp-LR AUROC) | `research/runs/chr22-3mer-long/grouping_leakage_demo.json` (`composition_lr_ungrouped`), regenerated by `python research/scripts/grouping_leakage_demo.py`. The same run gives exactly `0.5000` once pairs are grouped (`composition_lr_grouped`). |
| **`0.8727`** (Flanking-negative chr22 Comp-LR AUROC) | `research/runs/chr22-3mer-long/baseline_suite_paper.json` (`full_benchmark.arms.composition_lr` on `promoters_chr22_paper.csv`, the 600 bp flanking-negative set). Note: `baseline_suite.json` has no `composition_lr` arm. |
| **`0.1540`** (Stage-1 chr22 eval MLM accuracy) | `research/runs/chr22-3mer-long/history.json` (step `9000`, `eval_mlm_accuracy = 0.154002`). |
