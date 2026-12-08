# Composition Shortcuts and Verbatim Train–Test Leakage in a Widely Used Enhancer Benchmark: A Controlled Audit Using Compact Genomic Language Models

**Bharathikannan Ilanchezhiyan** <sup>1</sup>**, Matthew Chin Heng Chua** <sup>2,*</sup> **and Nguyen Quoc Khanh Le** <sup>3,4,5,*</sup>

<sup>1</sup> Institute of Systems Science, 25 Heng Mui Keng Terrace, National University of Singapore, Singapore 119615, Singapore

<sup>2</sup> Department of Biomedical Informatics, Yong Loo Lin School of Medicine, National University of Singapore, Singapore

<sup>3</sup> Professional Master Program in Artificial Intelligence in Medicine, College of Medicine, Taipei Medical University, Taipei 106, Taiwan

<sup>4</sup> Research Center for Artificial Intelligence in Medicine, Taipei Medical University, Taipei 106, Taiwan

<sup>5</sup> Translational Imaging Research Center, Taipei Medical University Hospital, Taipei 110, Taiwan

<sup>*</sup> Correspondence: matthewchua@nus.edu.sg (M.C.H.C.); khanhlee87@gmail.com (N.Q.K.L.)

**Article Type:** Original Research Article

---

## Abstract

Benchmark datasets govern which methods the sequence-biology literature rewards. We audit two widely reused DNA benchmarks — the `iEnhancer-2L` enhancer set and three `iDNA-MS` methylation sets — using a deliberately simple protocol: a 67-parameter composition-only logistic regression, a 0.26M-parameter one-dimensional convolutional network, a 0.91M-parameter reimplementation of the LOGO genomic language model, and a 53.5M-parameter whole-genome foundation model, all evaluated on identical folds across five random seeds with paired non-parametric tests. Two defects emerge in the enhancer benchmark. First, a one-parameter GC-content threshold reaches 0.8148 AUROC on Layer 1, exceeding the 0.7704 reported by a published convolutional-recurrent ensemble on the same independent test set: the task is largely solvable from nucleotide composition alone. Second, 100 of the 100 strong enhancers in the independent test set occur verbatim in the training set, representing 25% of the Layer 1 test set and 50% of Layer 2. We verify this across three independent public redistributions of the benchmark and show by an 8-mer Jaccard sweep that the contamination is confined to exact duplicates. Quantifying the consequence by retraining on deduplicated versus unmodified training sets, we find the defect is not cosmetic and is strongly capacity-dependent: the 67-parameter model shifts by +0.0033 AUROC on Layer 1, whereas the convolutional network inflates by +0.0385 on Layer 1 and +0.2654 on Layer 2 (five seeds, 5/5, p = 0.031). Critically, the leakage reverses the apparent ranking of architectures in both directions. We further map where small-corpus pretraining helps and where it does not, reporting negative transfer on all three methylation tasks. We release deduplicated splits, the audit scripts, and a reproducible notebook.

**Keywords:** benchmark integrity, data leakage, enhancer prediction, genomic language models, DNA methylation, model evaluation

---

## 1. Introduction

Deep learning for regulatory genomics is evaluated almost entirely on a small number of shared benchmark datasets. When a benchmark is reused across dozens of papers, its construction decisions propagate silently into every reported comparison, and defects in it are amplified rather than averaged away [1], [2]. Two classes of defect are especially consequential. A *shortcut* exists when a trivial feature of the data suffices for the task, so that reported gains measure sensitivity to that feature rather than the biological signal the benchmark claims to probe [3]. *Leakage* exists when information from the evaluation set is present in the training set, so that memorisation is rewarded as generalisation [1], [4].

The `iEnhancer-2L` benchmark [5] is among the most reused resources in sequence-based enhancer prediction. Introduced with a two-layer pseudo-k-tuple composition predictor, it comprises 2,968 training sequences of 200 bp — 742 strong enhancers, 742 weak enhancers and 1,484 non-enhancers — drawn from ChromHMM chromatin-state annotations across nine cell lines. The accompanying 400-sequence independent evaluation set (100 strong, 100 weak, 200 non-enhancers) was introduced subsequently with `iEnhancer-EL` [6] and has since served as the common yardstick for a long line of successor methods, including ensemble convolutional and recurrent architectures [7], convolutional ensembles [8], and transformer-based enhancer language models [9]. The original construction reports redundancy filtering with CD-HIT [10] at an 80% identity cutoff, with the explicit note that 75% is the most stringent cutoff the tool permits for DNA.

Prior work has established that train–test overlap inflates performance in adjacent genomic settings. A curated enhancer–gene interaction benchmark attributed a large apparent performance drop in one method to flanking-sequence padding that raised the probability of overlap between training and test data, and argued more generally that randomised cross-validation severely overfits supervised models whose features overlap across folds [2]. Equivalent audits in other domains have shown that leakage can arise from the split itself and from preprocessing applied before splitting [4]. We are not aware of an equivalent audit of the `iEnhancer-2L` splits, nor of a published comparison between a one-parameter composition baseline and the deep models evaluated on them.

This work makes four contributions.

1. We quantify a composition shortcut in `iEnhancer-2L`. A single-parameter GC-content model attains 0.8148 AUROC on Layer 1, matching the 0.8173 reported for an ensemble method [6] and exceeding the 0.7704 of a published convolutional–recurrent ensemble [7], while a 53.5M-parameter whole-genome foundation model [11] reaches only 0.8181.
2. We document verbatim train–test leakage: all 100 strong enhancers in the independent set occur exactly in the training set. We verify this across three independent public redistributions, and show the contamination comprises exact duplicates only.
3. We quantify the consequence under a controlled deduplication protocol and show the effect is capacity-dependent and large enough to invert architecture rankings in both directions.
4. We map the boundary of small-corpus pretraining, including a negative-transfer result on three methylation tasks, as a control demonstrating that the audit protocol detects absence of effect as readily as presence.

Throughout, our emphasis is on measurement protocol rather than on proposing a new predictor. The models serve as instruments of differing capacity; the object of study is the benchmark.

---

## 2. Research Methodology

### 2.1 Datasets

Five benchmarks were used. The enhancer benchmark `iEnhancer-2L` [5], [6] provides Layer 1 (enhancer versus non-enhancer; 2,968 train, 400 test) and Layer 2 (strong versus weak enhancer; 1,484 train, 200 test), all sequences 200 bp over the alphabet {A,C,G,T}. Three DNA methylation benchmarks were taken from the `iDNA-MS` collection [12]: 5hmC in *H. sapiens* (2,344 train / 2,344 test), 6mA in *H. sapiens* (18,336 / 18,334) and 4mC in *S. cerevisiae* (1,980 / 1,978), each 41 nt and centred on the candidate site. A promoter benchmark was constructed from human chromosome 22 (hg19) with transcription start sites from EPDnew, used for pretraining-stage evaluation.

All five datasets are downloaded and integrity-checked by a single script, which verifies sequence counts, lengths, alphabet and class balance against a stored manifest, and cross-checks the enhancer training positives against the official redistribution of a prior study [7].

### 2.2 Negative-control design for the promoter benchmark

A composition-matched negative set is required before any architectural claim can be made. We generate each negative as a 3-mer–preserving shuffle of a specific positive, so that trinucleotide composition is identical by construction and a composition-only model must score exactly chance.

This construction introduces a subtlety that must be handled explicitly. Because each negative is *derived from* a particular positive, the two are statistically coupled. If a derived pair is split across cross-validation folds, a composition-only model trained on one member is systematically *wrong* on the other, producing an AUROC far below chance rather than at chance. We measure this directly: under ungrouped ten-fold cross-validation the 67-parameter composition model scores 0.2372 AUROC, while assigning each derived pair to a single fold restores exactly 0.5000 on identical data and folds. All promoter results below use pair-grouped folds.

### 2.3 Models

Four model families of deliberately differing capacity were evaluated.

**Composition baselines.** A one-parameter model thresholding GC fraction, and a 67-parameter logistic regression over GC fraction, CpG observed/expected ratio, AT-skew, and the 64 trinucleotide frequencies, standardised and fitted with L2 regularisation. These encode *what* bases are present and nothing about their order, and therefore provide a direct estimate of the compositional ceiling of each task.

**One-dimensional convolutional network.** A scratch-trained CNN with 263,937 parameters (embedding 128, 128 filters), plus a width-matched variant with 1,173,473 parameters (embedding 256, 296 filters) used where parameter-matched comparison against the transformer is required.

**LOGO.** A reimplementation in PyTorch of the ALBERT-style encoder of the LOGO architecture [13]: two hidden layers with cross-layer weight sharing, factorised embedding of size 128, hidden size 256, eight attention heads, 3-mer non-overlapping tokenisation. Parameter counts were verified against the published supplementary table. Stage-1 masked-language-model pretraining used chromosome 22 only — approximately 1.6% of the human genome — reaching an evaluation masked-token accuracy of 0.1540 against the 0.894 reported for whole-genome pretraining in the original work. This gap is a deliberate and documented constraint of an 8 GB consumer GPU, and is treated throughout as a property of the instrument rather than a result.

Two readout heads were compared: a linear classifier on the `[CLS]` token (905,729 parameters) and a linear classifier on the concatenation `[CLS] ⊕ mean ⊕ max` over token positions (906,241 parameters, an increase of 0.06%).

**Whole-genome foundation model.** Nucleotide Transformer v2 50M multi-species [11] (53,534,914 encoder parameters, 6-mer tokenisation), fine-tuned with both readout heads.

### 2.4 Evaluation protocol

Every arm within a comparison is evaluated on identical fold assignments, differing only in the factor under test. Promoter experiments use ten-fold pair-grouped nested cross-validation with an inner validation split for per-fold learning-rate selection and early stopping. External benchmarks use the published train/test split, repeated across five random seeds (42–46), at label budgets of 100, 250, 500 and the full training set.

Three protocol decisions deserve statement because they materially affect what the numbers mean.

**Pairing.** A seed fixes the fold assignment, so arms are compared *within* seed and the per-seed differences are averaged. With three to five repeats, pairing is what makes any inference possible.

**Non-parametric testing.** Given n = 3 to 5, we report an exact one-sided sign test over per-seed differences rather than a t-test, together with the win count. We report p-values as descriptive quantities and do not treat p = 0.031 — the floor attainable at n = 5 — as a strong significance claim.

**Degenerate-fold accounting.** A fold in which a model predicts almost a single class throughout yields a metric that is not merely weak but meaningless. We count such folds for every arm and report them alongside every mean, rather than silently averaging them in.

A final protocol note concerns reproducibility. Fixing all random seeds does *not* make these GPU runs bit-reproducible: `scaled_dot_product_attention` accumulates non-deterministically in its backward pass, and per-fold learning-rate selection compounds the difference. We verified this directly — two runs of an identical configuration with identical seeds and folds scored 0.6873 and 0.6673 AUROC, a spread the same size as the effects under test. This is precisely why every comparison in this work is repeated across seeds and reported with its spread.

### 2.5 Leakage audit protocol

Exact overlap was computed as the set intersection of training and test sequence strings. To determine whether contamination extended beyond exact matches, every non-duplicate test sequence was compared against the entire training set by 8-mer Jaccard similarity, and the maximum similarity recorded.

To quantify the consequence, each arm was trained twice under otherwise identical conditions: once on the unmodified published training set, and once on a training set from which exact test duplicates had been removed. The evaluation set is unchanged between the two conditions, so the difference isolates the effect of the contaminated training examples.

---

## 3. Results and Discussion

### 3.1 A one-parameter model is competitive with published deep architectures

Table 1 places composition-only baselines beside published results on the same 400-sequence independent set.

**Table 1:** Composition baselines against published methods on the `iEnhancer-2L` Layer 1 independent test set (AUROC).

| Model | Parameters | AUROC |
|---|---:|---:|
| GC content, threshold | 1 | 0.8148 |
| Composition logistic regression | 67 | 0.8166 |
| `iEnhancer-EL` [6] | — | 0.8173 |
| Convolutional–recurrent ensemble [7] | — | 0.7704 |
| Nucleotide Transformer v2 50M [11] | 53,534,914 | 0.8181 |
| LOGO, pooled linear head (this work) | 906,241 | 0.8151 |

A single scalar — GC fraction — separates enhancers from non-enhancers on this benchmark about as well as every method in the table. The spread across the entire column is 0.0477 AUROC, from a one-parameter model to one with fifty-three million. We do not read this as evidence that the deep models are poorly constructed; we read it as evidence that **Layer 1 of this benchmark does not require sequence-order information to solve**, and therefore cannot discriminate between methods on the basis of their ability to model it.

The same pattern is weaker but present on Layer 2 (strong versus weak), where GC alone reaches 0.6231 and the 67-parameter model 0.6903.

By contrast, the three methylation benchmarks are genuinely positional. On each, the best neural arm exceeds the 67-parameter composition ceiling by +0.1447 to +0.1654 AUROC, and the published `MaskDNA-PGD` results [12] exceed it by +0.153 to +0.185. These tasks therefore *do* reward order-sensitive modelling, and serve as a positive control showing that the composition audit is not simply pessimistic about every dataset.

### 3.2 All 100 strong test enhancers occur verbatim in the training set

Set intersection between the published training and independent test sequences yields 100 exact matches in Layer 1 and 100 in Layer 2. Every duplicate is a positive: zero non-enhancers and zero weak enhancers are duplicated. Because the Layer 1 test set contains 400 sequences and Layer 2 contains 200, the contaminated fractions are 25% and 50% respectively, and in Layer 2 the duplicated class is exactly the positive class.

Three properties of this contamination matter for interpretation.

**It is reproducible across redistributions.** The identical 100/100 overlap is present in three independently maintained public copies of the benchmark, including the official repository of a prior published study. The defect is therefore a property of the community-standard split rather than of any one download.

**It consists of exact duplicates only.** Every one of the 300 non-duplicate Layer 1 test sequences, and all 100 in Layer 2, has maximum 8-mer Jaccard similarity below 0.5 against the whole training set. There is no graded band of near-duplicates. This is a clean, bounded claim, and it rules out the alternative reading that the benchmark is merely generally redundant.

**The source does not document the scope of its redundancy filtering.** The originating work states that CD-HIT [10] was applied at an 80% cutoff "to get rid of redundancy and avoid bias", noting that 75% is the most stringent threshold the tool allows for DNA. The text does not state whether filtering was applied within each class subset or across the training and evaluation partitions. The empirical result above indicates that, whatever its scope, it did not remove exact matches between the training set and the later independent set.

### 3.3 The leakage is capacity-dependent and reverses model rankings

Table 2 reports each arm trained on the unmodified and the deduplicated training set, with the evaluation set held fixed.

**Table 2:** Effect of removing the 100 duplicated training sequences. Five seeds; Δ is unmodified minus deduplicated AUROC.

| Benchmark | Model | Params | Dedup. | Unmodified | Δ AUROC | Wins |
|---|---|---:|---:|---:|---:|---:|
| Layer 1 (25% leaked) | GC threshold | 1 | 0.8148 | 0.8148 | +0.0000 | — |
| | Composition LR | 67 | 0.8133 | 0.8166 | +0.0033 | 5/5 |
| | LOGO, `[CLS]` | 905,729 | 0.8123 | 0.8194 | +0.0071 | 5/5 |
| | LOGO, pooled | 906,241 | 0.8151 | 0.8235 | +0.0084 | 5/5 |
| | **1D CNN** | **263,937** | **0.8062** | **0.8447** | **+0.0385** | **5/5** |
| Layer 2 (50% leaked) | GC threshold | 1 | 0.6231 | 0.6231 | +0.0000 | — |
| | Composition LR | 67 | 0.6715 | 0.6903 | +0.0188 | 5/5 |
| | LOGO, pooled | 906,241 | 0.6537 | 0.6703 | +0.0166 | 5/5 |
| | LOGO scratch, pooled | 906,241 | 0.6160 | 0.6832 | +0.0672 | 5/5 |
| | **1D CNN** | **263,937** | **0.6179** | **0.8833** | **+0.2654** | **5/5** |

The inflation scales with model capacity and with the leaked fraction. A 67-parameter linear model over composition features cannot represent an individual 200 bp string and gains 0.0033 AUROC on Layer 1; a convolutional network with motif filters can, and gains 0.0385. Doubling the leaked fraction from 25% to 50% raises the convolutional inflation from 0.0385 to 0.2654 — a 0.27 AUROC gain attributable entirely to memorisation of training examples that reappear at test time.

The consequence for method comparison is more serious than the inflation itself, because **the leakage reverses the apparent ranking of architectures, in both directions**:

- On Layer 1, the convolutional network is the *worst* arm in the table when trained on deduplicated data (0.8062, below the one-parameter GC threshold at 0.8148), and the *best* arm when trained on the published set (0.8447).
- On Layer 2, the published split makes the convolutional network appear to beat the transformer by 0.2130 AUROC (0.8833 against 0.6703, 0/5 seed wins for the transformer). After deduplication the ordering inverts: the transformer leads by 0.0358 (0.6537 against 0.6179, 5/5, p = 0.031).

A benchmark on which architecture A appears to beat architecture B by 0.21 before deduplication and to lose to it after cannot support conclusions about architecture. Since the contaminated split is the one the successor literature has used, published rankings derived from it should be interpreted with this in mind, and the relative standing of high-capacity models is most affected.

### 3.4 Where small-corpus pretraining helps, and where it does not

Because the protocol above is designed to detect inflated effects, it is worth demonstrating that it detects absent and negative effects equally. We therefore report the boundary of our own pretraining honestly.

Pretraining on 1.6% of the human genome (masked-token accuracy 0.1540) produces a measurable sample-efficiency gain in exactly one regime: the 100-label enhancer budget, where the pretrained model exceeds an identically shaped scratch control by +0.0485 AUROC and the convolutional baseline by +0.0378 (both 5/5, p = 0.031). The advantage disappears as labels increase.

On all three methylation benchmarks, the same pretraining produces **negative transfer** relative to an architecturally identical scratch control: 6mA at −0.0381, −0.0864, −0.0626 and −0.0066 across the four budgets; 4mC at −0.0471, −0.0314, −0.0575 and −0.0385; 5hmC at −0.1160 at the 250-label budget. The scratch control wins 0 or 1 of 5 seeds in almost every case. We take this as evidence that chromosome-22 masked-language-model statistics do not transfer to 41-nt site-centred methylation contexts, and we note that it is the same statistic, computed the same way, that produced the favourable enhancer result above.

Two further observations follow. First, readout design transfers across model scale: replacing a `[CLS]` head with a pooled `[CLS] ⊕ mean ⊕ max` linear head adds 0.06% parameters and raises promoter AUROC from 0.6411 to 0.7775 (+0.1364, 5/5), while eliminating fold collapse (4/50 to 0/50); the same modification applied to the 53.5M-parameter foundation model improves every metric on 3/3 seeds (0.9593 to 0.9658). Second, on 41-nt methylation, a 0.9M-parameter 3-mer model outperforms the 53.5M-parameter 6-mer foundation model (0.9464 against 0.8385 at the 500-label 5hmC budget), consistent with 6-mer tokenisation compressing a 41-nt window into roughly seven tokens. We note this is confounded by corpus, scale, tokenisation and architecture simultaneously, and state it as an observation requiring a controlled follow-up rather than a conclusion.

### 3.5 Figures

![fig](figures/fig1_enhancer_leakage_audit.png)

**Figure 1:** `iEnhancer-2L` leakage and composition audit. Left (Panel A): Layer 1 (25% test sequences leaked) deduplicated vs. unmodified raw AUROC across all five arms, with 1-parameter GC and published reference lines. Right (Panel B): Layer 2 (50% test sequences leaked) deduplicated vs. unmodified raw AUROC, showing capacity-dependent inflation up to +0.2654 AUROC for the 1D CNN.

![fig](figures/fig2_promoter_architecture_ladder.png)

**Figure 2:** Promoter architecture and readout ladder on composition-matched `shuf3` negatives under ten-fold pair-grouped cross-validation, from the 67-parameter composition control at chance through readout variants to the whole-genome foundation model.

![fig](figures/fig3_low_label_curves.png)

**Figure 3:** Label-budget curves across four external benchmarks at 100, 250, 500 and full supervision, with degenerate-fold points marked.

---

## 4. Conclusion

We audited two families of widely reused DNA sequence benchmarks with a protocol built around capacity-graded controls, identical folds, paired non-parametric testing and explicit degenerate-fold accounting. The enhancer benchmark `iEnhancer-2L` exhibits two independent defects. Its Layer 1 task is largely solvable from nucleotide composition: a single GC-content parameter reaches 0.8148 AUROC, matching an ensemble method at 0.8173, exceeding a published convolutional–recurrent ensemble at 0.7704, and falling only 0.0033 short of a 53.5M-parameter whole-genome foundation model. Separately, all 100 strong enhancers in the independent evaluation set occur verbatim in the training set — 25% of the Layer 1 evaluation set and 50% of Layer 2 — a contamination we confirm across three independent public redistributions and show to consist of exact duplicates alone, with no graded band of near-duplicates.

The consequence is capacity-dependent and large. Removing the duplicated training sequences moves a 67-parameter composition model by 0.0033 AUROC but a 264K-parameter convolutional network by 0.0385 on Layer 1 and 0.2654 on Layer 2. Most importantly for the literature that uses this benchmark, the contamination reverses architecture rankings in both directions: the convolutional network moves from below a one-parameter baseline to first place on Layer 1, and from apparently beating the transformer by 0.2130 AUROC to losing to it by 0.0358 on Layer 2. Comparative claims resting on the published split are therefore not safely interpretable as statements about architecture, and the distortion is largest for exactly the high-capacity models the field is most interested in.

As a control on the protocol itself, we report where our own method fails. Pretraining on 1.6% of the human genome yields a sample-efficiency gain confined to the 100-label enhancer budget and produces consistent negative transfer on all three methylation benchmarks relative to an architecturally identical scratch control. The same measurement machinery that produced the leakage result produces this unfavourable one.

The practical recommendation is narrow and actionable: benchmark redistributions should state the scope of redundancy filtering, deduplication should be verified across the train–evaluation boundary rather than within class subsets, and every sequence benchmark should publish a composition-only baseline so that readers can see what fraction of the task does not require a model. We release deduplicated splits, the audit scripts and a reproducible notebook to make both checks routine.

---

## 5. Study Limitations

Several limitations qualify the claims above.

**Scale of the pretraining corpus.** Stage-1 pretraining used chromosome 22 alone and reached masked-token accuracy 0.1540 against the 0.894 reported for whole-genome pretraining. Results involving our pretrained model therefore characterise a small-corpus regime and should not be read as evaluations of the LOGO architecture at its intended scale. This constraint was imposed by an 8 GB consumer GPU and is documented rather than worked around.

**Breadth of the leakage audit.** The leakage finding covers one benchmark family with two layers. The three methylation benchmarks were audited with the same protocol and found clean (0, 1 and 0 duplicates), which bounds the claim but does not establish how common the defect is across sequence benchmarks generally.

**Attribution of the tokenisation effect.** The comparison between our 3-mer model and the 6-mer foundation model differs simultaneously in pretraining corpus, parameter count, tokenisation granularity and architecture. The observation that a compact 3-mer model outperforms a 53.5M-parameter 6-mer model on 41-nt inputs is consistent with a tokenisation-granularity explanation but does not isolate it. A whole-genome 3-mer model evaluated on the same tasks would be required.

**Statistical power.** Repeats are limited to five seeds for external benchmarks and three for the foundation-model comparison. The exact sign test cannot return a p-value below 0.031 at n = 5, so p-values here are descriptive and the effect sizes and win counts carry the argument.

**Non-determinism.** GPU attention backward passes are not bit-reproducible, and per-fold learning-rate selection compounds this. Two runs of an identical configuration differed by 0.02 AUROC. All comparisons are consequently repeated and reported with spread, but individual numbers should be read with this noise floor in mind.

**Literature priority.** Our search of the published literature did not surface a prior report of this leakage, but web search does not exhaustively index full texts and supplementary material. A systematic citation-level search should be completed before any priority claim is made.

---

## Declarations

**Acknowledgements:** This work was conducted as part of the Master of Technology (Artificial Intelligence Systems) Practice Module at the Institute of Systems Science, National University of Singapore.

**Funding source:** None.

**Competing Interests:** The authors declare no competing interests. The audited community benchmark [5], [6] has been used in prior work co-authored by M.C.H.C. and N.Q.K.L. [7]; the analysis reported here reflects an independent audit of the shared split.

**Human and Animal Related Study:** Not applicable. This study used only publicly available, previously published, de-identified DNA sequence datasets and the human reference genome. No new human or animal subjects were involved.

**Ethical Approval:** Not required; no human or animal subjects were involved.

**Informed Consent:** Not applicable.

**Data and Code Availability:** All code, deduplicated splits, audit scripts, run artefacts and a reproducible end-to-end notebook are available at `https://github.com/ibharathikannan/noncoding-genome-llm`. External datasets are retrieved and integrity-checked by `research/scripts/fetch_external_datasets.py`.

---

## References

[1] A. Elangovan, J. He, and K. Verspoor, "Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation," in *Proc. 16th Conf. European Chapter of the ACL (EACL)*, pp. 1325–1335, 2021.

[2] J. E. Moore, H. E. Pratt, M. J. Purcaro, and Z. Weng, "A curated benchmark of enhancer-gene interactions for evaluating enhancer-target gene prediction methods," *Genome Biology*, vol. 21, no. 17, 2020. https://doi.org/10.1186/s13059-019-1924-8

[3] R. Geirhos *et al.*, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, no. 11, pp. 665–673, 2020. https://doi.org/10.1038/s42256-020-00257-z

[4] I. E. Tampu, A. Eklund, and N. Haj-Hosseini, "Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images," *Scientific Data*, vol. 9, p. 583, 2022. https://doi.org/10.1038/s41597-022-01618-6

[5] B. Liu, L. Fang, R. Long, X. Lan, and K.-C. Chou, "iEnhancer-2L: a two-layer predictor for identifying enhancers and their strength by pseudo k-tuple nucleotide composition," *Bioinformatics*, vol. 32, no. 3, pp. 362–369, 2016. https://doi.org/10.1093/bioinformatics/btv604

[6] B. Liu, K. Li, D.-S. Huang, and K.-C. Chou, "iEnhancer-EL: identifying enhancers and their strength with ensemble learning approach," *Bioinformatics*, vol. 34, no. 22, pp. 3835–3842, 2018. https://doi.org/10.1093/bioinformatics/bty458

[7] K. K. Tan, N. Q. K. Le, H.-Y. Yeh, and M. C. H. Chua, "Ensemble of Deep Recurrent Neural Networks for Identifying Enhancers via Dinucleotide Physicochemical Properties," *Cells*, vol. 8, no. 7, p. 767, 2019. https://doi.org/10.3390/cells8070767

[8] Q. H. Nguyen, T.-H. Nguyen-Vo, N. Q. K. Le, T. T. T. Do, S. Rahardja, and B. P. Nguyen, "iEnhancer-ECNN: identifying enhancers and their strength using ensembles of convolutional neural networks," *BMC Genomics*, vol. 20, suppl. 9, p. 951, 2019. https://doi.org/10.1186/s12864-019-6336-3

[9] J. Li, Z. Wu, W. Lin, J. Luo, J. Zhang, Q. Chen, and J. Chen, "iEnhancer-ELM: improve enhancer identification by extracting position-related multiscale contextual information based on enhancer language models," *Bioinformatics Advances*, vol. 3, no. 1, vbad043, 2023. https://doi.org/10.1093/bioadv/vbad043

[10] W. Li and A. Godzik, "Cd-hit: a fast program for clustering and comparing large sets of protein or nucleotide sequences," *Bioinformatics*, vol. 22, pp. 1658–1659, 2006.

[11] H. Dalla-Torre *et al.*, "Nucleotide Transformer: building and evaluating robust foundation models for human genomics," *Nature Methods*, vol. 22, pp. 287–297, 2025. https://doi.org/10.1038/s41592-024-02523-z (Model: `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`).

[12] Z. Zheng, N. Q. K. Le, and M. C. H. Chua, "MaskDNA-PGD: An innovative deep learning model for detecting DNA methylation by integrating mask sequences and adversarial PGD training as a data augmentation method," *Chemometrics and Intelligent Laboratory Systems*, vol. 232, p. 104715, 2023. https://doi.org/10.1016/j.chemolab.2022.104715 (evaluated on the `iDNA-MS` benchmarks of H. Lv *et al.*, *iScience*, vol. 23, no. 4, 100991, 2020).

[13] M. Yang, L. Huang, H. Huang, H. Tang, N. Zhang, H. Yang, J. Wu, and F. Mu, "Integrating convolution and self-attention improves language model of human genome for interpreting non-coding regions at base-resolution," *Nucleic Acids Research*, vol. 50, no. 14, e81, 2022. https://doi.org/10.1093/nar/gkac326
