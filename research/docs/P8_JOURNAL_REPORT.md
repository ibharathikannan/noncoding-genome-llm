# Composition Shortcuts and Verbatim Train–Test Leakage in the iEnhancer-2L Benchmark: A Capacity-Graded Audit from One Parameter to a Foundation Model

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

Benchmark datasets govern which methods the sequence-biology literature rewards. We audit two widely reused DNA benchmarks (the `iEnhancer-2L` enhancer set and three `iDNA-MS` methylation sets) using a deliberately simple protocol: a 67-parameter composition-only logistic regression, a 0.26M-parameter one-dimensional convolutional network, a 0.91M-parameter reimplementation of the LOGO genomic language model, and a 53.5M-parameter whole-genome foundation model, all evaluated on identical folds across five random seeds with paired non-parametric tests. Two defects emerge in the enhancer benchmark. First, a one-parameter GC-content threshold reaches 0.8148 AUROC on Layer 1, exceeding the 0.7704 reported by a published convolutional–recurrent ensemble on the same independent test set: the task is largely solvable from nucleotide composition alone. Second, 100 of the 100 strong enhancers in the independent test set occur verbatim in the training set, representing 25% of the Layer 1 test set and 50% of Layer 2. We reproduce this from a second, independently maintained public redistribution of the benchmark, and show by an 8-mer Jaccard sweep that the contamination is confined to exact duplicates (maximum similarity 0.4296 among non-duplicate test sequences). Quantifying the consequence by retraining on deduplicated versus unmodified training sets, we find the defect is not cosmetic and is strongly capacity-dependent: the 67-parameter model shifts by +0.0033 AUROC on Layer 1, whereas the convolutional network inflates by +0.0385 on Layer 1 and +0.2654 on Layer 2 (five seeds, 5/5, p = 0.031). In both layers, the leakage reverses the apparent ranking of architectures. We further map where small-corpus pretraining helps and where it does not, reporting negative transfer at every label budget on two of three methylation tasks and no measurable benefit on the third. We release deduplicated splits, the audit scripts, and a reproducible notebook.

**Keywords:** benchmark integrity, data leakage, enhancer prediction, genomic language models, DNA methylation

---

## 1. Introduction

Non-coding regulatory elements such as promoters and enhancers govern cell-type-specific gene transcription across the human genome [1], [2]. Deep learning has become the standard approach for modelling these elements directly from raw DNA sequence, progressing from early convolutional motif detectors such as DeepBind [3] and DeepSEA [4] to long-range attention architectures such as Enformer [5]. Following the success of self-attention [6] and masked language modelling [7] in natural language processing, several pretrained genomic language models (including DNABERT [8], DNABERT-2 [9], HyenaDNA [10], Nucleotide Transformer [11], and lightweight ALBERT-style models such as LOGO [12]) have been proposed to learn reusable sequence representations from unlabelled reference genomes.

Despite this architectural diversity, regulatory genomics methods are evaluated on a comparatively small collection of shared benchmark suites [13], [14]. When a single benchmark is reused across dozens of studies, its construction choices propagate silently into every published comparison, and methodological flaws are amplified rather than averaged away [15], [16], [17], [18]. Two classes of benchmark defect are especially consequential for model selection [15], [19]. A *shortcut* arises when a low-level statistical property of the input suffices to solve the task, so that reported gains reflect sensitivity to that confounding feature rather than to the biological mechanism the benchmark claims to probe [16], [19]. *Data leakage* arises when information from the evaluation partition enters training or preprocessing, allowing memorisation to masquerade as out-of-sample generalisation [15], [17], [20].

The `iEnhancer-2L` dataset [21] is among the most widely reused benchmarks in sequence-based enhancer prediction. Introduced with a two-layer pseudo-*k*-tuple nucleotide composition predictor, it comprises 2,968 training sequences of 200 bp (742 strong enhancers, 742 weak enhancers, and 1,484 non-enhancers) derived from ChromHMM chromatin-state annotations across nine human cell lines [21], [22]. An accompanying 400-sequence independent evaluation set (100 strong, 100 weak, 200 non-enhancers) was subsequently released with `iEnhancer-EL` [23] and has since served as the common yardstick for an extensive line of successor methods, spanning convolutional networks [24], word-embedding classifiers [25], convolutional–recurrent ensembles [26], [27], gradient-boosted feature models [28], deep residual architectures [29], and pretrained transformer models [30], [31]. The originating study reported redundancy filtering with CD-HIT [32] at an 80% sequence-identity threshold, explicitly noting that 75% is the strictest threshold the software supports for DNA [21]. Similarly, multi-species DNA methylation benchmarks compiled in `iDNA-MS` [33] have become standard testbeds for language-model and adversarial methylation predictors [34], [35]. Short, site-centred biological sequence windows of this kind are often modelled with compact hybrid architectures rather than large pretrained encoders, such as convolutional networks combined with graph-derived sequence features [36], bidirectional recurrent networks [37], and convolutional networks augmented with channel attention and gated recurrent units [38], which motivates the compact-model rungs of our ladder.

Prior audits in adjacent areas have shown that subtle split defects severely distort empirical conclusions [15], [16]. In enhancer–gene interaction prediction, a curated benchmark revealed that flanking-sequence padding increased train–test overlap and that randomised cross-validation systematically overfit models sharing overlapping genomic windows [18]; parallel reviews across biomedical imaging and computational biology document how preprocessing before splitting or unchecked sequence homology inflates reported accuracy [16], [20]. Yet despite more than a decade of reuse, we are not aware of an equivalent train–test leakage audit of the `iEnhancer-2L` benchmark splits, nor of a controlled comparison placing a one-parameter nucleotide-composition baseline alongside modern deep architectures on the same independent test set.

This work makes four contributions.

1. We quantify a composition shortcut in `iEnhancer-2L`. A single-parameter GC-content model attains 0.8148 AUROC on Layer 1, matching the 0.8173 reported for an ensemble method [23] and exceeding the 0.7704 of a published convolutional–recurrent ensemble [26], while a 53.5M-parameter whole-genome foundation model [11] reaches only 0.8181.
2. We document verbatim train–test leakage: all 100 strong enhancers in the independent set occur exactly in the training set. We reproduce this from an independently maintained public redistribution, and show the contamination comprises exact duplicates only.
3. We quantify the consequence under a controlled deduplication protocol and show the effect is capacity-dependent and large enough to invert architecture rankings in both directions.
4. We map the boundary of small-corpus pretraining, including negative transfer on two of three methylation tasks and a null result on the third, as a control demonstrating that the audit protocol detects absence of effect as readily as presence.

Throughout, our emphasis is on measurement protocol rather than on proposing a new predictor. The models serve as instruments of differing capacity; the object of study is the benchmark.

---

## 2. Research Methodology

Figure 1 summarises the end-to-end audit and evaluation pipeline, from benchmark ingestion and integrity verification through the four-rung capacity-graded model ladder to paired statistical testing.

![fig](figures/fig0_methodology_workflow.png)

**Figure 1:** End-to-end benchmark integrity audit and capacity-graded evaluation pipeline across enhancer, methylation, and composition-matched promoter tasks.

### 2.1 Datasets

Five benchmarks were used. The enhancer benchmark `iEnhancer-2L` [21], [23] provides Layer 1 (enhancer versus non-enhancer; 2,968 train, 400 test) and Layer 2 (strong versus weak enhancer; 1,484 train, 200 test), with all sequences 200 bp over the alphabet {A, C, G, T}. Three DNA methylation benchmarks were taken from the `iDNA-MS` collection [33], also evaluated by `MaskDNA-PGD` [35]: 5hmC in *H. sapiens* (2,344 train / 2,344 test), 6mA in *H. sapiens* (18,336 / 18,334), and 4mC in *S. cerevisiae* (1,980 / 1,978), each 41 nt and centred on the candidate modification site. A promoter benchmark was constructed from human chromosome 22 (hg19) using experimentally validated transcription start sites from EPDnew [39], used for pretraining-stage and readout evaluation.

All external datasets are downloaded and integrity-checked by a single script, which verifies sequence counts, lengths, alphabet, and class balance against a stored manifest, and cross-checks the enhancer training positives against the official redistribution of a prior study [26].

### 2.2 Negative-control design for the promoter benchmark

A composition-matched negative set is required before any architectural claim can be made [16]. Following the *k*-let–preserving shuffling principle [40], we generate each negative as a 3-mer–preserving shuffle (`shuf3`) of a specific positive sequence, so that trinucleotide composition is identical by construction and an order-blind composition model must score exactly chance.

This construction introduces a subtlety that must be handled explicitly. Because each negative is *derived from* a particular positive, the two sequences are statistically coupled. If a derived pair is split across cross-validation folds, a composition-only model trained on one member is systematically *wrong* on the other, producing an AUROC far below chance rather than at chance. We measure this directly: under ungrouped ten-fold cross-validation the 67-parameter composition model scores 0.2372 AUROC, while assigning each derived pair to a single fold restores exactly 0.5000 on identical data and folds. All promoter results below use pair-grouped folds.

### 2.3 Models

Four model families of deliberately differing capacity were evaluated as graded measurement instruments.

**Composition baselines.** For a DNA sequence *s* of length *L*, we compute the scalar GC fraction and the CpG observed-to-expected ratio as:

$$ GC(s) = (n<sub>G</sub> + n<sub>C</sub>) / L, // CpG<sub>O/E</sub>(s) = (n<sub>CG</sub> · L) / (n<sub>C</sub> · n<sub>G</sub> + ε) | (1) $$

where *n*<sub>G</sub>, *n*<sub>C</sub>, and *n*<sub>CG</sub> denote counts of G, C, and CpG dinucleotides and ε = 10<sup>−8</sup> prevents division by zero. The one-parameter baseline thresholds *GC*(*s*) directly. The 67-parameter baseline fits an L2-regularised logistic regression over *GC*(*s*), *CpG*<sub>O/E</sub>(*s*), AT-skew (*n*<sub>A</sub> − *n*<sub>T</sub>) / (*n*<sub>A</sub> + *n*<sub>T</sub> + ε), and all 64 standardised trinucleotide frequencies. We refer to it throughout by its 67 fitted coefficients; counting the intercept, the stored artefacts report 68 parameters. Because these features encode only *what* bases are present and nothing about their spatial order, they provide a direct estimate of each task's compositional ceiling.

**One-dimensional convolutional network.** A scratch-trained 1D CNN with 263,937 parameters (embedding dimension 128, 128 convolutional filters), plus a width-matched variant with 1,173,473 parameters (embedding dimension 256, 296 filters) used where parameter-matched comparison against the transformer is required.

**Compact LOGO encoder.** A PyTorch reimplementation of the ALBERT-style [41] encoder of LOGO [12]: two hidden layers with cross-layer weight sharing, factorised embedding of size 128, hidden size 256, eight attention heads, and non-overlapping 3-mer tokenisation. Parameter counts were verified against the published supplementary table. Stage-1 masked-language-model pretraining used chromosome 22 alone (approximately 1.6% of the human genome), reaching an evaluation masked-token accuracy of 0.1540 against the 0.894 reported for whole-genome pretraining [12]. This gap is a deliberate, documented constraint of consumer hardware and is treated throughout as a property of the instrument rather than a performance claim.

Two readout heads were compared on top of the final token representation matrix **H** ∈ ℝ<sup>T × d</sup>: a linear classifier on the `[CLS]` token (905,729 parameters) and a pooled linear classifier (906,241 parameters, an increase of 0.06%) defined as:

$$ **z** = [ **h**<sub>CLS</sub> ⊕ mean(**H**) ⊕ max(**H**) ],    ŷ = σ(**w**<sup>⊤</sup>**z** + *b*) | (2) $$

where ⊕ denotes vector concatenation, mean(·) and max(·) operate across non-padding token positions, and σ(·) is the logistic sigmoid.

**Whole-genome foundation model.** Nucleotide Transformer v2 50M multi-species [11] (53,534,914 parameters with the `[CLS]` head, 6-mer tokenisation; checkpoint `InstaDeepAI/` `nucleotide-transformer-v2-50m-multi-species`), fine-tuned under both `[CLS]` and pooled readout heads.

### 2.4 Leakage audit protocol

Exact train–test overlap was computed as the set intersection *S*<sub>train</sub> ∩ *S*<sub>test</sub> of sequence strings. To test whether contamination extended beyond verbatim duplicates into a band of near-duplicates, every non-duplicate test sequence *s*<sub>i</sub> ∈ *S*<sub>test</sub> was compared against every training sequence *s*<sub>j</sub> ∈ *S*<sub>train</sub> by 8-mer Jaccard similarity:

$$ J<sub>8</sub>(s<sub>i</sub>, s<sub>j</sub>) = |K<sub>8</sub>(s<sub>i</sub>) ∩ K<sub>8</sub>(s<sub>j</sub>)| / |K<sub>8</sub>(s<sub>i</sub>) ∪ K<sub>8</sub>(s<sub>j</sub>)| | (3) $$

where *K*<sub>8</sub>(*s*) is the set of distinct 8-mers in *s*, recording max<sub>j</sub> *J*<sub>8</sub>(*s*<sub>i</sub>, *s*<sub>j</sub>) for each test sequence. The same script (`research/scripts/audit_leakage.py`) recomputes the overlap from an independently maintained public redistribution of the benchmark, so that both the exact-match count and the near-duplicate sweep are reproducible from a single command.

To quantify the empirical consequence of verbatim leakage, every model arm was trained twice under otherwise identical hyperparameters, seeds, and early-stopping rules: once on the unmodified published training set, and once on the deduplicated training set *S*<sub>train</sub> \ *S*<sub>test</sub>. Because the evaluation set *S*<sub>test</sub> is held strictly fixed, the paired difference Δ = AUROC<sub>raw</sub> − AUROC<sub>dedup</sub> isolates the inflation attributable to contaminated training examples.

### 2.5 Evaluation protocol and experimental setup

All experiments were executed on a single workstation equipped with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM) running Python 3.14.6, PyTorch 2.13.0+cu130 (CUDA 13.0), and Hugging Face `transformers` 4.49.0. Every arm within a comparison is evaluated on identical fold assignments, differing only in the factor under test. Promoter experiments use ten-fold pair-grouped nested cross-validation with an inner validation split for per-fold learning-rate selection and early stopping. External benchmarks use the published train/test split, repeated across five random seeds (42–46; three seeds 42–44 for the 53.5M foundation model), at label budgets of 100, 250, 500, and the full training set.

We report threshold-free discrimination via the Area Under the Receiver Operating Characteristic curve (AUROC) and thresholded balance via the Matthews Correlation Coefficient (MCC), which remains informative under class skew and single-class collapse [42]:

$$ AUROC = (1 / (N<sub>+</sub> N<sub>−</sub>)) ∑<sub>i∈P</sub> ∑<sub>j∈N</sub> // [ 𝟙(ŷ<sub>i</sub> > ŷ<sub>j</sub>) + ½ 𝟙(ŷ<sub>i</sub> = ŷ<sub>j</sub>) ] | (4) $$

$$ MCC = (TP·TN − FP·FN) // / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)) | (5) $$

where *P* and *N* are positive and negative evaluation sets of sizes *N*<sub>+</sub> and *N*<sub>−</sub>, and *TP*, *TN*, *FP*, *FN* are confusion-matrix counts at threshold 0.5. Every AUROC reported below is computed by Eq. (4) and every MCC by Eq. (5).

Three additional protocol rules govern inference:

**Pairing and exact non-parametric testing.** Because each seed fixes the exact fold or subsample assignment, arms are paired within seed. Given *n* = 3 to 5 repeats, parametric *t*-tests rely on unverifiable normality assumptions; we therefore report the win count *k* / *n* alongside the exact one-sided sign-test *p*-value:

$$ p = 2<sup>−n</sup> ∑<sub>i=k</sub><sup>n</sup> C(n, i) | (6) $$

treating *p* = 0.031 (the minimum attainable at *n* = 5) as a descriptive summary rather than a strong significance claim.

**Degenerate-fold accounting.** Any fold in which a model collapses to near-constant single-class predictions (yielding undefined or zero MCC) is counted explicitly alongside every mean rather than silently averaged in.

**GPU non-determinism.** Fixing random seeds does *not* make GPU attention runs bit-reproducible: `scaled_dot_product_attention` accumulates non-deterministically in its backward pass, and per-fold learning-rate selection compounds the drift. We verified this directly: two runs of an identical configuration with identical seeds and folds scored 0.6873 and 0.6673 AUROC, a spread comparable to many published deltas. Every comparison is therefore repeated across seeds and reported with its spread.

---

## 3. Results and Discussion

### 3.1 A one-parameter model is competitive with published deep architectures

Table 1 places composition-only baselines beside published results on the same 400-sequence `iEnhancer-2L` Layer 1 independent test set.

**Table 1:** Composition baselines and our own arms on the `iEnhancer-2L` Layer 1 independent test set (AUROC). Published rows are as reported by their authors, on the unmodified split; ours were trained on the deduplicated split, so the comparison is conservative towards our own arms.

| Model | Parameters | Split | AUROC |
|---|---:|---|---:|
| GC content, threshold | 1 | ours, untrained | 0.8148 |
| Composition logistic regression | 67 | ours, dedup. | 0.8133 |
| `iEnhancer-EL` [23] | — | published | 0.8173 |
| Conv.–recurrent ensemble [26] | — | published | 0.7704 |
| Nucleotide Transformer v2 50M [11] | 53,534,914 | ours, dedup. | 0.8181 |
| LOGO, pooled linear head | 906,241 | ours, dedup. | 0.8151 |

A single scalar, GC fraction from Eq. (1), separates enhancers from non-enhancers on this benchmark about as well as every method in the table. The spread across the entire column is 0.0477 AUROC, spanning seven orders of magnitude in parameter count from a one-parameter threshold to a 53.5M-parameter foundation model. We do not read this as evidence that deep architectures are poorly constructed; we read it as evidence that *Layer 1 of this benchmark does not require sequence-order information to solve*, and therefore cannot discriminate between methods on the basis of their ability to model positional syntax.

The same compositional signal is weaker but still substantial on Layer 2 (strong versus weak enhancers), where GC alone reaches 0.6231 and the 67-parameter model reaches 0.6715 on the deduplicated split and 0.6903 on the published one.

By contrast, the three `iDNA-MS` methylation benchmarks [33] are genuinely positional. On each task, our best neural arm exceeds the 67-parameter composition ceiling by +0.1447 to +0.1655 AUROC, and the published `MaskDNA-PGD` results [35] exceed it by +0.153 to +0.185. These tasks therefore *do* reward order-sensitive modelling and serve as a positive control demonstrating that the composition audit is not trivially pessimistic across all genomic datasets.

### 3.2 All 100 strong test enhancers occur verbatim in the training set

Set intersection between the published training and independent test sequences yields 100 exact matches in Layer 1 and 100 in Layer 2. Every duplicate is a strong enhancer (positive class): zero non-enhancers and zero weak enhancers are duplicated. Because the Layer 1 test set contains 400 sequences and Layer 2 contains 200, the contaminated fractions are 25% and 50% respectively, and in Layer 2 the duplicated class is precisely the entire positive class.

Three properties of this contamination matter for interpretation.

**It is reproducible across redistributions.** The identical 100/100 overlap is recomputed from the `iEnhancer-ELM` redistribution [31], which is maintained independently of the copy used here, and the training positives of a third public copy, the deployment repository of a prior published study [26], are identical to ours as sets. The defect is therefore a property of the community-standard split rather than of any single download.

**It consists of exact duplicates only.** Across the 300 non-duplicate Layer 1 test sequences the largest 8-mer Jaccard similarity (Eq. 3) against any training sequence is 0.4296, and across the 100 non-duplicate Layer 2 sequences it is 0.1656; no sequence in either layer reaches 0.50. There is no graded band of near-duplicates, ruling out the alternative reading that the benchmark is merely broadly homologous.

**The source does not document the scope of its redundancy filtering.** The originating work states that CD-HIT [32] was applied at an 80% cutoff "to get rid of redundancy and avoid bias", noting that 75% is the strictest threshold the tool permits for DNA [21]. The text does not state whether filtering was applied within each class subset or across the training and later independent evaluation partitions [23]. The empirical result above indicates that, whatever its scope, exact matches across the train–test boundary were not removed.

### 3.3 The leakage is capacity-dependent and reverses model rankings

Table 2 and Figure 2 report each arm trained on the unmodified versus deduplicated training set with the evaluation set held fixed.

**Table 2:** Effect of removing the 100 duplicated training sequences. Mean ± standard deviation of independent-test AUROC over five seeds (42–46); Δ is unmodified minus deduplicated; Wins counts seeds in which the unmodified split scored higher. The two composition rows are deterministic.

| Benchmark | Model | Params | Dedup. | Unmodified | Δ AUROC | Wins |
|---|---|---:|---:|---:|---:|---:|
| Layer 1 (25% leaked) | GC threshold | 1 | 0.8148 ± 0.0000 | 0.8148 ± 0.0000 | +0.0000 | — |
| | Composition LR | 67 | 0.8133 ± 0.0000 | 0.8166 ± 0.0000 | +0.0033 | 5/5 |
| | LOGO, `[CLS]` | 905,729 | 0.8123 ± 0.0049 | 0.8194 ± 0.0044 | +0.0072 | 4/5 |
| | LOGO, pooled | 906,241 | 0.8151 ± 0.0037 | 0.8235 ± 0.0023 | +0.0083 | 5/5 |
| | LOGO scratch | 906,241 | 0.8109 ± 0.0034 | 0.8163 ± 0.0040 | +0.0054 | 5/5 |
| | **1D CNN** | **263,937** | **0.8062 ± 0.0029** | **0.8447 ± 0.0047** | **+0.0385** | **5/5** |
| Layer 2 (50% leaked) | GC threshold | 1 | 0.6231 ± 0.0000 | 0.6231 ± 0.0000 | +0.0000 | — |
| | Composition LR | 67 | 0.6715 ± 0.0000 | 0.6903 ± 0.0000 | +0.0188 | 5/5 |
| | LOGO, `[CLS]` | 905,729 | 0.6481 ± 0.0222 | 0.6497 ± 0.0256 | +0.0017 | 2/5 |
| | LOGO, pooled | 906,241 | 0.6537 ± 0.0030 | 0.6703 ± 0.0120 | +0.0166 | 5/5 |
| | LOGO scratch | 906,241 | 0.6160 ± 0.0135 | 0.6832 ± 0.0068 | +0.0672 | 5/5 |
| | **1D CNN** | **263,937** | **0.6179 ± 0.0129** | **0.8833 ± 0.0104** | **+0.2654** | **5/5** |

![fig](figures/fig1_enhancer_leakage_audit.png)

**Figure 2:** `iEnhancer-2L` leakage and composition audit. Left (Panel A): Layer 1 (25% test sequences leaked) deduplicated vs. unmodified raw AUROC across the five trained arms of Table 2, with the 1-parameter GC threshold and published results shown as reference lines. Right (Panel B): Layer 2 (50% test sequences leaked) deduplicated vs. unmodified raw AUROC, showing capacity-dependent inflation up to +0.2654 AUROC for the 1D CNN.

The inflation scales sharply with both model capacity and the leaked fraction. A 67-parameter linear model over composition features cannot memorise individual 200 bp strings and shifts by only +0.0033 AUROC on Layer 1; a convolutional network with local motif filters can, and inflates by +0.0385 AUROC (+0.0535 MCC, 5/5, *p* = 0.031). Doubling the leaked fraction from 25% to 50% raises convolutional inflation from +0.0385 to +0.2654 AUROC (+0.2236 MCC, 5/5, *p* = 0.031), which is more than a quarter of the entire AUROC scale attributable solely to memorising duplicated training examples.

The consequence for method comparison is more severe than the inflation itself, because *the leakage reverses the apparent ranking of architectures in both directions*:

- On Layer 1, the convolutional network is the *worst* arm in the table when trained on deduplicated data (0.8062, below the one-parameter GC threshold at 0.8148), yet becomes the *best* arm when trained on the published split (0.8447).
- On Layer 2, the published split makes the convolutional network appear to beat the transformer by +0.2130 AUROC (0.8833 against 0.6703, 0/5 wins for the transformer). After deduplication the ordering inverts completely: the transformer leads by +0.0358 (0.6537 against 0.6179, 5/5, *p* = 0.031).

A benchmark that reverses a 0.21 AUROC verdict once duplicates are removed cannot safely support claims about architectural superiority. Because the contaminated split is the one reused across successor studies [23], [25], [26], [27], [28], [29], [30], [31], comparative rankings derived from it should be re-evaluated on deduplicated data, with the highest-capacity architectures most affected.

### 3.4 Where small-corpus pretraining helps, and where it does not

Because the protocol above is designed to detect inflated effects, it is equally important to show that it detects absent and negative effects honestly. We therefore report the full boundary of our own small-corpus pretraining (Figures 3 and 4).

![fig](figures/fig2_promoter_architecture_ladder.png)

**Figure 3:** Promoter architecture and readout ladder on composition-matched `shuf3` negatives under ten-fold pair-grouped cross-validation, from the 67-parameter composition control at exact chance (0.5000) through readout variants to the 53.5M-parameter whole-genome foundation model.

![fig](figures/fig3_low_label_curves.png)

**Figure 4:** Label-budget curves across four external benchmarks at 100, 250, 500, and full supervision (5 seeds), with degenerate-fold points marked explicitly.

Pretraining on 1.6% of the human genome (chromosome 22, masked-token accuracy 0.1540) yields a measurable sample-efficiency gain in exactly one regime: the 100-label enhancer budget, where the pretrained model exceeds an identically shaped scratch control by +0.0485 AUROC and the convolutional baseline by +0.0378 (both 5/5, *p* = 0.031). That advantage vanishes as labelled data increases (Figure 4).

On two of the three `iDNA-MS` methylation benchmarks, the same pretraining produces *negative transfer* at every label budget relative to an architecturally identical scratch control: 6mA at −0.0381, −0.0864, −0.0626, and −0.0066 across the four budgets, and 4mC at −0.0471, −0.0314, −0.0575, and −0.0385. On these two tasks the pretrained model wins 0 or 1 of 5 seeds in every budget. The third task, 5hmC, shows no benefit rather than harm: the pretrained and scratch models are separated by at most 0.0033 AUROC at three of the four budgets, with a single adverse excursion of −0.1160 at the 250-label budget. Chromosome-22 masked-language-model statistics therefore do not transfer to 41-nt site-centred methylation contexts, and the same paired measurement machinery that surfaced the enhancer leakage surfaces this unfavourable result.

Two further architectural observations emerge from Figures 3 and 4. First, readout design transfers cleanly across model scale: replacing a `[CLS]` head with the pooled `[CLS] ⊕ mean ⊕ max` linear head of Eq. (2) adds 0.06% parameters and raises compact LOGO promoter AUROC from 0.6411 to 0.7775 (+0.1364, 5/5) while eliminating fold collapse (4/50 to 0/50); the identical head applied to the 53.5M-parameter Nucleotide Transformer v2 improves every metric across 3/3 seeds (AUROC 0.9593 to 0.9658, MCC 0.7690 to 0.7862, 0/30 collapsed), outperforming a width-matched 1.17M-parameter 1D CNN (0.9131 AUROC / 0.6500 MCC). Second, on 41-nt methylation, the compact 0.91M-parameter 3-mer model outperforms the 53.5M-parameter 6-mer foundation model (0.9464 against 0.8385 at the 500-label 5hmC budget), consistent with 6-mer tokenisation compressing a 41-nt window into roughly seven tokens. Because corpus, scale, tokenisation, and architecture vary simultaneously, we state this as an empirical observation warranting a controlled follow-up rather than an isolated causal claim. The advantage of compact models on short windows is nonetheless consistent with the prevailing design choice in adjacent site-prediction tasks, where sub-million-parameter convolutional and recurrent hybrids remain competitive [36], [37], [38].

---

## 4. Conclusion

We audited two families of widely reused DNA sequence benchmarks with a protocol built around capacity-graded controls, identical folds, paired non-parametric testing, and explicit degenerate-fold accounting. The enhancer benchmark `iEnhancer-2L` exhibits two independent defects. Its Layer 1 task is largely solvable from nucleotide composition: a single GC-content parameter reaches 0.8148 AUROC, matching an ensemble method at 0.8173, exceeding a published convolutional–recurrent ensemble at 0.7704, and falling only 0.0033 short of a 53.5M-parameter whole-genome foundation model. Separately, all 100 strong enhancers in the independent evaluation set occur verbatim in the training set (25% of the Layer 1 evaluation set and 50% of Layer 2), a contamination we reproduce from an independently maintained public redistribution and show to consist of exact duplicates alone, with no graded band of near-duplicates.

The consequence is capacity-dependent and large. Removing the duplicated training sequences moves a 67-parameter composition model by 0.0033 AUROC but a 264K-parameter convolutional network by 0.0385 on Layer 1 and 0.2654 on Layer 2. For the literature that relies on this benchmark, the contamination reverses architecture rankings in both directions: the convolutional network moves from below a one-parameter baseline to first place on Layer 1, and from apparently beating the transformer by 0.2130 AUROC to losing to it by 0.0358 on Layer 2. Comparative claims resting on the published split are therefore not safely interpretable as statements about architecture, and the distortion is largest for exactly the high-capacity models the field is most interested in.

As a control on the protocol itself, we report where our own method fails. Pretraining on 1.6% of the human genome yields a sample-efficiency gain confined to the 100-label enhancer budget, negative transfer at every label budget on two of three methylation benchmarks, and no measurable benefit on the third, all relative to an architecturally identical scratch control.

The practical recommendation is narrow and actionable: benchmark redistributions should state the scope of redundancy filtering, deduplication should be verified across the train–evaluation boundary rather than within class subsets, and every sequence benchmark should publish a composition-only baseline so that readers can see what fraction of the task does not require a deep model. We release deduplicated splits, the audit scripts, and a reproducible notebook to make both checks routine.

---

## 5. Study Limitations and Future Work

Several limitations qualify the claims above.

**Scale of the pretraining corpus.** Stage-1 pretraining used chromosome 22 alone and reached masked-token accuracy 0.1540 against the 0.894 reported for whole-genome pretraining [12]. Results involving our pretrained model therefore characterise a small-corpus regime constrained by an 8 GB consumer GPU and should not be read as evaluations of the LOGO architecture at full human-genome scale.

**Breadth of the leakage audit.** The leakage finding covers one enhancer benchmark family with two layers. The three `iDNA-MS` methylation benchmarks were audited with the same protocol and found clean (0, 1, and 0 exact duplicates), which bounds the claim but does not establish how prevalent cross-split duplication is across regulatory-genomics benchmarks more broadly.

**Attribution of the tokenisation effect.** The comparison between our 3-mer compact model and the 6-mer foundation model differs simultaneously in pretraining corpus, parameter count, tokenisation granularity, and architecture. While the 41-nt methylation gap is consistent with 6-mer over-compression, isolating the tokenisation factor requires a controlled whole-genome ablation.

**Statistical power and GPU non-determinism.** Repeats are limited to five seeds for external benchmarks and three for the foundation-model comparison, placing a descriptive floor of *p* = 0.031 on the exact sign test (Eq. 6). In addition, non-deterministic GPU attention backward passes produced a 0.02 AUROC spread between identically seeded runs, meaning individual point estimates must be read alongside their multi-seed dispersion.

**Literature priority.** Our literature search did not surface a prior published report of the 100/100 `iEnhancer-2L` strong-enhancer overlap, but web indexing does not exhaustively cover supplementary material; a systematic citation-level check should precede any formal priority claim.

**Future work.** Three concrete follow-ups directly address these limitations. First, re-benchmarking the major `iEnhancer-2L` successor architectures [25], [26], [27], [28], [29], [30], [31] on our deduplicated splits will determine how broadly published leaderboards invert once memorisation is removed. Second, running a controlled tokenisation ablation comparing 1-mer, 3-mer, and 6-mer models trained on the same whole-genome corpus at matched parameter counts will isolate whether short-window methylation tasks fundamentally favour finer tokenisation. Third, extending the automated composition-ceiling and cross-split Jaccard audit to newer multi-task genomic benchmark suites [13], [14] will help establish standardised benchmark-integrity cards prior to community adoption.

---

## Declarations

**CRediT Authorship Contribution Statement:** **Bharathikannan Ilanchezhiyan:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Visualization. **Matthew Chin Heng Chua:** Supervision, Project administration, Writing – review & editing. **Nguyen Quoc Khanh Le:** Supervision, Methodology, Writing – review & editing.

**Acknowledgements:** This work was conducted as part of the Master of Technology (Artificial Intelligence Systems) Practice Module at the Institute of Systems Science, National University of Singapore.

**Funding Source:** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors. All experiments were carried out on the authors' own consumer hardware.

**Competing Interests:** The authors declare no competing interests. The audited community benchmark [21], [23] has been used in prior work co-authored by M.C.H.C. and N.Q.K.L. [26]; the analysis reported here reflects an independent audit of the shared split.

**Human and Animal Related Study:** Not applicable. This study used only publicly available, previously published, de-identified DNA sequence datasets and the human reference genome. No new human or animal subjects were involved.

**Ethical Approval:** Not required; no human or animal subjects were involved.

**Informed Consent:** Not applicable.

**Data and Code Availability:** All code, deduplicated splits, audit scripts, run artefacts, and a reproducible end-to-end notebook are available at `https://github.com/ibharathikannan/noncoding-genome-llm`. External datasets are retrieved and integrity-checked by `fetch_external_datasets.py`; the leakage and near-duplicate audit of Section 3.2 is reproduced by `audit_leakage.py`, both under `research/scripts/`.

---

## References

[1] ENCODE Project Consortium, "An integrated encyclopedia of DNA elements in the human genome," *Nature*, vol. 489, no. 7414, pp. 57–74, 2012. https://doi.org/10.1038/nature11247

[2] L. A. Pennacchio, W. Bickmore, A. Dean, M. A. Nobrega, and G. Bejerano, "Enhancers: five essential questions," *Nature Reviews Genetics*, vol. 14, no. 4, pp. 288–295, 2013. https://doi.org/10.1038/nrg3458

[3] B. Alipanahi, A. Delong, M. T. Weirauch, and B. J. Frey, "Predicting the sequence specificities of DNA- and RNA-binding proteins by deep learning," *Nature Biotechnology*, vol. 33, no. 8, pp. 831–838, 2015. https://doi.org/10.1038/nbt.3300

[4] J. Zhou and O. G. Troyanskaya, "Predicting effects of noncoding variants with deep learning-based sequence model," *Nature Methods*, vol. 12, no. 10, pp. 931–934, 2015. https://doi.org/10.1038/nmeth.3547

[5] Ž. Avsec *et al.*, "Effective gene expression prediction from sequence by integrating long-range interactions," *Nature Methods*, vol. 18, no. 10, pp. 1196–1203, 2021. https://doi.org/10.1038/s41592-021-01252-x

[6] A. Vaswani *et al.*, "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 5998–6008, 2017.

[7] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. Conf. North American Chapter of the ACL (NAACL-HLT)*, pp. 4171–4186, 2019.

[8] Y. Ji, Z. Zhou, H. Liu, and R. V. Davuluri, "DNABERT: pre-trained Bidirectional Encoder Representations from Transformers model for DNA-language in genome," *Bioinformatics*, vol. 37, no. 15, pp. 2112–2120, 2021. https://doi.org/10.1093/bioinformatics/btab083

[9] Z. Zhou, Y. Ji, W. Li, P. Dutta, R. V. Davuluri, and H. Liu, "DNABERT-2: Efficient foundation model and benchmark for multi-species genomes," in *Proc. 12th Int. Conf. on Learning Representations (ICLR)*, 2024. https://doi.org/10.48550/arXiv.2306.15006

[10] E. Nguyen *et al.*, "HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[11] H. Dalla-Torre *et al.*, "Nucleotide Transformer: building and evaluating robust foundation models for human genomics," *Nature Methods*, vol. 22, pp. 287–297, 2025. https://doi.org/10.1038/s41592-024-02523-z

[12] M. Yang, L. Huang, H. Huang, H. Tang, N. Zhang, H. Yang, J. Wu, and F. Mu, "Integrating convolution and self-attention improves language model of human genome for interpreting non-coding regions at base-resolution," *Nucleic Acids Research*, vol. 50, no. 14, e81, 2022. https://doi.org/10.1093/nar/gkac326

[13] K. Grešová, V. Martinek, D. Čechák, P. Šimeček, and P. Alexiou, "Genomic benchmarks: a collection of datasets for genomic sequence classification," *BMC Genomic Data*, vol. 24, no. 1, p. 25, 2023. https://doi.org/10.1186/s12863-023-01123-8

[14] F. I. Marin, F. Teufel, M. Horlacher, D. Madsen, D. Pultz, O. Winther, and W. Boomsma, "BEND: Benchmarking DNA language models on biologically meaningful tasks," in *Proc. 12th Int. Conf. on Learning Representations (ICLR)*, 2024.

[15] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 100804, 2023. https://doi.org/10.1016/j.patter.2023.100804

[16] S. Whalen, J. Schreiber, W. S. Noble, and K. S. Pollard, "Navigating the pitfalls of applying machine learning in genomics," *Nature Reviews Genetics*, vol. 23, no. 3, pp. 169–181, 2022. https://doi.org/10.1038/s41576-021-00434-9

[17] A. Elangovan, J. He, and K. Verspoor, "Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation," in *Proc. 16th Conf. European Chapter of the ACL (EACL)*, pp. 1325–1335, 2021.

[18] J. E. Moore, H. E. Pratt, M. J. Purcaro, and Z. Weng, "A curated benchmark of enhancer-gene interactions for evaluating enhancer-target gene prediction methods," *Genome Biology*, vol. 21, p. 17, 2020. https://doi.org/10.1186/s13059-019-1924-8

[19] R. Geirhos *et al.*, "Shortcut learning in deep neural networks," *Nature Machine Intelligence*, vol. 2, no. 11, pp. 665–673, 2020. https://doi.org/10.1038/s42256-020-00257-z

[20] I. E. Tampu, A. Eklund, and N. Haj-Hosseini, "Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images," *Scientific Data*, vol. 9, p. 583, 2022. https://doi.org/10.1038/s41597-022-01618-6

[21] B. Liu, L. Fang, R. Long, X. Lan, and K.-C. Chou, "iEnhancer-2L: a two-layer predictor for identifying enhancers and their strength by pseudo k-tuple nucleotide composition," *Bioinformatics*, vol. 32, no. 3, pp. 362–369, 2016. https://doi.org/10.1093/bioinformatics/btv604

[22] J. Ernst and M. Kellis, "ChromHMM: automating chromatin-state discovery and characterization," *Nature Methods*, vol. 9, no. 3, pp. 215–216, 2012. https://doi.org/10.1038/nmeth.1906

[23] B. Liu, K. Li, D.-S. Huang, and K.-C. Chou, "iEnhancer-EL: identifying enhancers and their strength with ensemble learning approach," *Bioinformatics*, vol. 34, no. 22, pp. 3835–3842, 2018. https://doi.org/10.1093/bioinformatics/bty458

[24] X. Min, W. Zeng, S. Chen, N. Chen, T. Chen, and R. Jiang, "Predicting enhancers with deep convolutional neural networks," *BMC Bioinformatics*, vol. 18, suppl. 13, p. 478, 2017. https://doi.org/10.1186/s12859-017-1870-z

[25] N. Q. K. Le, E. K. Y. Yapp, N. T. Ho, N. Nagasundaram, Y. Y. Ou, and H.-Y. Yeh, "iEnhancer-5Step: Identifying enhancers using hidden information of DNA sequences via Chou's 5-step rule and word embedding," *Analytical Biochemistry*, vol. 571, pp. 53–61, 2019. https://doi.org/10.1016/j.ab.2019.02.017

[26] K. K. Tan, N. Q. K. Le, H.-Y. Yeh, and M. C. H. Chua, "Ensemble of Deep Recurrent Neural Networks for Identifying Enhancers via Dinucleotide Physicochemical Properties," *Cells*, vol. 8, no. 7, p. 767, 2019. https://doi.org/10.3390/cells8070767

[27] Q. H. Nguyen, T.-H. Nguyen-Vo, N. Q. K. Le, T. T. T. Do, S. Rahardja, and B. P. Nguyen, "iEnhancer-ECNN: identifying enhancers and their strength using ensembles of convolutional neural networks," *BMC Genomics*, vol. 20, suppl. 9, p. 951, 2019. https://doi.org/10.1186/s12864-019-6336-3

[28] L. Cai, X. Ren, X. Fu, L. Peng, M. Gao, and X. Zeng, "iEnhancer-XG: interpretable sequence-based enhancers and their strength predictor," *Bioinformatics*, vol. 37, no. 8, pp. 1060–1067, 2021. https://doi.org/10.1093/bioinformatics/btaa914

[29] H. Yang, S. Wang, X. Xia, Y. Zhang, and C. Li, "iEnhancer-RD: Identification of enhancers and their strength using RKPK features and deep neural networks," *Analytical Biochemistry*, vol. 630, 114318, 2021. https://doi.org/10.1016/j.ab.2021.114318

[30] N. Q. K. Le, Q. T. Ho, T. T. D. Nguyen, and Y. Y. Ou, "A transformer architecture based on BERT and 2D convolutional neural network to identify DNA enhancers from sequence information," *Briefings in Bioinformatics*, vol. 22, no. 5, bbab005, 2021. https://doi.org/10.1093/bib/bbab005

[31] J. Li, Z. Wu, W. Lin, J. Luo, J. Zhang, Q. Chen, and J. Chen, "iEnhancer-ELM: improve enhancer identification by extracting position-related multiscale contextual information based on enhancer language models," *Bioinformatics Advances*, vol. 3, no. 1, vbad043, 2023. https://doi.org/10.1093/bioadv/vbad043

[32] W. Li and A. Godzik, "Cd-hit: a fast program for clustering and comparing large sets of protein or nucleotide sequences," *Bioinformatics*, vol. 22, no. 13, pp. 1658–1659, 2006. https://doi.org/10.1093/bioinformatics/btl158

[33] H. Lv, F.-Y. Dao, D. Zhang, Z.-X. Guan, H. Yang, W. Su, M.-L. Liu, H. Ding, W. Chen, and H. Lin, "iDNA-MS: An integrated computational tool for detecting DNA modification sites in multiple genomes," *iScience*, vol. 23, no. 4, 100991, 2020. https://doi.org/10.1016/j.isci.2020.100991

[34] J. Jin, Y. Yu, R. Wang, X. Zeng, C. Pang, Y. Jiang, Z. Li, Y. Dai, R. Su, Q. Zou, K. Nakai, and L. Wei, "iDNA-ABF: multi-scale deep biological language learning model for the interpretable prediction of DNA methylations," *Genome Biology*, vol. 23, p. 219, 2022. https://doi.org/10.1186/s13059-022-02780-1

[35] Z. Zheng, N. Q. K. Le, and M. C. H. Chua, "MaskDNA-PGD: An innovative deep learning model for detecting DNA methylation by integrating mask sequences and adversarial PGD training as a data augmentation method," *Chemometrics and Intelligent Laboratory Systems*, vol. 232, 104715, 2023. https://doi.org/10.1016/j.chemolab.2022.104715

[36] J. N. Sua, S. Y. Lim, M. H. Yulius, X. Su, E. K. Y. Yapp, N. Q. K. Le, H.-Y. Yeh, and M. C. H. Chua, "Incorporating convolutional neural networks and sequence graph transform for identifying multilabel protein Lysine PTM sites," *Chemometrics and Intelligent Laboratory Systems*, vol. 206, 104171, 2020. https://doi.org/10.1016/j.chemolab.2020.104171

[37] S. S. Tng, N. Q. K. Le, H.-Y. Yeh, and M. C. H. Chua, "Improved prediction model of protein lysine crotonylation sites using bidirectional recurrent neural networks," *Journal of Proteome Research*, vol. 21, no. 1, pp. 265–273, 2022. https://doi.org/10.1021/acs.jproteome.1c00848

[38] Z. Zhao, J. Gui, A. Yao, N. Q. K. Le, and M. C. H. Chua, "Improved prediction model of protein and peptide toxicity by integrating channel attention into a convolutional neural network and gated recurrent units," *ACS Omega*, vol. 7, no. 44, pp. 40569–40577, 2022. https://doi.org/10.1021/acsomega.2c05881

[39] R. Dreos, G. Ambrosini, R. Cavin Périer, and P. Bucher, "The Eukaryotic Promoter Database: expansion of EPDnew and new promoter analysis tools," *Nucleic Acids Research*, vol. 43, no. D1, pp. D92–D96, 2015. https://doi.org/10.1093/nar/gku1111

[40] M. Jiang, J. Anderson, J. Gillespie, and M. Mayne, "uShuffle: a useful tool for shuffling biological sequences while preserving the k-let counts," *BMC Bioinformatics*, vol. 9, p. 192, 2008. https://doi.org/10.1186/1471-2105-9-192

[41] Z. Lan, M. Chen, S. Goodman, K. Gimpel, P. Sharma, and R. Soricut, "ALBERT: A Lite BERT for self-supervised learning of language representations," in *Proc. 8th Int. Conf. on Learning Representations (ICLR)*, 2020. https://doi.org/10.48550/arXiv.1909.11942

[42] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, vol. 21, p. 6, 2020. https://doi.org/10.1186/s12864-019-6413-7
