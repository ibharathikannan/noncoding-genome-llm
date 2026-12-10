# P8, End to End: From Plain English to Research Defense

**Paper Title:** Composition Shortcuts and Verbatim Train–Test Leakage in the iEnhancer-2L Benchmark: A Capacity-Graded Audit from One Parameter to a Foundation Model
**Module Topic (P8):** Interpretation of the Non-Coding Genome using Deep Learning and a Large Language Model
**Author:** Bharathikannan Ilanchezhiyan · MTech (Artificial Intelligence Systems), Institute of Systems Science, National University of Singapore
**Supervisors:** A/Prof Matthew Chin Heng Chua (NUS) · A/Prof Nguyen Quoc Khanh Le (Taipei Medical University)
**Live Dashboard:** https://noncoding-genome-llm.azurewebsites.net
**Published Model:** https://huggingface.co/Bharathikannan/logo
**Repository:** https://github.com/ibharathikannan/noncoding-genome-llm

---

## How to read this document (Incremental Difficulty Map)

This is the single master guide underneath the journal paper, the presentation slides, the code, and the live dashboard. It is designed to be readable by **anyone** — non-technical or technical, biologist or computer scientist, beginner or examiner — by increasing depth one layer at a time:

| Level | Sections | Audience | What you will understand |
| :--- | :--- | :--- | :--- |
| **Level 0 — Big Picture** | Section 0 | Anyone (zero jargon) | The 2-minute story of what was built, what was discovered, and why it is publishable |
| **Level 1 — Foundations** | Sections 1–3 | Non-biologists & ML newcomers | How non-coding DNA works, why DNA can be treated like a language, and why the project pivoted |
| **Level 2 — System & Rigour** | Sections 4–5 | Engineers & scientists | The capacity-graded model ladder, architecture diagrams, measurement traps fixed, and the 6 core formulas explained simply |
| **Level 3 — The Evidence** | Sections 6–13 | Researchers & reviewers | All 5 empirical findings, visual plots, honest limitations, and the unresolved MLM discrepancy |
| **Level 4 — Viva & Engineering** | Sections 14–17 + Glossary | Defence & live demo | 18 tough examiner Q&As, the one-page numbers cheat sheet, codebase & Azure map, 3-minute live demo script, and full glossary |

Where a term matters, it is explained the first time it appears rather than assumed. Where a number matters, it is given alongside the baseline it should be compared against, because a number on its own is not evidence.

---

## 0. The 2-Minute Plain-English Summary (Zero Jargon)

Think of human DNA as a 3-billion-letter instruction book written in a four-letter alphabet (`A`, `C`, `G`, `T`). Only about **2%** of that book contains recipes for proteins. The other **98%** — the **non-coding genome** — contains the switches and dimmer dials (*promoters* and *enhancers*) that tell each cell which genes to turn on, when, and how strongly.

A well-known paper (**LOGO**, *Nucleic Acids Research* 2022) built a compact, ChatGPT-style language model for DNA. This project started by rebuilding LOGO faithfully in modern PyTorch on a single 8 GB laptop GPU (NVIDIA RTX 5060), deploying it in a live web dashboard on Azure, and testing whether pretraining on raw DNA actually improves predictions of gene switches.

To test that honestly, we did not just train one neural network and celebrate a high score. Instead, we built a **ladder of models** from tiny to huge — starting with a **1-number rule** (just counting the percentage of `G` and `C` letters in a DNA string), up through a 67-number statistics model, a 264K-parameter CNN, our 906K-parameter LOGO transformer, and a 53.5-million-parameter whole-genome foundation model.

When we ran this ladder on **`iEnhancer-2L`** — one of the most popular enhancer benchmarks in bioinformatics, used by dozens of published papers over the past decade — **two major flaws jumped out**:

1. **The Shortcut Flaw:** On Task 1 (enhancer vs. non-enhancer), **just counting the percentage of G and C letters (1 single number) scores 0.8148 AUROC** — beating a published deep CNN–RNN paper (`0.7704`) and essentially tying a 53.5-million-parameter foundation model (`0.8181`). You do not need a complex AI to pass that exam; counting two letters almost solves it.
2. **The Copied-Exam-Questions Flaw (Verbatim Data Leakage):** Every single one of the **100 strong enhancers in the final test set appears word-for-word inside the training set** — **25%** of Test 1 and **50%** of Test 2. We verified the exact same 100 leaked sequences across three independent public GitHub copies of the benchmark.
3. **Why It Matters — It Flips Who Wins:** When we removed those 100 leaked sequences and retrained every model fairly, the tiny 67-number model barely moved (`+0.0033`), whereas the 264K-parameter CNN collapsed by **`−0.0385` on Task 1** and **`−0.2654` on Task 2** because it had been memorising the leaked answers. Most importantly, **the leaderboard reversed**: on Task 2, the CNN looked like it crushed the transformer by **+0.2130** on the leaked data, but actually **lost** to the transformer by **−0.0358** once the duplicates were removed.
4. **Honesty Check on Our Own Method:** Using the exact same protocol, we showed that three DNA methylation benchmarks (`iDNA-MS`) are clean and genuinely require sequence order — and we reported honestly where our own small-corpus pretraining **hurt** performance (negative transfer on methylation), while a tiny readout tweak (`[CLS] ⊕ mean ⊕ max`, +0.06% parameters) consistently improved both our compact model and the 53.5M foundation model.

### Why this work is genuinely publishable

1. **Community-wide impact:** Dozens of published papers have used `iEnhancer-2L` to claim architectural superiority. Proving that 25%–50% of the test set is verbatim in training — and that it inverts which architecture wins — directly affects how the field reads a decade of literature.
2. **Airtight, quantitative proof:** Verified across three independent repositories, bounded by an 8-mer Jaccard similarity sweep (all non-duplicates `< 0.50`), quantified across 5 random seeds with paired non-parametric tests, and backed by released deduplicated splits and audit scripts.
3. **Built-in positive control & intellectual honesty:** Clean methylation benchmarks prove the audit is calibrated, and reporting our own negative transfer proves we are not cherry-picking.
4. **Direct journal fit:** Matches the scope of *Bioinformatics*, *Briefings in Bioinformatics*, *BMC Bioinformatics*, and *Chemometrics and Intelligent Laboratory Systems*.

---

## 1. The biology, in plain terms

### 1.1 Most of the genome does not code for proteins

The human genome is roughly 3.1 billion letters drawn from a four-letter alphabet: A, C, G and T. The familiar picture from school biology, where a gene is read off and a protein is built, accounts for only about 1.5 to 2 per cent of those letters. Biologists call that 2 per cent the **protein-coding regions** (or **coding DNA** / **exons** — note that a human has one *genome*, divided into coding regions and the **non-coding genome**). The remaining 98 per cent used to be dismissed as junk.

It is not junk. Much of it is regulatory: it decides *when* a gene is switched on, *where* in the body, and *how strongly*. Two cells in your body carry an identical genome, yet one becomes a liver cell and the other a neuron. The difference lies almost entirely in the non-coding regulatory sequence.

This matters clinically. The large majority of genetic variants that genome-wide studies associate with common disease fall outside protein-coding regions. If you cannot read regulatory sequence, you cannot explain most of the genetics of common disease. That is the gap this field is trying to close, and it is the subject of the project title.

### 1.2 The three kinds of regulatory element in this project

**Promoters.** A promoter is the stretch of DNA immediately in front of a gene where the transcription machinery first lands. It is the ignition switch. In this project, promoters come from EPDnew, a curated database of experimentally determined transcription start sites, mapped onto the hg19 human reference genome. The task is: given a window of sequence, is this a promoter or not?

**Enhancers.** An enhancer is a regulatory element that boosts transcription of a gene, and unlike a promoter it can sit far away from the gene it controls, sometimes tens or hundreds of thousands of letters distant (DNA physically loops in 3D so the enhancer touches the promoter), and can act from either direction. This makes enhancers much harder to identify from sequence alone. The project uses the widely reused **`iEnhancer-2L` benchmark dataset** (named after the original Liu et al., 2016 *Bioinformatics* paper that introduced the 2,968 training sequences of 200 bp, later paired with the 400-sequence independent test set in `iEnhancer-EL`, Liu et al., 2018), which poses two questions in sequence: Layer 1 asks *is this an enhancer at all*, and Layer 2 asks, of the enhancers, *is this a strong one or a weak one*.

| Feature | Promoter ("Ignition Switch") | Enhancer ("Dimmer / Volume Knob") |
| :--- | :--- | :--- |
| **Where it sits** | Immediately in front of the gene (at the transcription start site, TSS) | Can sit thousands to hundreds of thousands of letters away (loops in 3D to touch the promoter) |
| **Direction** | Direction matters (must point toward the gene) | Works in either direction (orientation-independent) |
| **What it does** | Tells the cell's machinery *start reading the gene right here* | Controls *how strongly, when, and in which tissue* (e.g., liver vs. brain) the gene turns on |

**Other non-coding regulatory categories.** Promoters and enhancers are not the only elements in the ~98% non-coding genome. Other major categories include **silencers** (the opposite of enhancers, dialling expression down or off), **insulators / CTCF boundary elements** (walls preventing an enhancer from activating the wrong neighbouring gene), **introns and splice sites** (guiding how RNA is cut and stitched), and **non-coding RNAs** (miRNA, lncRNA, tRNA, rRNA — functional RNA molecules rather than proteins).

**DNA methylation.** Methylation is a chemical tag attached to a DNA base that typically silences nearby genes without changing the underlying letters. It is the clearest example of an epigenetic mark: inheritable, reversible, and not written in the sequence itself. The project uses three benchmarks from the `iDNA-MS` collection: 5hmC and 6mA in human, and 4mC in yeast. Each example is a short 41-letter window centred on a candidate site, and the question is whether the centre base carries the mark.

Together these give five separate prediction tasks across two sequence lengths: long regulatory windows of 200 to 600 letters, and short centred windows of 41 letters. Having both matters, and section 10 explains why.

---

## 2. The machine-learning idea

### 2.1 Why anyone would treat DNA as a language

The breakthrough that reshaped natural-language processing was *self-supervised pretraining* — in other words, **representation learning**. Instead of paying humans to label millions of sentences, you take an enormous pile of unlabelled text, hide some words at random, and train a model to guess the hidden words from their surroundings. Nothing is labelled, so the training data is effectively free. Crucially, pretraining does not merely learn a static lookup table of word embeddings; it learns **contextual embeddings** (both the embedding table and the transformer's self-attention weights), so the exact same 3-mer (such as `ATG`) receives a different numerical vector depending on what surrounds it. You then take that pretrained encoder — which outputs a contextual representation matrix **H** for any DNA string — attach a tiny classification head on top, and fine-tune it on your actual task, for which you may only have a few thousand labelled examples.

The analogy to genomics is direct and attractive. Labelled regulatory elements are scarce and expensive: each one requires a wet-lab experiment. Unlabelled genome is abundant and free: 3.1 billion letters, already sequenced. So the proposition is to pretrain on raw genome by hiding and predicting pieces of DNA, then fine-tune on whatever small labelled set you have.

This is the hypothesis the project set out to test. Note carefully what it claims: not that a pretrained model is more accurate when you have plenty of labels, but that it is **more sample-efficient** — that it needs fewer labels to reach a given accuracy. That distinction is the hinge of the whole evaluation, and it is why the experiments in section 10 vary the number of labels rather than only reporting full-data performance.

### 2.2 How DNA gets turned into tokens

A language model needs discrete units. English has words. DNA does not, so you invent them.

The standard device is the *k-mer*: cut the sequence into overlapping or non-overlapping chunks of k letters, and treat each distinct chunk as a vocabulary item. With k = 3 the vocabulary is every 3-letter combination of A, C, G, T plus N for unknown — 5³ = 125 tokens. With k = 6 it is 5⁶ = 15,625.

There is a real subtlety here that the project had to resolve from the source paper's supplementary text. The reference describes sliding by one base pair to generate multiple sets of k-mer tokens. The tempting reading is one long sequence of overlapping k-mers. The correct reading is different: for a given window there are k distinct *non-overlapping* tokenisations, one starting at offset 0, one at offset 1, up to offset k−1, and each is a separate training example. That is what multiplies the training corpus k-fold and accounts for the paper's reported record count. Getting this wrong would have changed both the corpus size and the model's input length. It was settled by working through the paper's own worked example rather than by guessing, and the reasoning is recorded in the tokeniser source.

### 2.3 The reference architecture

The model reproduced in this project is **LOGO**, published in *Nucleic Acids Research* in 2022 (Yang et al., 50(14):e81). Its design is an ALBERT-style transformer encoder, which is a deliberately small variant of BERT. The configuration is two hidden layers, eight attention heads, a hidden size of 256, and a factorised embedding of size 128. The factorisation and cross-layer weight sharing are what keep the parameter count near one million rather than the hundreds of millions typical of language models.

Training happens in two stages:

**Stage 1, self-supervised pretraining.** Take unlabelled reference genome. Mask 15 per cent of the k-mer tokens. Train the encoder to predict the hidden tokens from context, scored by cross-entropy. No labels are used at any point. The output is a set of encoder weights.

**Stage 2, supervised fine-tuning.** Take those weights, attach a small classification head on top, and train on the labelled benchmark. Gradients flow back into the encoder, so this is genuine fine-tuning rather than using the encoder as a frozen feature extractor.

### 2.4 The constraint that shaped everything

The reference work pretrained on the whole human genome using four V100 GPUs with 32 GB of memory each, at roughly 11.4 hours per epoch for the 3-mer setting.

The hardware available for this project was one consumer laptop GPU with 8 GB of memory. The supervisors confirmed at the outset that no compute would be provided.

That is a factor of roughly sixteen in memory and considerably more in throughput. Three reductions followed, each recorded explicitly with its reason rather than quietly applied:

| Reference setting | This project | Why |
| :--- | :--- | :--- |
| 4 × V100, 32 GB | 1 × RTX 5060, 8 GB | the hardware available |
| Effective batch 2,048 | Effective batch 48 | memory ceiling |
| Whole genome hg19 | Chromosome 22 only | wall-clock time |
| TensorFlow | PyTorch | the published code targets CUDA 10, which the GPU does not support |

Chromosome 22 is about 1.6 per cent of the human genome. This single decision propagates into every result involving the pretrained model, and section 12 is honest about what it costs.

The important point for your defence is that the constraint was not a misfortune to be apologised for. It is what forced the project towards small, cheap, capacity-graded controls instead of a compute race — and those controls are precisely the instruments that found the defects. A better-resourced project would plausibly have trained a bigger model, scored well on the benchmark, and never looked underneath it.

---

## 3. The original brief, and the pivot

The brief agreed with the supervisors was: reproduce the LOGO architecture in modern PyTorch, pretrain it with masked language modelling on unlabelled human reference genome, validate it against the promoter benchmark used in the reference paper, and then extend the evaluation to the enhancer and DNA methylation tasks from the supervisors' own earlier published work.

The reimplementation and the pretraining were completed. What happened next is the part worth understanding, because the project's contribution is not the thing it set out to build.

When the pretrained model was evaluated against baselines on the promoter benchmark, a 67-parameter logistic regression over nucleotide composition scored 0.8727 AUROC — beating every neural arm. That is a model so small you could fit its coefficients on an index card, and it was winning.

There are two ways to react to that. One is to conclude the neural model needs more work and keep tuning. The other is to ask what the 67-parameter model is actually exploiting, and whether the benchmark is measuring what everyone assumes it measures.

The project took the second route, and the supervisors endorsed it explicitly: identifying that a benchmark can be solved by lower-order statistical properties is often more scientifically valuable than demonstrating another incremental performance improvement.

That is the pivot. The project became an **audit of two widely reused DNA benchmarks**, using small capacity-graded models as measuring instruments rather than as competitors. Everything in sections 6 to 10 follows from it.

---

## 4. What was actually built

![fig](figures/fig0_methodology_workflow.png)

**Figure 1 (Pipeline overview):** The complete end-to-end audit and evaluation workflow — from benchmark ingestion and integrity checks through the four-rung capacity-graded model ladder to paired statistical testing.

### 4.1 The reimplementation

A complete PyTorch implementation of the LOGO architecture, in `research/src/logo/`: the k-mer tokeniser, the ALBERT-style encoder, the masked-language-model head for stage 1, the classification heads for stage 2, the training loops, and the evaluation code.

Fidelity was checked rather than assumed. The reference paper's Supplementary Table S1 gives parameter counts for k = 3, 4, 5 and 6. The reimplementation's counts match to within a constant offset of −1,032 across every vocabulary size. A constant offset is the signature of one small accounting difference in the head, not of a structural divergence; had the architecture been wrong, the discrepancy would have scaled with vocabulary. The check runs automatically.

![fig](architecture/01-as-implemented.png)

**Architecture Diagram 1 (As-implemented LOGO encoder):** Factorised 3-mer embedding (128 → 256) feeding 2 weight-shared ALBERT transformer blocks and the downstream classification head.

Supplementary Table S1 tabulated only the *pretraining* encoder; the reference paper's Supplementary Texts S2 and S7 described an additional multi-scale Conv1D module (kernels 2, 3, and 5) for downstream tasks in prose without a parameter table. We subsequently implemented and benchmarked that variant as well:

![fig](architecture/02-paper-conv1d.png)

**Architecture Diagram 2 (Downstream multi-scale Conv1D variant):** Parallel convolutional filters (kernel sizes 2, 3, 5) preceding the transformer encoder, implemented as an additional baseline arm.

### 4.2 The pretrained model

Stage-1 pretraining on chromosome 22 of hg19, producing an encoder of roughly 0.91 million parameters, published openly to Hugging Face. Its masked-token evaluation accuracy is **0.1540**, against the 0.894 reported in the reference paper for whole-genome pretraining. That gap is enormous and the project does not hide it; section 13 discusses it directly.

### 4.3 A ladder of models, graded by capacity

This is the core instrument of the project and the thing to understand most thoroughly.

Rather than building one model and asking whether it is good, the project built a deliberate *ladder* of models of sharply differing capacity, and ran every one of them on identical data splits:

| Model | Parameters | What it is able to represent |
| :--- | ---: | :--- |
| GC-content threshold | 1 | the proportion of G and C letters, nothing more |
| Composition logistic regression | 67 | GC fraction, CpG observed/expected ratio, AT-skew, 64 trinucleotide frequencies |
| 1D convolutional network | 263,937 | local sequence motifs up to the filter width |
| 1D CNN, width-matched | 1,173,473 | the same, at the transformer's parameter budget |
| LOGO, reimplemented | 906,241 | ALBERT-style self-attention over 3-mer tokens |
| Nucleotide Transformer v2 50M | 53,534,914 | whole-genome pretrained foundation model, 6-mer tokens |

The logic is this. The composition models encode **what letters are present and in what proportion**, and carry no information whatsoever about their order. A 67-parameter linear model is mathematically incapable of storing an individual 200-letter string. A 264,000-parameter convolutional network, with filters that match specific motifs, is perfectly capable of it.

So the ladder answers two different questions at once:

- If the 67-parameter model does well, the task is largely solvable from base composition, and any neural result claimed on it needs that control reported alongside.
- If a high-capacity model gains from some change in the data while the 67-parameter model does not, the gain is memorisation, not signal.

Neither question can be answered by a single model, however good. This is why the ladder, and not the transformer, is the real contribution of the methodology.

**Transfer learning, fine-tuning, and who ran what.** Every experiment and metric in this project was run locally on our RTX 5060 8 GB GPU and saved to `research/runs/`. For **LOGO (0.91M)**, we ran *both* Stage-1 pretraining (on chr22) and Stage-2 downstream fine-tuning ourselves. For **Nucleotide Transformer v2 (53.5M)**, InstaDeep performed whole-genome Stage-1 pretraining (*Nature Methods*, 2025), and **our part was the Stage-2 downstream task**: we performed **transfer learning via end-to-end fine-tuning** — loading their pretrained weights, attaching both `[CLS]` and our `[CLS] ⊕ mean ⊕ max` pooled head, and updating the weights on our exact same folds (30 folds per head on promoters, plus external enhancer and methylation benchmarks). Including NT-v2 proves two things at once: (1) whole-genome pretraining genuinely beats a width-matched 1.17M 1D CNN on composition-matched `shuf3` promoters (`0.9658` vs. `0.9131` AUROC; `+0.1362` MCC), and (2) even a 53.5M whole-genome foundation model caps at `0.8181` on `iEnhancer-2L` Layer 1, proving the `0.8148` GC ceiling is a defect of the benchmark rather than of our compact model.

### 4.4 The evaluation harness

Code to run any arm on any benchmark under identical cross-validation folds, across multiple random seeds, with paired statistical testing and automatic detection of degenerate folds. Every run writes a JSON artefact to `research/runs/`, so every number in the paper can be traced to the file that produced it.

### 4.5 The reproducible notebook

`research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb`, in fourteen parts, with all outputs saved. It runs the project end to end: data preparation, pretraining, fine-tuning, baselines, ablations, external validation and figures. It refuses to start a full run if it cannot see a GPU, rather than silently falling back to the CPU and producing results fourteen times slower.

### 4.6 The dashboard

A FastAPI backend and a Next.js frontend, deployed as a live web application on Azure App Service (`https://noncoding-genome-llm.azurewebsites.net`), which loads our fine-tuned chr22 promoter classifier from Hugging Face (`Bharathikannan/logo`) at a pinned revision and scores a DNA sequence in the browser. It exists so that a reviewer does not have to take the results on trust: every figure in the dashboard is read directly from the run file that produced it.

Be clear about the scope split between the live dashboard and the offline research harness: **for live interactive prediction in the browser, the dashboard scores Promoters only (Promoter vs. Non-promoter)**, alongside read-only visual views of the Stage-1 pretraining MLM curves, printable scaling decisions, local-context ceiling, reference results, and promoter pretrained-vs-random fold spreads. The **external `iEnhancer-2L` leakage/shortcut audit**, the **three `iDNA-MS` DNA methylation benchmarks**, and the **53.5M Nucleotide Transformer v2 comparisons** were executed in our reproducible Python/notebook harness (`P8_NonCoding_Genome_Benchmark_Audit.ipynb`) and are reported in the journal manuscript and slides.

Notably, the dashboard's own interface states plainly that a logistic regression on GC content alone scores 0.80 on the promoter task against the model's 0.848. The honest comparison is built into the product.

### 4.7 The test suite

Eighty unit tests covering the tokeniser, the architecture, parameter parity against the published table, the fold-grouping logic, the degenerate-fold detector, and the deployment pipeline.

---

## 5. The measurement discipline

If you remember one section for the defence, make it this one. The findings are only as strong as the protocol that produced them, and an examiner who wants to attack the work will attack here first.

### 5.1 Identical folds for every arm

Cross-validation means splitting the data into parts, training on most of them and testing on the held-out part, then rotating. If two models are evaluated on different splits, any difference between them might simply be a difference between the splits.

Every arm in this project sees exactly the same partitions. A difference between arms therefore cannot be a difference in the data.

### 5.2 Multiple seeds and a paired non-parametric test

Neural networks are initialised randomly. Run the same configuration twice and you get two different numbers. Reporting a single run is therefore reporting partly noise.

Every comparison here runs five random seeds and applies a **paired sign test**: for each seed, did A beat B? A result of 5/5 with p = 0.031 means A won on all five seeds, and the probability of that happening by chance alone is about 3 per cent.

Be ready for the obvious challenge: p = 0.031 is the smallest p-value a sign test can produce at n = 5, because 0.5⁵ = 0.031. It is the floor of the design, not a tuned result. The honest answer is to say exactly that: five seeds is what an 8 GB GPU permitted, 0.031 is therefore the strongest claim the design can make, and that is reported as a limit rather than dressed up.

### 5.3 Degenerate folds are reported, not averaged away

Sometimes a fold collapses: the model predicts one class for everything, and the metric for that fold is meaningless rather than merely poor. Averaging a meaningless number into a mean produces a number that looks informative and is not.

The harness detects collapsed folds automatically and reports them as counts, for example 4/50 or 0/30. When a change eliminates collapse — as the readout fix in section 9 does, taking 4/50 to 0/50 — that is often a more important result than the change in the average.

### 5.4 Pair-grouped cross-validation, and a trap worth knowing

This is the subtlest piece of the protocol, and a genuinely good examiner may well probe it.

To test whether a promoter classifier has learned anything beyond base composition, you need negatives that have the *same* composition as the positives. The standard device is to take each positive sequence and shuffle it while preserving its trinucleotide frequencies. The shuffled version has identical composition by construction, so a composition-only model should be at chance, which is 0.5000 AUROC.

But each negative is now *derived from* one specific positive. The two are statistically coupled. If you split that derived pair across different cross-validation folds, something counter-intuitive happens: a composition model trained on one member of the pair becomes systematically *wrong* on the other. It does not degrade to chance; it inverts.

Measured directly: under ungrouped ten-fold cross-validation the 67-parameter composition model scores **0.2372 AUROC** — far below chance. Assigning each derived pair to a single fold restores **exactly 0.5000** on identical data and identical folds.

An AUROC of 0.2372 is not a weak model. It is a model being read backwards, and it is a signature of leakage, not of poor performance. All promoter results in this project use pair-grouped folds, and the demonstration script that produces both numbers is committed so the claim is reproducible rather than asserted.

### 5.5 Honest reporting of non-determinism

Setting a random seed does not make GPU training bit-reproducible. The backward pass of scaled dot-product attention accumulates in a non-deterministic order on GPU hardware. Two runs of an identical configuration in this project scored 0.6873 and 0.6673.

This is stated rather than hidden, and it is the reason no claim in the work rests on a single number. Every conclusion rests on a distribution across seeds.

### 5.6 The 6 core mathematical formulas (plain English first, formula second)

Every equation in the journal report has a simple intuition behind it:

1. **GC content and CpG O/E (the composition baselines):** Simply counts what fraction of letters are G or C, and how often the dinucleotide `CG` occurs compared to random chance. Completely blind to letter order.

$$ GC(s) = (n<sub>G</sub> + n<sub>C</sub>) / L,    CpG<sub>O/E</sub>(s) = (n<sub>CG</sub> · L) / (n<sub>C</sub> · n<sub>G</sub> + ε) | (1) $$

2. **Pooled readout head (`[CLS] ⊕ mean ⊕ max`):** Instead of reading only the single `[CLS]` summary token, we glue together `[CLS]`, the average across all token positions (typical background), and the maximum across all positions (strongest motif hit anywhere in the sequence), then pass that 768-dim vector into a simple logistic classifier:

$$ **z** = [ **h**<sub>CLS</sub> ⊕ mean(**H**) ⊕ max(**H**) ],    ŷ = σ(**w**<sup>⊤</sup>**z** + *b*) | (2) $$

3. **8-mer Jaccard similarity (near-duplicate check):** Break each DNA string into its set of unique 8-letter words `K_8(s)` and measure overlap (shared 8-mers divided by total unique 8-mers). `1.0` means identical 8-mer sets; `< 0.50` means clearly distinct sequences:

$$ J<sub>8</sub>(s<sub>i</sub>, s<sub>j</sub>) = |K<sub>8</sub>(s<sub>i</sub>) ∩ K<sub>8</sub>(s<sub>j</sub>)| / |K<sub>8</sub>(s<sub>i</sub>) ∪ K<sub>8</sub>(s<sub>j</sub>)| | (3) $$

4. **AUROC (ranking quality):** The probability that a randomly picked true enhancer gets a higher score than a randomly picked non-enhancer (`0.50` = coin flip, `1.00` = perfect):

$$ AUROC = (1 / (N<sub>+</sub> N<sub>−</sub>)) ∑<sub>i∈P</sub> ∑<sub>j∈N</sub> [ 𝟙(ŷ<sub>i</sub> > ŷ<sub>j</sub>) + ½ 𝟙(ŷ<sub>i</sub> = ŷ<sub>j</sub>) ] | (4) $$

5. **MCC (Matthews Correlation Coefficient):** A single balanced score from `+1` (perfect) to `0` (random / collapsed to one class) to `−1` (inverted), far safer than accuracy when a model collapses:

$$ MCC = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN)) | (5) $$

6. **Exact one-sided sign test:** With *n* = 5 paired seeds, if Model A beats Model B on *k* = 5 out of 5 seeds, what is the chance of that happening by coin flip? Exactly `1 / 2^5 = 0.03125`:

$$ p = 2<sup>−n</sup> ∑<sub>i=k</sub><sup>n</sup> C(n, i) | (6) $$

---

## 6. Finding 1 — the enhancer benchmark is largely solvable from base composition

### 6.1 What GC content is

Each position in DNA is A, C, G or T. GC content is simply the fraction that are G or C. One number per sequence. It is the crudest summary of a DNA sequence it is possible to compute, and it carries no information about the order of the letters at all.

### 6.2 The result

On Layer 1 of `iEnhancer-2L` — enhancer versus non-enhancer, on the standard 400-sequence independent test set — a **single-parameter threshold on GC content reaches 0.8148 AUROC**.

Set that beside what else has been reported on the same test set:

| Model | Parameters | AUROC |
| :--- | ---: | ---: |
| GC-content threshold | 1 | 0.8148 |
| Composition logistic regression | 67 | 0.8166 |
| iEnhancer-EL (published ensemble) | — | 0.8173 |
| Convolutional–recurrent ensemble (published) | — | 0.7704 |
| Nucleotide Transformer v2 50M | 53,534,914 | 0.8181 |
| LOGO, pooled linear head (this work) | 906,241 | 0.8151 |

One free parameter lands within 0.0033 AUROC of a 53.5-million-parameter whole-genome foundation model, and above a published convolutional–recurrent ensemble.

### 6.3 What this does and does not mean

It does **not** mean the published methods are wrong, badly built, or dishonest. It means that the headline metric on this task **cannot distinguish** a model that has learned enhancer biology from one that has learned base composition. A reported improvement on this benchmark is not, on its own, evidence of biological insight.

Note also that the convolutional–recurrent ensemble at 0.7704 is work co-authored by this project's own supervisors. The audit was not aimed at a distant target, and the finding was reported to them directly. They encouraged it.

### 6.4 The control that makes the claim credible

An audit that found every benchmark to be broken would be worthless, because it would be indistinguishable from a broken audit.

So: on the three methylation benchmarks, the same 67-parameter composition model sits near chance and the neural arms clear it by 0.1447 to 0.1655 AUROC. Those tasks genuinely reward order-sensitive modelling.

This is a **positive control**. The instrument detects signal where signal exists, and its absence on the enhancer task is therefore a property of that benchmark rather than pessimism built into the method.

---

## 7. Finding 2 — every strong test enhancer appears verbatim in the training set

### 7.1 How this was found

The check is embarrassingly simple, which is part of the point. Load the published training sequences, load the published independent test sequences, and compute the set intersection — which sequences appear, letter for letter, in both.

The result: **100 of the 100 strong enhancers in the independent test set occur verbatim in the training set.** That is 25 per cent of the Layer 1 test set, and 50 per cent of the Layer 2 test set. Every duplicate is a positive; no negatives are duplicated. In Layer 2, the duplicated class is exactly the positive class.

### 7.2 Three properties that bound the claim

Each of these exists to close off a counter-argument.

**It is reproducible, not a corrupted download.** The identical 100/100 overlap is present in a second, independently maintained public copy of the benchmark — the official repository of a prior published study — and a third copy confirms that its training partition matches ours exactly. This is a property of the community-standard split, not of one bad file.

**It consists of exact duplicates only.** A critic could reasonably ask whether the benchmark is simply generally redundant, with lots of near-identical sequences, making "duplicates" an arbitrary cut-off. An 8-mer Jaccard similarity sweep answers this: every non-duplicate test sequence sits below 0.5 similarity against the entire training set. There is no graded band of near-duplicates. The contamination is a clean, bounded set of exact matches, which makes the deduplication unambiguous.

**The source does not document the scope of its filtering.** The originating work reports redundancy filtering with CD-HIT at an 80 per cent identity cutoff, noting that 75 per cent is the most stringent threshold the tool permits for DNA. What it does not state is whether that filtering was applied within each class separately, or across the training and evaluation partitions. The empirical result indicates that whatever its scope, it did not remove exact matches between the training set and the later independent set. This is the likely mechanism, stated as an inference about process rather than an accusation.

---

## 8. Finding 3 — the damage is capacity-dependent, and it reverses rankings

This is the project's central result. Sections 6 and 7 describe defects; this section measures what they *do*.

### 8.1 The experiment

Retrain every arm twice: once on the published training set, once on a training set with the 100 duplicated sequences removed. Hold the evaluation set fixed. Five seeds throughout. The difference between the two is the inflation attributable to leakage.

| Layer | Model | Params | Deduplicated | Published | Δ AUROC | Wins |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 (25% leaked) | GC threshold | 1 | 0.8148 | 0.8148 | +0.0000 | — |
| 1 | Composition LR | 67 | 0.8133 | 0.8166 | +0.0033 | 5/5 |
| 1 | LOGO, pooled | 906,241 | 0.8151 | 0.8235 | +0.0083 | 5/5 |
| 1 | 1D CNN | 263,937 | 0.8062 | 0.8447 | +0.0385 | 5/5 |
| 2 (50% leaked) | Composition LR | 67 | 0.6715 | 0.6903 | +0.0188 | 5/5 |
| 2 | LOGO, pooled | 906,241 | 0.6537 | 0.6703 | +0.0166 | 5/5 |
| 2 | 1D CNN | 263,937 | 0.6179 | 0.8833 | +0.2654 | 5/5 |

![fig](figures/fig1_enhancer_leakage_audit.png)

**Figure A:** The leakage and composition audit. Blue bars are models trained on deduplicated data, red on the published training set, with the evaluation set held fixed in both. Left is Layer 1 (25 per cent of the test set leaked), right is Layer 2 (50 per cent). Error bars are one standard deviation over five seeds. The widening red–blue gap from left to right within each panel is the capacity effect.

### 8.2 Reading the gradient

Read the Δ column from top to bottom. The inflation tracks model capacity, exactly as the capacity-graded design predicts:

- The 67-parameter composition model gains **0.0033**. It cannot represent an individual 200-letter string, so it has nothing to memorise with.
- The convolutional network, which has motif filters and can memorise, gains **0.0385** on Layer 1.
- Double the leaked fraction from 25 per cent to 50 per cent, and the same network gains **0.2654**.

That 0.27 AUROC is attributable entirely to memorising training examples that reappear at test time. It is not a better model. It is the same model being asked an easier question.

### 8.3 Why this matters more than the inflation itself

The practical consequence is that the leakage **reverses the apparent ranking of architectures, in both directions**:

- **On Layer 1**, the convolutional network is the *worst* arm when trained on deduplicated data — 0.8062, below the one-parameter GC threshold at 0.8148 — and the *best* arm when trained on the published set, at 0.8447.
- **On Layer 2**, the published split shows the CNN beating the transformer by 0.2130 AUROC, with the transformer winning 0 of 5 seeds. After deduplication the ordering **inverts**: the transformer leads by 0.0358, winning 5 of 5, p = 0.031.

A benchmark on which architecture A appears to beat architecture B by 0.21 before deduplication, and loses to it after, cannot support conclusions about architecture.

Since the contaminated split is the one the successor literature has used, published rankings derived from it should be read with this in mind — and because the effect scales with capacity, the relative standing of high-capacity models is the most affected.

---

## 9. Finding 4 — how you read the model out matters more than its size

This finding is about engineering rather than benchmark integrity, and it is the most immediately useful result for anyone building on this work.

A transformer produces one vector per input token. To classify a whole sequence you must reduce those to a single vector. The conventional choice, inherited from BERT, is to prepend a special `[CLS]` token and use only its final vector, on the assumption that the model learns to summarise the sequence there.

The alternative tested here concatenates three things: the `[CLS]` vector, the element-wise mean across all token vectors, and the element-wise maximum. The mean captures what is typical across the sequence; the maximum captures the strongest single signal anywhere in it.

![fig](architecture/03-pooled-head.png)

**Architecture Diagram 3 (Pooled readout head):** Concatenating `[CLS]`, mean-pool, and max-pool gives the linear classifier direct gradient paths to every token position for only +512 parameters (+0.06%).

The cost is **512 additional parameters**, an increase of 0.06 per cent.

On chromosome-22 promoters with the 0.91M pretrained model:

| Readout | Parameters | AUROC | MCC | Collapsed folds |
| :--- | ---: | ---: | ---: | ---: |
| `[CLS]` linear | 905,729 | 0.6411 | 0.1983 | 4/50 |
| Pooled `[CLS] ⊕ mean ⊕ max` linear | 906,241 | 0.7775 | 0.4116 | 0/50 |

AUROC rises by 0.1364 on 5 of 5 seeds, MCC more than doubles, and fold collapse disappears entirely.

The same modification applied to the 53.5-million-parameter Nucleotide Transformer improves every metric on 3 of 3 seeds, taking AUROC from 0.9593 to 0.9658 and MCC from 0.7690 to 0.7862 for 1,024 extra parameters.

![fig](figures/fig2_promoter_architecture_ladder.png)

**Figure B:** The full architecture and readout ladder on chromosome-22 promoters against composition-matched negatives, under ten-fold pair-grouped cross-validation. The 67-parameter composition control sits at exactly 0.5000, which confirms the negatives really are composition-matched: everything above that line is signal composition cannot explain.

That the fix transfers across a 59-fold difference in model size is what makes it interesting. It says the bottleneck was not representational capacity but the readout discarding information the encoder had already computed. For a practitioner, this is a cheaper intervention than scaling.

---

## 10. Finding 5 — where pretraining helps, and where it hurts

A protocol that only ever produced results flattering to the author's own method would deserve less trust. This section reports the unflattering ones, produced by the same machinery.

### 10.1 It helps in exactly one regime

Pretraining on chromosome 22 produces a measurable sample-efficiency gain at the **100-label enhancer budget**: the pretrained model exceeds an identically shaped scratch-trained control by 0.0485 AUROC and the convolutional baseline by 0.0378, both on 5 of 5 seeds, p = 0.031.

This is precisely the regime the pretraining hypothesis predicts: scarce labels, where a prior learned from unlabelled sequence should pay. The advantage disappears as labels increase.

### 10.2 It hurts on two methylation tasks, and does nothing on the third

On two of the three methylation benchmarks, the same pretraining produces **negative transfer** at every label budget against an architecturally identical scratch-trained control — the only difference between the two being whether the encoder started from pretrained weights or from random initialisation.

6mA across four label budgets: −0.0381, −0.0864, −0.0626, −0.0066. 4mC: −0.0471, −0.0314, −0.0575, −0.0385. On these two the pretrained model wins 0 or 1 of 5 seeds in every budget. The third, 5hmC, is a null rather than a harm: the two models are within 0.0033 at three of the four budgets, with a single adverse excursion of −0.1160 at the 250-label budget.

The reading is that statistics learned from masked-language modelling on chromosome 22 do not transfer to 41-letter site-centred methylation contexts. Pretraining is not free; an unhelpful prior is worse than none.

![fig](figures/fig3_low_label_curves.png)

**Figure C:** Label-budget curves across four benchmarks at 100, 250, 500 and full supervision. The pretrained model's advantage is confined to the smallest enhancer budget, top left; on the three methylation panels the scratch control wins in almost every case. Collapsed folds are marked rather than averaged away.

### 10.3 Two observations that need a follow-up

**Long sequences favour the foundation model.** On 600-letter promoters, the whole-genome Nucleotide Transformer reaches 0.9658 AUROC, ahead of a width-matched convolutional network at 0.9131 and well ahead of the chromosome-22 LOGO at 0.7775. This is consistent with incomplete pretraining being the primary bottleneck on long regulatory sequence.

**Short sequences do not.** On 41-letter methylation, the compact 0.9M-parameter 3-mer model beats the 53.5M-parameter 6-mer foundation model — 0.9464 against 0.8385 at the 500-label 5hmC budget. A plausible explanation is granularity: 6-mer tokenisation compresses a 41-letter window into roughly seven tokens, which may be too coarse when the signal is centred on a single base.

This second observation is **confounded**. Nucleotide Transformer differs from LOGO in corpus, parameter count, tokenisation and architecture simultaneously. It is stated as an observation requiring a controlled follow-up, not as a conclusion. Being clear about this is a strength in a defence, not a weakness — and it is the honest basis for the future work in section 15.

---

## 11. What the findings add up to

Two independent defects were found in a benchmark that has served as the common yardstick for a long line of enhancer-prediction methods.

The first, the composition shortcut, means the metric does not isolate what it is assumed to isolate. The second, verbatim leakage, means reported performance on the standard split is partly memorisation — and because the effect scales with capacity, it distorts comparisons between architectures rather than shifting all of them equally.

The recommendation that follows is narrow and cheap to adopt:

1. **Report results on deduplicated splits.** The duplicates are exact and the deduplicated splits are released with this work.
2. **Run a composition-only control alongside any new architecture.** It takes seconds, costs nothing, and would have caught this class of defect before a literature accumulated on top of it.

Neither asks the field to abandon anything. Both are additions to a reporting checklist.

---

## 12. What could not be done, stated plainly

These are the limitations. State them before an examiner has to extract them; it is both more honest and more persuasive.

**The pretraining corpus is small.** Chromosome 22 alone, reaching masked-token accuracy 0.1540 against the 0.894 reported for whole-genome pretraining. Every result involving the pretrained model therefore characterises a *small-corpus regime*. It is not an evaluation of the LOGO architecture at its intended scale, and should never be presented as one. The constraint came from an 8 GB consumer GPU and is documented rather than worked around.

**Five seeds.** The paired sign test bottoms out at p = 0.031 at n = 5. That is the design's ceiling.

**GPU non-determinism.** Covered in section 5.5. No claim rests on a single run.

**One confounded comparison.** The 3-mer versus 6-mer observation in section 10.3 varies four things at once.

**Competing interests.** The audited benchmark is one the project supervisors have published on. This is declared in the paper. The analysis was conducted and reported without restriction, and the supervisors encouraged the audit after seeing its first results.

---

## 13. The discrepancy that remains unresolved

This deserves its own section because it is the one thing in the project that is genuinely unexplained, and an examiner may well find it.

The reference paper reports a masked-token prediction accuracy plateau of 0.894 for 3-mer pretraining. Under the overlapping stride-1 tokenisation described in the paper, the theoretical local-context ceiling for masked-token accuracy is 1.000 — neighbouring overlapping k-mers share k−1 letters, so a hidden token is largely determined by its neighbours. The reported plateau also barely moves with k, even though a 6-mer vocabulary has 4,096 possibilities against a 3-mer's 64.

These facts cannot be reconciled with each other from the published description alone.

The project's response was to lay the candidate explanations out on a dedicated page and *not* pick one. It is not claimed that the published numbers are wrong. What is claimed is that they cannot be accounted for from the information available.

The supervisors endorsed this handling directly: a carefully documented unresolved discrepancy is preferable to forcing a speculative explanation.

If you are asked about this in the defence, that is the answer. Do not invent a mechanism on the spot. Say what is known, say what does not add up, and say that you declined to guess.

---

## 14. Defending the thesis — likely questions

**"You used AI heavily. What is actually yours?"**
State it plainly; it is already stated in the correspondence with the supervisors, so there is nothing to conceal. The defensible position is that the contribution is the *measurement design* and the judgement calls: choosing a capacity-graded ladder rather than a single model; recognising that a 67-parameter model beating everything was a finding rather than a failure; insisting on pair-grouped folds after seeing 0.2372; reporting negative transfer against the project's own method; and declining to explain away the MLM discrepancy. Then demonstrate it by answering the rest of these questions without notes.

**"Isn't p = 0.031 suspiciously convenient?"**
It is the floor of a sign test at five seeds, since 0.5⁵ = 0.031. It cannot go lower by design. Five seeds is what the hardware permitted. It is reported as the design's limit.

**"Your pretrained model only reached 0.1540 MLM accuracy. Isn't it just undertrained, making all your conclusions worthless?"**
It is undertrained, and that is stated. But the two central findings — the composition shortcut and the verbatim leakage — do not depend on the pretrained model at all. The shortcut is established by a one-parameter GC threshold. The leakage is established by set intersection and measured with a convolutional network trained from scratch. Undertraining limits the claims about LOGO specifically, which is why section 12 says so; it does not touch the audit.

**"Did you just find a corrupted copy of the dataset?"**
No. The identical 100/100 overlap is present in a second, independently maintained public redistribution — the official repository of a prior published study — and a third redistribution confirms that its training partition matches ours exactly.

**"Maybe the benchmark is just redundant, and 'duplicate' is an arbitrary line."**
The 8-mer Jaccard sweep rules this out. Every non-duplicate test sequence is below 0.5 similarity to the whole training set. There is no graded band — the contamination is exactly the set of exact matches.

**"Are you accusing the original authors of misconduct?"**
No, and the paper is careful about this. The original work reports CD-HIT filtering at 80 per cent. What it does not document is the *scope* of that filtering — within class, or across the training and evaluation partitions. The empirical finding is that exact matches survived. That is a statement about a documented process, not about intent.

**"Your supervisors published on this benchmark. Is this a conflict?"**
It is declared transparently in the paper's Competing Interests statement. `Tan et al. (2019)` simply followed community convention by evaluating on the standard `iEnhancer-2L` / `iEnhancer-EL` split; sharing this independent audit directly with both supervisors for review ensures the finding is vetted openly and fairly.

**"Why is a 67-parameter model a fair comparison to a transformer?"**
It is not a competitor; it is a control. Its purpose is to measure the compositional ceiling of the task. If it is close to a transformer, that says something about the benchmark, not about the transformer.

**"What would have falsified your leakage claim?"**
If the deduplication deltas had been flat across the capacity ladder — if the 67-parameter model and the CNN had gained equally — that would have indicated a distribution shift from removing data, not memorisation. The gradient from +0.0033 to +0.2654, tracking capacity, is what distinguishes the two.

**"What is the single most important result?"**
Not the inflation figure. The ranking reversal: the same two architectures swap places depending on whether the split is cleaned. That is what makes the defect consequential rather than cosmetic.

**"Why did the 1D CNN inflate by +0.2654 on Layer 2 while LOGO only inflated by +0.0166?"**
Memorisation scales with how easily an architecture can latch onto exact local k-mer strings. The 67-parameter composition model cannot store a specific 200 bp string (+0.0033 / +0.0188). The scratch 1D CNN has 128 local motif filters trained directly on 1,484 Layer 2 sequences, so it memorises the 100 verbatim strong enhancers effortlessly (+0.2654). Pretrained LOGO has stronger regularisation from its weight-shared transformer representations (+0.0166), while scratch LOGO sits in between (+0.0672).

**"Why did chr22 pretraining hurt on DNA methylation (negative transfer)?"**
Domain shift and window length. Stage-1 MLM learned 200–512 bp human chromosome-22 background statistics, whereas `iDNA-MS` sequences are 41-nt windows tightly centred on a modified base (and `4mC` is in yeast, *S. cerevisiae*, not human). The chr22 initialisation biases representations away from sharp single-site methylation motifs, so an identically shaped scratch encoder adapts more cleanly.

**"Why did your 0.91M 3-mer LOGO beat 53.5M 6-mer Nucleotide Transformer v2 on 500-label 5hmC (0.9464 vs 0.8385)?"**
A 41-nt window splits into roughly 13 non-overlapping 3-mers, but only about 7 non-overlapping 6-mers, which may over-compress the short positional context around the central methylation site. Because corpus, parameter count, architecture, and tokenisation all differ simultaneously, we state this honestly as an observation requiring a controlled whole-genome tokenisation ablation rather than a proven causal claim.

**"Why did ungrouped CV on `shuf3` promoter negatives give 0.2372 AUROC instead of 0.5000?"**
Each `shuf3` negative has the exact same 3-mer counts as its parent positive. When a positive lands in the training fold and its identical-composition twin lands in the test fold, a composition-only model learns 'this 3-mer profile = positive' and systematically misclassifies the negative twin, pushing AUROC far below chance (0.2372). Grouping each derived pair into the same fold restores exact 0.5000.

**"Aren't you criticising Prof Chua and Dr Khanh's 2019 *Cells* paper (`Tan et al.`)?"**
Not at all. `Tan et al. (2019)` did the right thing for comparability by evaluating on the community-standard `iEnhancer-2L` / `iEnhancer-EL` split used across the field. Having their official repository publicly available was crucial because it let us prove the 100/100 overlap is an upstream property of the shared benchmark split rather than a single corrupted download, and we disclose this transparently in Competing Interests.

**"Why didn't CD-HIT at 80% identity catch the 100 exact duplicates?"**
Liu et al. (2016) applied CD-HIT to the 2,968 training sequences (originally evaluated by jackknife CV). The 400-sequence independent test set was added two years later in `iEnhancer-EL` (Liu et al., 2018). The published text does not specify whether redundancy filtering was applied across the train–test boundary or within class subsets; our set intersection proves exact matches across the boundary survived.

**"How can an examiner verify every number is real and reproducible?"**
Every number in the paper maps to a saved JSON run artefact in `research/runs/` (summarised in Section 16). Running `pytest research/tests -q` passes all 80 tests; `fetch_external_datasets.py` downloads and manifest-checks all datasets in ~13 seconds; `audit_external_composition.py` reproduces the 0.8148 GC shortcut and 100/100 overlap in ~10 seconds; and `P8_NonCoding_Genome_Benchmark_Audit.ipynb` contains all 14 executed parts with saved outputs.

**"Does your live Azure dashboard predict enhancers and methylation too, or only promoters?"**
For live interactive prediction in the browser, the dashboard scores **promoters only** (using our fine-tuned chr22 LOGO promoter model served from Hugging Face), alongside interactive views of our pretraining curves, scaling decisions, local-context ceiling, and promoter baseline comparisons. Once we pivoted to auditing the external `iEnhancer-2L` and `iDNA-MS` benchmarks and adding the 53.5M Nucleotide Transformer v2 comparator, we ran those multi-seed experiments directly in our reproducible Python pipeline and 14-part executed notebook (`P8_NonCoding_Genome_Benchmark_Audit.ipynb`).

**"So did you find an issue in the LOGO encoder or pretraining?"**
Not a code bug in our encoder — our PyTorch implementation matches Yang et al. (2022) Supplementary Table S1 to within 0.11% across *k* = 3, 4, 5, and 6. Instead, we separated three distinct issues: (1) **pretraining scale** (training on chr22 = 1.6% of the genome reaches 0.1540 MLM accuracy, which is why chr22 LOGO trailed the 1D CNN on promoters while whole-genome NT-v2 50M beat the 1D CNN at 0.9658, and why chr22 pretraining caused negative transfer on 41-nt methylation); (2) the **`[CLS]` readout bottleneck**, which discarded signal the encoder had already computed and was fixed across both 0.91M LOGO (`0.6411 → 0.7775`, `4/50 → 0/50` collapse) and 53.5M NT-v2 (`0.9593 → 0.9658`) by our pooled head; and (3) an **unresolved discrepancy in the original LOGO paper** between non-overlapping 3-mers (`0.131` local ceiling) and stride-1 overlapping 3-mers (`1.000` ceiling), neither of which cleanly accounts for the published `0.894` MLM plateau without their unreleased pretraining code.

---

## 15. Where this goes next

**Re-benchmark the successor literature on deduplicated splits.** The reversal demonstrated here involves one convolutional network and one transformer. Whether published rankings across the wider line of methods survive deduplication is open, answerable, and the obvious next paper.

**Disentangle the tokenisation observation.** Hold corpus, scale and architecture fixed and vary k alone, to test properly whether finer tokenisation suits short site-centred windows.

**Pretrain at scale.** Repeat the label-budget study with a whole-genome corpus, to separate small-corpus artefacts from genuine properties of the architecture.

**Extend the composition control to other benchmarks.** A one-parameter baseline is cheap. Running it first on any new benchmark would catch this class of defect early.

---

## 16. One-Page "Numbers to Know Cold" & Run-Artefact Provenance

| Fact / Metric | Exact Number | Run Artefact / Verification Source |
| :--- | :--- | :--- |
| LOGO parameter fidelity | Within **0.11%** (−1,032 constant offset, *k* = 3–6) | `research/tests/test_model.py` (80/80 pytest) |
| Stage-1 chr22 pretraining | **0.1540** eval MLM acc (vs. `0.131` local ceiling, `0.894` full genome) | `research/runs/chr22-3mer-long/` |
| Promoter pair-grouping fix | `0.2372` (ungrouped) → **`0.5000`** (pair-grouped) | `research/scripts/grouping_leakage_demo.py` |
| Promoter readout ladder | LOGO `[CLS]` `0.6411` → Pooled **`0.7775`** (`4/50 → 0/50`); NT-v2 `0.9593` → **`0.9658`** (MCC `0.7862`, `0/30`); 1.17M CNN `0.9131` | `research/runs/chr22-3mer-long/` & `research/runs/priority2_ntv2/` |
| `iEnhancer-2L` L1 shortcut | **1-param GC = `0.8148`**; 67-param LR = `0.8166` raw / `0.8133` dedup; `iEnhancer-EL` = `0.8173`; Tan 2019 = `0.7704`; NT-v2 50M = `0.8181` | `research/runs/external_validation/composition_audit.json` |
| Verbatim leakage count | **100 / 100** strong test enhancers in train (**25%** L1, **50%** L2; 0 weak/non-enhancers); all non-duplicates 8-mer Jaccard **`< 0.50`** | `research/scripts/audit_external_composition.py` |
| L1 leakage inflation (5 seeds) | 67-param LR: `+0.0033`; LOGO `[CLS]`: `+0.0072` (4/5); LOGO pooled: `+0.0083` (5/5); **1D CNN: `+0.0385`** (`0.8062 → 0.8447`, 5/5, *p* = 0.031) | `research/runs/external_validation/enhancer_raw.json` |
| L2 leakage inflation (5 seeds) | 67-param LR: `+0.0188`; LOGO pooled: `+0.0166`; LOGO scratch: `+0.0672`; **1D CNN: `+0.2654`** (`0.6179 → 0.8833`, 5/5, *p* = 0.031; flips `+0.2130 → −0.0358`) | `research/runs/external_validation/enhancer_layer2_{dedup,raw}.json` |
| Methylation positive control | `iDNA-MS` (0, 1, 0 duplicates); neural arms exceed 67-param LR by **`+0.1447` to `+0.1655`** | `research/runs/external_validation/` |
| Pretraining boundary | Helps once (`100`-label enhancer `+0.0485`, 5/5); **negative transfer** on `6mA` (`−0.0381` to `−0.0864`), `4mC` (`−0.0314` to `−0.0575`), `5hmC` b=250 (`−0.1160`) | `research/runs/external_validation/` |
| Hardware & software | NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), Python 3.14.6, PyTorch 2.13.0+cu130, CUDA 13.0, `transformers` 4.49.0 | `research/requirements.txt` |

---

## 17. Codebase Map, Azure Deployment & 3-Minute Live Demo Script

### 17.1 Where everything lives in the repository

| Folder / File | Role |
| :--- | :--- |
| `research/src/logo/` | PyTorch LOGO reimplementation (`tokenizer.py`, `model.py`, `heads.py`, `train.py`, `eval.py`) |
| `research/scripts/fetch_external_datasets.py` | Downloads and integrity-checks `iEnhancer-2L` + `iDNA-MS` against a stored manifest (~13 s) |
| `research/scripts/audit_external_composition.py` | Reproduces GC shortcut, 67-param LR ceiling, 100/100 overlap, and 8-mer Jaccard sweep (~10 s) |
| `research/scripts/run_external_validation.py` | 5-seed label-budget + raw vs. deduplicated comparison harness |
| `research/scripts/run_ntv2_comparator.py` | 53.5M Nucleotide Transformer v2 comparator on promoters and external benchmarks |
| `research/scripts/generate_figures.py` & `generate_workflow_figure.py` | Generates all four 300-DPI publication figures |
| `research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb` | 14-part end-to-end executed notebook with all outputs saved |
| `backend/` & `frontend/` | FastAPI + Next.js interactive dashboard with JWT auth, run-file reader, and Hugging Face inference |
| `Dockerfile` & `.github/workflows/` | Single-container build deployed to Azure Container Registry (`mlprojectdocker.azurecr.io/noncoding-genome-llm:latest`) → Azure App Service (`noncoding-genome-llm`, Japan East) + Neon PostgreSQL (`p8dashboard`) |

### 17.2 3-Minute Live Demo Walkthrough (For Examiner Presentations)

1. **Pre-warm the live dashboard 2 minutes before presenting:** Open https://noncoding-genome-llm.azurewebsites.net (Azure B1 takes ~30–60 s on cold start) and sign in.
2. **Overview & Runs (30 s):** Show the real chr22 pretraining MLM curve crossing the `0.131` local-context ceiling to `0.1540`.
3. **Scaling Decisions (30 s):** Walk through the transparent 4×V100 → RTX 5060 8 GB scaling table.
4. **Local-Context Ceiling & Pretrained vs. Random (45 s):** Show `shuf3` forcing the 67-parameter control to exact `0.5000` and revealing the true architectural ladder.
5. **Promoter Prediction (45 s):** Score a DNA sequence live in the browser from the pinned Hugging Face checkpoint (`Bharathikannan/logo`).
6. **Optional 10-second terminal proof:** Run `python research/scripts/audit_external_composition.py` to print the `0.8148` GC AUROC and `100/100` verbatim overlap live.

---

## Glossary

**AUROC** — Area under the receiver operating characteristic curve. The probability that the model scores a randomly chosen positive above a randomly chosen negative. 0.5 is chance; 1.0 is perfect.

**MCC** — Matthews correlation coefficient. A balanced measure of classification quality that behaves sensibly when classes are unequal. 0 is chance.

**Ablation** — Removing or changing one component to measure what it contributed.

**Benchmark** — A fixed dataset with fixed train/test splits that a community uses to compare methods.

**Capacity** — How much information a model can store, loosely tracked by parameter count.

**CD-HIT** — A tool that removes near-identical sequences from a dataset.

**CpG** — A C followed by a G. Biologically important; a frequent site of methylation.

**Cross-validation** — Splitting data into parts, training on most and testing on the rest, then rotating so every part is tested once.

**Degenerate (collapsed) fold** — A fold where the model predicts a single class for everything, making its metric meaningless.

**Fine-tuning** — A specific form of transfer learning where a pretrained model's weights are unfrozen and updated together with a new classification head on a smaller labelled downstream task (contrasted with *linear probing*, where pretrained weights stay frozen).

**Transfer learning** — The broad paradigm of reusing representations learned on a large pretraining corpus (such as whole genomes) to solve a new downstream task (such as promoter, enhancer, or methylation classification). End-to-end fine-tuning is how we performed transfer learning for both LOGO and Nucleotide Transformer v2.

**Foundation model** — A large model pretrained on a broad corpus, intended to be adapted to many tasks.

**GC content** — The fraction of letters in a sequence that are G or C.

**hg19** — A standard version of the human reference genome.

**Jaccard similarity** — Overlap between two sets, as the size of the intersection over the size of the union.

**k-mer** — A substring of length k; the token unit for DNA language models.

**Leakage** — Information from the evaluation set being present during training, so memorisation is rewarded as generalisation.

**Masked language modelling (MLM)** — Hiding parts of the input and training the model to predict them. The self-supervised pretraining objective.

**Pretraining** — Training on a large unlabelled corpus before the labelled task.

**Readout (head)** — The small layer that converts a model's internal representation into a prediction.

**Seed** — The number that fixes random initialisation, so a run can be repeated.

**Shortcut** — A trivial feature that happens to solve a task, so apparent performance does not reflect the intended capability.

**Shuf3 negatives** — Negative examples made by shuffling a positive sequence while preserving its trinucleotide frequencies, so composition is matched by construction.

**Sign test** — A non-parametric test counting how often A beats B across paired runs.

**DNA Methylation (4mC, 5hmC, 6mA)** — Chemical tags (methyl groups) attached to DNA bases without changing the A/C/G/T sequence itself; part of epigenetics that helps regulate gene activity.

**Epigenetics** — Heritable chemical modifications on DNA or chromatin (such as methylation) that switch genes on or off without altering the underlying DNA letters.

**Negative transfer** — When pretraining on one corpus (here, 200–512 bp human chr22) actually *hurts* downstream performance compared to training the exact same architecture from scratch (here, on 41-nt methylation).

**Pair-grouped cross-validation** — Keeping each positive sequence and its derived `shuf3` negative twin in the same CV fold so composition-only models cannot invert across folds.

**Tokenisation** — Splitting a raw DNA string into discrete chunks (*k*-mers, such as 3-mers or 6-mers) before feeding it into a language model.

**Transformer / self-attention** — An architecture where every position can attend to every other, allowing long-range dependencies.
