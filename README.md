## SECTION 1 : PROJECT TITLE — P8: Interpretation of the Non-Coding Genome using Deep Learning and a Large Language Model

**Paper Title:** *Composition Shortcuts and Verbatim Train–Test Leakage in the iEnhancer-2L Benchmark: A Capacity-Graded Audit from One Parameter to a Foundation Model*

**A PyTorch re-implementation of LOGO at reduced scale, with the controls needed to tell whether pretraining actually helped.** LOGO (Yang et al. 2022) is a lightweight ALBERT-style language model of the human genome: it is pretrained by masked-token prediction on unlabelled DNA, then fine-tuned on small labelled benchmarks. This project rebuilds that architecture from the paper and its supplement, trains it on one 8 GB laptop GPU, and measures it against baselines the original work does not report — including a 1-parameter GC threshold and a 67-parameter composition control that expose both a composition shortcut and verbatim train–test leakage in the widely reused `iEnhancer-2L` benchmark.

- **Stack:** PyTorch · FastAPI (Python) · Next.js · PostgreSQL · Hugging Face · one Docker container for Azure Container Registry + Web App
- **Reference paper:** Yang et al. 2022, *Nucleic Acids Research* 50(14):e81, [doi:10.1093/nar/gkac326](https://doi.org/10.1093/nar/gkac326)
- **Supervisors:** A/Prof Chua Chin Heng Matthew (Department of Biomedical Informatics, Yong Loo Lin School of Medicine, NUS) with A/Prof Nguyen Quoc Khanh Le (Taipei Medical University)

> A modern PyTorch re-implementation at reduced scale was approved in writing on **2 December 2026**, subject to four conditions: architectural fidelity, documented scaling decisions, appropriate baselines, and a focus on *understanding the effects of architectural changes* rather than matching reported performance. Those four conditions shape this repository, and Section 6.6 reports against each of them.

> Research re-implementation for an NUS-ISS MTech (Artificial Intelligence Systems) practice module — reference figures from the published work are **quoted for orientation, not reproduced**. This model is trained on chromosome 22 alone and is not a genomics tool.

---

## SECTION 2 : EXECUTIVE SUMMARY / PAPER ABSTRACT

Most of the human genome does not code for protein, and interpreting it is limited by how little of it is labelled. Language-model approaches such as LOGO answer that directly: masked-token prediction needs no annotation, so pretraining can use the whole genome and only the fine-tuning step needs labels. The published work demonstrates this on promoter identification and related tasks.

This project reproduces the pretraining architecture to within 0.11% of the published parameter counts, scales the training honestly, and then asks a question the original does not: **how much of the benchmark score is the language model, and how much is base composition?**

- **Architecture.** Rebuilt from the paper and its supplement, and checked against Supplementary Table S1 at four values of *k*: parameter counts match to within **0.11%**, with a constant −1,032 offset that does not grow with vocabulary size — so every vocabulary-scaled tensor is exactly right. Supplementary Text S1's worked example settles the tokenisation ambiguity (k-mers are non-overlapping within a set), which matters because reading it the other way lets neighbouring tokens leak the masked answer. Table S1 covers the *pretraining* model only; the multi-scale Conv1D module the paper adds to its **downstream** models (Supplementary Text S2 and S7, kernels 2/3/5 before the Transformer) is described in prose with no parameter table, so a count-based check could not detect its absence. It was missing from the first round of benchmarks and has since been implemented and added to the baseline suite as a fifth arm — see [research/docs/architecture](research/docs/architecture).
- **Scaling.** 4×V100 32GB → one RTX 5060 8GB; effective batch 2,048 → 48; full hg19 → chromosome 22; TensorFlow → PyTorch. Every reduction is recorded against the published setting with its reason, on a page built to be printed and filed.
- **Controls.** Five arms on identical folds — a 1D CNN trained from scratch, LOGO at random init, a frozen-encoder linear probe, full fine-tuning, and a **67-parameter logistic regression on GC content, CpG density and 3-mer frequencies** — under nested cross-validation with per-fold learning-rate selection and automatic detection of folds that collapsed to one class.
- **The finding.** On the benchmark as the paper's Supplementary Text S2 constructs it, **no arm clearly beats the 67-parameter regression**: the task is largely separable on base composition. Building negatives by a **k-mer-preserving shuffle at k=3** — which fixes GC, CpG and all 64 trinucleotide frequencies by construction — puts that control at chance (AUROC 0.5000) and changes the picture: pretraining then shows a clear benefit (AUROC **0.5231 → 0.6873**, degenerate folds 9/10 → 0/10), while a 264k-parameter CNN still beats the 906k-parameter pretrained encoder at **0.8960**.

Two measurement errors had to be found and fixed before any of these signs could be trusted — a control that never converged, and an early-stopping epoch chosen on the test fold. Both are documented in full, because each produced a confident, plausible, wrong number first.

A FastAPI + Next.js dashboard reads the training run directory and renders the curves, the scaling record, the published baselines and the comparisons, and serves the fine-tuned classifier for live scoring.

---

## SECTION 3 : CREDITS / PROJECT CONTRIBUTION

| Official Full Name | Student ID (MTech Applicable) | Work Items (Who Did What) | Email (Optional) |
| :------------ |:---------------:| :-----| :-----|
| Ilanchezhiyan Bharathikannan | A0134740M | 1. Scoped the project with the supervisor and obtained written approval for a reduced-scale PyTorch re-implementation under four stated conditions<br>2. Re-implemented the LOGO architecture from the paper and its 35-page supplement: k-mer tokeniser, ALBERT-style encoder with factorised embeddings and cross-layer parameter sharing, MLM head tied to the input embedding, `[CLS]` pooling for classification<br>3. Validated fidelity against Supplementary Table S1 at k=3,4,5,6 and proved the residual parameter offset is vocabulary-independent, so the match is structural rather than coincidental<br>4. Resolved the tokenisation ambiguity from Supplementary Text S1's worked example and pinned it with a regression test, preventing an answer-leaking overlapping scheme<br>5. Built the pretraining pipeline (15% masking, 80-10-10, checkpoint-resume) and ran it end to end on real hg19 chromosome 22 for 9,000 steps<br>6. Documented every scaling decision against the published configuration with its reason, and built a printable record of it for supervisor sign-off<br>7. Derived a count-based local-context ceiling for masked-token accuracy and showed the trained model exceeds it (0.154 against 0.131), establishing that it uses more than its immediate neighbours<br>8. Found and reported an open discrepancy: under overlapping stride-1 tokenisation the ceiling is 1.000, which cannot be reconciled with the paper's reported 0.894 plateau<br>9. Built the EPDnew promoter benchmark per Supplementary Text S2, with four negative-set constructions: flanking, random, GC-matched and k-mer-preserving shuffled<br>10. Implemented the Altschul–Erikson k-mer-preserving shuffle generalised to arbitrary k, measured its rejection-sampling acceptance rates empirically, and established k=3 as the minimum sufficient order<br>11. Built the baseline suite: five arms on identical folds, nested cross-validation, per-fold learning-rate selection ranked on MCC, and automatic degenerate-fold detection<br>12. Found and fixed two measurement errors — a random-init control that never converged (apparent gain +0.102, actually +0.008) and an early-stopping epoch chosen on the reported test fold<br>13. Found and fixed a fold-leakage defect where paired positives and their derived negatives were split across folds, producing a below-chance AUROC of 0.2372, and added group-aware cross-validation<br>14. Established that the promoter benchmark is largely separable on base composition, and that once that is removed by construction, pretraining helps but a 1D CNN beats the pretrained transformer<br>15. Built the FastAPI backend: JWT sign-in, roles with a permission catalogue, user administration, a read-only reader for the training run directory, and a promoter classifier loaded from Hugging Face at start-up<br>16. Built the Next.js dashboard: pretraining runs, scaling decisions, reference results, local-context ceiling, pretrained-vs-random comparison, live promoter prediction, and user and role administration, with a hand-written accessible SVG chart kit<br>17. Packaged the dashboard, API and model code into one Docker image with a GitHub Actions pipeline to Azure Container Registry and an Azure Web App<br>18. Wrote 80 automated tests, a 52-page project handbook, a teaching walkthrough, and the developer guide<br>19. Extended the audit to four external benchmarks (`iEnhancer-2L` Layers 1 and 2, and three `iDNA-MS` methylation sets) under label budgets of 100, 250, 500 and full, with an integrity-checked dataset fetcher so the splits can be reproduced<br>20. Established the project's central result: a 1-parameter GC threshold reaches 0.8148 AUROC on `iEnhancer-2L` Layer 1, above a published ensemble at 0.7704, and all 100 strong test enhancers occur verbatim in the training set, reproduced from a second independently maintained public redistribution and confined to exact duplicates by an 8-mer Jaccard sweep<br>21. Quantified the consequence by retraining on deduplicated versus unmodified splits across five seeds, showing the inflation is capacity-dependent (+0.0033 at 67 parameters against +0.2654 at 264K) and reverses the apparent ranking of architectures in both directions<br>22. Added a 53.5M-parameter whole-genome comparator (`Nucleotide Transformer v2 50M`) and showed the pooled readout transfers across a 59-fold difference in model size<br>23. Reported the unfavourable results from the same protocol: negative transfer from chr22 pretraining at every label budget on two of three methylation benchmarks, and no measurable benefit on the third, against an architecturally identical scratch control<br>24. Wrote the journal report, the 16-slide examiner presentation with speaker notes, and an end-to-end explanatory document, and audited every citation against its source | |

---

## SECTION 4 : VIDEO OF SYSTEM MODELLING & USE CASE DEMO

> **Video link:** *to be added once recorded.*

Planned as two parts. **Part A** demonstrates the dashboard: the documented scaling record, the pretraining curves against the published plateau, the local-context ceiling and the open discrepancy it exposes, the pretrained-versus-random comparison, and live scoring of a DNA sequence. **Part B** explains how it works and what it found: the architecture and its fidelity check, the tokenisation ambiguity, why a 67-parameter regression was added as a control, what the k-mer-preserving shuffle does and why k=3 is the minimum order, the two measurement errors that had to be fixed, and the limits of what can be claimed at this scale.

---

## SECTION 5 : USER GUIDE

### [ 0 ] Review it without installing anything

Nothing below is needed to assess the work. Three things are already running:

| | Where | What it shows |
| :-- | :-- | :-- |
| **Live dashboard (Azure Web App)** | <https://noncoding-genome-llm.azurewebsites.net> | every result in this report, rendered from the run files, plus live scoring of a DNA sequence *(single Docker container via GitHub Actions → Azure Container Registry `mlprojectdocker.azurecr.io/noncoding-genome-llm:latest` → Azure App Service `noncoding-genome-llm`, Japan East + Neon PostgreSQL `p8dashboard`; allow ~30–60 s on B1 cold start)* |
| **Executed notebook** | [`research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb`](research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb) | the whole 14-part pipeline with its outputs and figures saved — data, architecture audit, pretraining curves, external enhancer/methylation audits, Nucleotide Transformer v2 comparator, and Hugging Face round-trip |
| **Published model** | <https://huggingface.co/Bharathikannan/logo> | the weights the live dashboard serves, with a model card stating what the model is not |

Sign-in for the dashboard is by invitation (self-registration is disabled in production); reviewer credentials are provided separately in the submission package (`submission/README.md`, gitignored). See [`DEPLOY.md`](DEPLOY.md) for full Azure deployment details.

### [ 1 ] Run the dashboard on your own machine

You need **Python 3.12+**, **Node.js 22+**, and a PostgreSQL you can reach.

> $ git clone &lt;this repository&gt;

> $ cd p8-dashboard

Start PostgreSQL (any instance will do; the schema is applied automatically at backend start-up):

> $ docker run -d --name p8-dash-pg -e POSTGRES_PASSWORD=devpassword -e POSTGRES_DB=p8dashboard -p 5432:5432 postgres:16-alpine

Backend:

> $ cd backend

> $ python -m venv .venv

> $ .venv\Scripts\python.exe -m pip install -r requirements.txt

> $ copy .env.example .env          (macOS/Linux: cp .env.example .env)

Then edit `backend/.env`: set `POSTGRES_PASSWORD`, generate a real `JWT_SECRET_KEY`, and set `FIRST_ADMIN_EMAIL` / `FIRST_ADMIN_PASSWORD`. Leave `P8_RUNS_DIR` blank unless the training runs live somewhere other than `research/runs`, which is the default.

> $ python -c "import secrets; print(secrets.token_urlsafe(48))"      (a JWT_SECRET_KEY)

> $ .venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

In a second terminal:

> $ cd frontend

> $ npm install

> $ copy .env.example .env.local    (macOS/Linux: cp .env.example .env.local)

> $ npm run dev

> **Go to URL using web browser** http://localhost:3000 and sign in as the first administrator from `backend/.env`. Change that password on the account page straight away.

On first start the backend creates the `admin`, `user` and `researcher` roles and, if the users table is empty, the first administrator. Interactive API documentation is at http://localhost:8000/docs in development.

### [ 2 ] What to look at

| Page | What it shows |
|---|---|
| **Overview** | the best run at a glance, and the MLM accuracy curve against the published plateau |
| **Runs** | every run directory the backend can see, newest first, read from each run's own files |
| **Scaling decisions** | the published setup, what this run actually did, and the reason for each reduction — laid out to be printed and filed |
| **Promoter prediction** | paste or load a DNA sequence and score it; the card below states plainly what the model is and is not |
| **Reference results** | the paper's published figures, held as constants, with a note that they are quoted and not reproduced |
| **Local-context ceiling** | how much of a masked k-mer is predictable from its neighbours alone, and the open discrepancy with the paper |
| **Pretrained vs random** | the comparison that matters, with its fold spread shown rather than hidden |
| **Users / Roles** | administration: accounts, and roles as named sets of permissions |

Sign in as the first administrator to see every page. A `researcher` role (`p8:read`) sees the research pages and nothing administrative; a plain `user` can sign in and manage only their own account.

### [ 3 ] Reproduce the research

> $ cd research

> $ python -m venv .venv --system-site-packages

> $ .venv\Scripts\python.exe -m pip install -r requirements.txt

> $ .venv\Scripts\python.exe -I -m pytest tests/ -q        (52 tests; no download or GPU needed)

Build the benchmark, then run the full suite:

> $ .venv\Scripts\python.exe -I scripts/build_promoter_dataset.py --negatives shuffled --shuffle-order 3

> $ .venv\Scripts\python.exe -I scripts/run_baseline_suite.py --csv data/promoters_chr22_shuf3.csv --checkpoint runs/&lt;run&gt;/checkpoint.pt

`notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb` runs the whole pipeline end to end in one place — setup, EDA, architecture audit, pretraining, the ceiling analysis, the controlled comparison, the deployable classifier, a local inference playground, and export and publication to Hugging Face. Full details are in [`research/README.md`](research/README.md).

### [ 4 ] Deployment

```
GitHub (push to main)
   └─ GitHub Actions: build → Azure Container Registry → webhook → Azure Web App
Azure Web App (one Docker container)
   ├─ Next.js dashboard (port 3000)
   └─ FastAPI backend (127.0.0.1:8000, not published)
         ├─ PostgreSQL          users, roles, profiles
         ├─ P8_RUNS_DIR         training run JSON, mounted read-only
         └─ Hugging Face        the promoter classifier, downloaded at start-up
```

- The browser only ever talks to the Next.js origin; `/api/*` is rewritten server-side to FastAPI, so the session cookie is same-origin and `httpOnly` and **there is no CORS to configure**.
- **Model updates need no code change:** upload to Hugging Face, change `HF_REPO_ID` / `HF_REVISION` on the Web App, restart.
- Training runs are **not** baked into the image, and neither are weights.
- **Settings and secrets** are Web App configuration and GitHub secrets — never stored in this repository.

The one-time Azure and ACR steps, and the exact commands, are in [DEPLOY.md](DEPLOY.md).

---

## SECTION 6 : PROJECT REPORT / PAPER

### 6.1 Business problem background

Around 98% of the human genome does not code for protein, and that non-coding fraction carries most of the regulatory signal and most of the disease-associated variation. Interpreting it with supervised learning runs into a hard limit: labelled examples are expensive and scarce, so model capacity stops being the bottleneck long before data does. Earlier work bears this out — in a 2022 toxicity study, replacing a BiGRU with a transformer encoder did not improve accuracy, and the authors attributed that to dataset size rather than to the architecture.

Language modelling answers that limitation directly. Masked prediction needs no annotation, so the pretraining corpus is the whole genome rather than whatever has been labelled. LOGO is the demonstration that this works on DNA. The question this project asks is narrower and more practical: **when a benchmark says pretraining helped, how do you know it did?**

### 6.2 Project objectives & success measurements

| Objective | How this project meets it | How it is measured |
| --- | --- | --- |
| Reproduce the architecture faithfully | Rebuilt from the paper and supplement; tokenisation ambiguity resolved from the Text S1 worked example | Parameter counts against Supplementary Table S1 at k=3,4,5,6; the offset must not grow with vocabulary size |
| Scale honestly to available hardware | Every reduction from the published configuration recorded with its reason | A printable record: reference value, actual value, reason, row by row |
| Show the pretrained model learned something | Count-based local-context ceiling for masked-token accuracy | Model eval accuracy must exceed the ceiling a neighbour-only predictor achieves |
| Compare against appropriate baselines | Five arms on identical folds, including a 67-parameter composition control and a non-transformer CNN | Nested CV, per-fold LR selection on MCC, degenerate-fold count reported per arm |
| Establish what the benchmark actually measures | Four negative-set constructions, up to a k-mer-preserving shuffle that fixes composition by construction | The composition arm's AUROC across constructions |
| Study the effect of architecture, not match a number | Transformer against CNN on a benchmark where composition cannot win | AUROC gap at equal folds and equal tuning budget |

### 6.3 Data and preprocessing

**Pretraining corpus.** Human reference genome hg19, chromosome 22. Soft-masked bases are upper-cased and `N` runs handled explicitly; 1,000 bp windows give 34,886 windows (34.9 Mbp). Supplementary Text S1's scheme multiplies this k-fold by taking k starting offsets, giving 104,658 training items at k=3.

**Tokenisation.** k-mers over `{A,C,G,T,N}`, so the vocabulary is exactly 5^k — 125 at k=3, matching Table S1. Within a set the k-mers are **non-overlapping**; the k sets come from the k starting offsets. This is the reading the supplement's worked example forces, and it matters: overlapping k-mers share k−1 bases, so a neighbour contains the masked answer.

**Benchmark.** EPDnew promoters on chromosome 22 — 745 positives, 600 bp per Supplementary Text S2 — against an equal number of negatives. Four constructions were built and all four were measured:

| Negatives | How they are built | What they control for |
|---|---|---|
| Flanking | windows adjacent to each promoter | the paper's own construction |
| Random | random chr22 windows | nothing in particular |
| GC-matched | sampled to match the positive GC distribution | GC content only |
| **k-mer shuffled (k=3)** | each positive put through an Altschul–Erikson shuffle generalised to k | GC, CpG **and all 64 trinucleotide frequencies, exactly** |

Shuffled negatives are derived from a specific positive, so they are **grouped with it** and never split across folds. Skipping that produced an AUROC of 0.2372 — far below chance, which is only possible when a model that memorises a training positive is systematically wrong on its paired negative.

### 6.4 Project solution

Two stages, as in the paper.

**Stage 1 — pretraining.** Unlabelled chr22 → k-mer tokens → 15% masked (80-10-10) → ALBERT-style encoder (`L=2, E=128, H=256, A=8`, intermediate `4H`, factorised embedding, cross-layer sharing) → MLM head tied to the input embedding → cross-entropy at masked positions. NSP discarded.

**Stage 2 — fine-tuning.** The same encoder, initialised from stage 1, with a classification head on `[CLS]`. Gradients still reach the encoder, so this is fine-tuning rather than a frozen feature extractor; the frozen case is run separately as an ablation.

**The controls are the contribution.** Four of the five arms exist to make the fifth interpretable: a 1D CNN says whether a transformer is needed at all; random init says whether pretraining did anything; the frozen probe separates representation quality from fine-tuning capacity; and the 67-parameter composition regression says whether the task is about sequence at all.

### 6.5 Project implementation

| Layer | Choice | Why |
|---|---|---|
| Model code | PyTorch, `research/src/logo` | the published code targets CUDA 10, which does not support the available GPU |
| Serving | the backend imports the *same* `src/logo` package from the image | the model served can never drift from the model trained |
| Weights | Hugging Face, downloaded at start-up on a background thread | no weights in the image; the API answers while loading |
| Backend | FastAPI + asyncpg + PostgreSQL | roles are rows, re-read on every request, so changes take effect immediately |
| Frontend | Next.js, server-side `/api/*` rewrite | same-origin `httpOnly` session cookie, no CORS |
| Charts | hand-written SVG, no chart library | one y-axis always; a published figure is an annotation, never a series |
| Packaging | one Docker container, GitHub Actions → ACR → Azure Web App | the deployment path is proven on a previous project |

### 6.6 Project performance & validation

**Architectural fidelity** (Supplementary Table S1):

| k | vocab (5^k) | this implementation | Table S1 | difference |
|---|---|---|---|---|
| 3 | 125 | 938,754 | 939,786 | −1,032 (−0.11%) |
| 4 | 625 | 1,003,254 | 1,004,286 | −1,032 (−0.10%) |
| 5 | 3,125 | 1,325,754 | 1,326,786 | −1,032 (−0.08%) |
| 6 | 15,625 | 2,938,254 | 2,939,286 | −1,032 (−0.04%) |

The offset is **constant**. Every vocabulary-scaled tensor must be exactly right or it would grow with k; the residual is one small fixed sub-module the paper does not enumerate.

**Pretraining.** 9,000 steps on chr22, eval MLM accuracy **0.154**. A count-based predictor that sees both neighbouring k-mers tops out at **0.131** under the paper's non-overlapping scheme, so the model is using more of the window than its immediate neighbours. Under *overlapping* stride-1 tokenisation the same ceiling is **1.000**, because adjacent tokens share k−1 bases — an open discrepancy with the paper's reported 0.894 plateau that the text does not give enough detail to settle.

**The benchmark, across three negative-set constructions** (10-fold nested CV, AUROC):

| Negatives | Composition (67 params) | LOGO random init | LOGO pretrained FT | 1D CNN (264k) |
|---|---:|---:|---:|---:|
| Flanking (Text S2) | — | 0.8896 | 0.8926 | 0.9058 |
| GC-matched | 0.7371 | 0.6937 | 0.7542 | 0.7592 |
| **k=3 shuffled** | **0.5000** | 0.5231 | **0.6873** | **0.8960** |

Three things to read from that table:

1. **The composition column collapses to chance.** That is not an empirical finding, it is a guarantee: the k=3 shuffle preserves GC, CpG and all 64 trinucleotide frequencies by construction. A k=2 shuffle is not enough — it leaves trinucleotide structure free to drift, and a composition classifier reading 3-mers scores *better* on it than on the paper's own negatives. Preserving 4-mers adds nothing, because any 4-mer-preserving shuffle preserves 3-mers as a side effect.
2. **Pretraining helps, but only once the shortcut is gone.** Random → pretrained on shuffled negatives is 0.5231 → 0.6873, with MCC 0.0355 → 0.2606 and degenerate folds 9/10 → 0/10. On GC-matched negatives the same gap sat inside a composition baseline scoring 0.7371 and was not trustworthy.
3. **A CNN beats the pretrained transformer, by 0.21 AUROC, with 29% of the parameters.** The signal that survives 3-mer matching is local positional motif structure, and convolution has the right inductive bias for it. At this scale — chr22 alone, 9,000 steps, MLM accuracy 0.154 — the encoder has not learned enough to compete on it.

**A trap in these numbers, stated because it is easy to fall into.** On the shuffled dataset a constant all-positive predictor scores F1 = 2/3 exactly, which outranks three of the four real arms. The composition arm's `0.6667 ± 0.0000` is that constant, and random-init's `0.6713` is the same artefact. **F1 is unusable on that dataset; AUROC and MCC are not.** For the same reason the suite's "pretrain gain vs random" column in the label-scarcity table is negative at every budget and means nothing there.

**Against the supervisor's four conditions:**

| Condition | Status |
|---|---|
| Architecture faithful to the essential design principles | **Met** — Table S1 to within 0.11%, with a vocabulary-independent residual |
| Computational constraints and scaling decisions clearly documented | **Met** — a printable per-row record of every reduction and its reason |
| Appropriate comparisons against published results or relevant baselines | **Met** — five arms, nested CV, degenerate-fold detection, three negative-set constructions |
| Focus on the effects of architectural changes over matching performance | **Met** — the CNN-versus-transformer result on a benchmark where composition cannot win |

**Engineering validation.** 52 automated tests, no download or GPU required. They pin the Text S1 worked example, the vocabulary-independence of the parameter offset, composition preservation of the shuffle at k=2,3,4, and that grouped folds never split a pair.

### 6.7 Project conclusions: findings & recommendations

**Findings.**

1. The published promoter benchmark, as Supplementary Text S2 constructs it, is **largely separable on base composition**. A 67-parameter logistic regression is competitive with every network on it. Any claim about representation quality measured on that benchmark is confounded.
2. Removing the shortcut **by construction** rather than by sampling is what makes the question answerable, and k=3 is the minimum sufficient order.
3. With the shortcut gone, **pretraining shows a clear benefit** — the first unambiguous one in this project.
4. **A small CNN still beats the pretrained transformer decisively** at this scale. That is an architectural effect, and it is the project's most useful negative result.
5. Two measurement errors and one fold-leakage defect each produced a confident, plausible, wrong number before being caught. Each was caught by a check, not by inspection.

**Recommendations for the next stage.**

- **Hybrid local/long-range architectures** are now the best-motivated extension, and the motivation is measured rather than chosen from a list: a convnet beats the transformer by 0.21 AUROC on exactly the local motif structure a hybrid is meant to capture.
- **Extend to the enhancer and DNA-methylation tasks** from the supervisors' prior work, which is where a contribution beyond re-implementation lies.
- **Re-emit the label-scarcity curve with MCC.** Whether the AUROC gain converts into label efficiency is currently untested, because that curve records F1 only.
- **Do not scale up first.** Nothing here is limited by compute in a way more steps would fix; the limits that bind are the benchmark's difficulty and what a 2-layer encoder trained on one chromosome can represent.

### 6.8 Mapping of system functionalities to the module

| Module topic | Where it appears |
|---|---|
| Self-supervised / masked language modelling | stage 1 pretraining, 15% masking with 80-10-10 |
| Transformer architecture and attention | the ALBERT-style encoder, factorised embeddings, cross-layer parameter sharing |
| Transfer learning and fine-tuning | stage 2, with a frozen-encoder probe as the ablation |
| Model evaluation and experimental design | nested CV, per-fold LR selection on MCC, degenerate-fold detection, group-aware folds |
| Baselines and controls | the 1D CNN and the 67-parameter composition regression |
| Deployment and MLOps | Hugging Face model registry, one Docker image, GitHub Actions → ACR → Azure Web App |
| Full-stack system engineering | FastAPI, PostgreSQL, Next.js, JWT sessions, role-based authorization |

### 6.9 Individual project report

The journal report is at [`research/docs/P8_JOURNAL_REPORT.md`](research/docs/P8_JOURNAL_REPORT.md), built to Word in three layouts:

| File | Layout |
| :--- | :--- |
| [`P8_Research_Report.docx`](research/docs/P8_Research_Report.docx) | Double-column research-article layout — the submitted report |

Rebuild it from the markdown with `node research/scripts/build_journal_docx_elsevier.js research/docs/P8_JOURNAL_REPORT.md research/docs/P8_Research_Report.docx`.

Two companion documents sit alongside it: [`P8_PROJECT_EXPLAINED.md`](research/docs/P8_PROJECT_EXPLAINED.md), an end-to-end explanation of the work written to be defended from, and [`P8_EXAMINER_PRESENTATION.pptx`](research/docs/P8_EXAMINER_PRESENTATION.pptx), 16 slides with speaker notes.

### 6.10 References

1. Yang, M. *et al.* (2022) Integrating convolution and self-attention improves language model of human genome for interpreting non-coding regions at base-resolution. *Nucleic Acids Research* **50**(14):e81. [doi:10.1093/nar/gkac326](https://doi.org/10.1093/nar/gkac326)
2. Lan, Z. *et al.* (2020) ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. *ICLR 2020.*
3. Devlin, J. *et al.* (2019) BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019.*
4. Altschul, S.F. and Erikson, B.W. (1985) Significance of nucleotide sequence alignments: a method for random sequence permutation that preserves dinucleotide and codon usage. *Molecular Biology and Evolution* **2**(6):526–538.
5. Dreos, R. *et al.* (2015) The Eukaryotic Promoter Database: expansion of EPDnew and new promoter analysis tools. *Nucleic Acids Research* **43**:D92–D96.

---

## SECTION 7 : MISCELLANEOUS

### research — code, runs and result tables

| Path | What it contains |
| --- | --- |
| [`research/src/logo/`](research/src/logo) | the model: tokeniser, encoder, heads, data pipeline, training loop, evaluation, the CNN baseline |
| [`research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb`](research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb) | the whole pipeline in one notebook, through to Hugging Face publication; assumes the repo is already checked out |
| [`research/scripts/`](research/scripts) | CLIs: pretrain, finetune, build the promoter dataset, run the baseline suite, analyse the MLM ceiling |
| `research/runs/<run>/baseline_suite*.md` | every arm with F1, AUROC, AUPRC, Sn/Sp/Acc/MCC, degenerate-fold count and wall-clock, per negative-set construction |
| `research/runs/<run>/scaling_decisions.json` | the documented scaling record the dashboard renders |

### Documentation

- [`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md) — dashboard architecture, local setup, authorization model, chart conventions, and how to test a change.
- [`research/README.md`](research/README.md) — the research half: fidelity, tokenisation, scaling decisions, and an honest status of every number.
- [`DEPLOY.md`](DEPLOY.md) — the one-time Azure and ACR steps, and the exact deployment commands.

### Data sources and licences

Human reference genome hg19 (UCSC) and EPDnew promoter annotation are used under the terms on their own pages, for research and education only, with attribution. **Reference figures from Yang et al. 2022 are quoted for orientation and are not reproduced** — this model is trained on chromosome 22 at a fraction of the published scale, so its numbers are not comparable to the paper's and are never presented as such. Course-supplied briefing material is deliberately excluded from this repository because its copyright is not ours to grant.

---

**This project is part of the Practice Module of the MTech in Artificial Intelligence Systems, offered by [NUS-ISS](https://www.iss.nus.edu.sg "Institute of Systems Science, National University of Singapore"), in collaboration with the Department of Biomedical Informatics, Yong Loo Lin School of Medicine, NUS.**
