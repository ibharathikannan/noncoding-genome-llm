---
title: LOGO in PyTorch — A Complete Project Handbook
subtitle: From tensors to a deployed model. The PyTorch and transformer background, the architecture line by line, the pipeline, the measurements and the mistakes — and a method for reading and improving on any research paper.
eyebrow: P8 · NUS-ISS Practice Module
running_head: P8 Handbook
running_foot: LOGO in PyTorch — Project Handbook
meta_project: P8 — Interpretation of the non-coding genome using deep learning and a large language model
meta_institution: NUS Institute of Systems Science, MTech in Artificial Intelligence Systems
meta_supervisors: A/Prof Chua Chin Heng Matthew (NUS), with A/Prof Nguyen Quoc Khanh Le (Taipei Medical University)
meta_reference: Yang, M. et al. (2022), Nucleic Acids Research 50(14):e81, doi:10.1093/nar/gkac326
meta_repository: p8-dashboard/research
meta_generated: 4 December 2026
---

# About this handbook

This document is the complete record of a from-scratch PyTorch re-implementation
of **LOGO**, a lightweight ALBERT-style language model of the human genome,
scaled to run on a single 8 GB laptop GPU. It is three things at once, and it is
worth saying which is which before you start.

**It is a tutorial.** Parts II to IV assume you can program but have never built
a transformer. Every concept — a tensor, autograd, an embedding, attention — is
introduced immediately before the code in this repository that uses it, so that
by the end of Part IV you are not learning PyTorch and LOGO separately; you are
reading the project's own source and understanding it.

**It is a project report.** Parts V and VI state what was measured, under what
protocol, with what result, and what is still wrong. The headline findings are
*negative*, and there are two of them. On the benchmark as the paper's own
Text S2 constructs it, the pretrained model does not clearly beat a
67-parameter logistic regression — because the task is largely separable on
base composition. On a control where composition is at chance by construction,
pretraining does help (AUROC 0.5231 → 0.6873), but a 264k-parameter 1D CNN
beats the 906k-parameter pretrained encoder by 0.21 AUROC. Both are reported
plainly, because a negative result you can defend is worth more than a positive
result you cannot — and because two separate measurement errors had to be found
and fixed before the sign of either could be trusted at all.


**It is a method.** Part VII generalises. The traps in Part V were not exotic;
they are the ordinary ways a careful person gets a confident wrong number, and
each is stated so it transfers to work that has nothing to do with genomics.

## Who should read what

| If you are… | Read |
|---|---|
| New to PyTorch and transformers | Parts II–IV in order, doing the exercises |
| Reviewing the science | Part I ch. 2, then Parts V and VII |
| Picking the project up to continue it | Part I ch. 3, Part VI, then ch. 30 |
| Looking for the honest status | Chapter 27, and nothing else is needed |
| Verifying a claim rather than reading one | Appendix F, then run the test suite |
| Learning to read papers | Part VII, which stands alone |

## Conventions

Code references name a file and a symbol — `src/logo/model.py :: LogoLayer` —
rather than line numbers, which drift. Paths are relative to `research/` unless
stated otherwise. Commands are PowerShell, since the project was developed on
Windows.

**Try this** boxes are exercises. Do them. Reading about a tensor and printing
one are different activities, and the difference is the whole of learning this
material.

Where this implementation **disagrees with the paper**, or where something here
**was wrong and got fixed**, it is called out explicitly rather than quietly
corrected. Those passages are deliberately the most detailed in the document.

## A note on the numbers in this document

Every figure quoted here was produced by the code in this repository and can be
regenerated. Where a number comes from the paper rather than from this project
it is labelled *reference* and cited to its table. Where a number is superseded
by a later run, the superseded value is shown alongside the current one rather
than deleted, because the difference between them is usually the most
instructive part.

One caveat applies throughout: this is **not a reproduction** of the paper's
results. The corpus is one chromosome rather than a genome, the pretraining is
9,000 steps rather than many epochs, and the hardware is a single laptop GPU
rather than four V100s. Chapter 10 records every such deviation with its reason.
The question this project can answer is *what does this architecture do at this
scale*, not *does the published number replicate*.
