# 29. Decisions log

A handover document that lists only *what* exists forces the next person to
re-derive *why*. These are the decisions that would otherwise look arbitrary,
each with the reasoning available at the time and what would change it.

### Architecture

| Decision | Why | What would change it |
|---|---|---|
| PyTorch, not the published TensorFlow | approved in writing; the released code targets a CUDA release predating this hardware | nothing — approval is on record |
| k = 3 for all runs | smallest vocabulary, fastest to a usable checkpoint, highest per-token signal at low data | a larger corpus; the paper's own results are at k = 5 |
| `L = 2`, `E = 128`, `H = 256`, `A = 8` | the paper's values; fidelity condition | never, while this is a reproduction |
| Keep `token_type_embeddings` though unused | the parameter count must match Table S1 | abandoning the fidelity check |
| post-LayerNorm | matches BERT/ALBERT | going deeper than ~6 layers, where pre-LN trains more stably |
| Non-overlapping k-mers | Supplementary Text S1's worked example | new evidence about the pretraining corpus specifically |

### Data

| Decision | Why | What would change it |
|---|---|---|
| chr22 only | the only genome file kept on disk; keeps the whole pipeline reproducible from an 11 MB FASTA; puts the task in the label-scarce regime | the corpus-scaling study, which needs more chromosomes by design |
| 600 bp windows, −200..+400 | Supplementary Text S2, quoted verbatim in the builder | nothing |
| Flanking negatives as the default | Text S2; random negatives make the task too easy | nothing — but see the next row |
| GC-matched negatives added | flanking negatives are *still* separable on GC at AUROC 0.847 | dinucleotide-shuffled negatives would supersede this |
| No TATA+/TATA− split | EPDnew's files carry no TATA flag; a strict match fires on 2.7% against the paper's implied 12.6%; chr22 yields three | obtaining EPD's own PWM calls |
| `--max-n-fraction 0.0` | chr22 is 32% N; predicting `NNN` is free accuracy | testing hypothesis 1 of §16.5, which needs it relaxed deliberately |

### Protocol

| Decision | Why | What would change it |
|---|---|---|
| Nested CV | §22.2 — the outer fold must not choose the stopping epoch | nothing |
| LR selected per fold, ranked on MCC | §22.1 and §22.3 — a fixed LR starves one arm, and F1 cannot see degeneracy | nothing |
| 10 outer folds full, 5 at each budget | the budget sweep is five runs deep already; 10×5 was too slow on one GPU | more compute |
| Composition arm permanent | §22.4 — the control that was missing | nothing |
| Report gain against fold spread | an effect smaller than its noise has not been measured | more folds, which would shrink the spread honestly |
| Seed 42 everywhere | reproducibility; two arms must see the same folds | a multi-seed study, which is the right next step for the spread |

### Engineering

| Decision | Why | What would change it |
|---|---|---|
| Backend imports `logo` from the training project | one definition of the model; no train/serve drift | nothing |
| CPU-only inference | 4 MB model, milliseconds per window; a GPU SKU for the web tier buys nothing | a much larger model |
| HF first, local file fallback | the Hub is the source of truth, but local dev and tests must work offline | nothing |
| HF upload not automated | publishes publicly, needs the user's own token | the user choosing to automate it themselves |
| Azure specified but not applied | the credentials and subscription are the user's | the user running `DEPLOY.md` |
| Comparison chart draws 2 of 5 arms | five categorical hues do not separate safely on one surface (§24.5) | a different encoding, e.g. small multiples |

---

# 30. Handover

## 30.1 If you are picking this up

Do these five things, in order, before changing anything.

1. **Run the tests.** `pytest tests/ -q`. 41 should pass in two to three minutes. If
   any fail, stop and read which — they encode the fidelity claims, and a
   failure means something in Parts III or IV is no longer true.
2. **Read chapter 22.** It is twenty minutes and it will stop you repeating
   any of the five.
3. **Read `runs/chr22-3mer-long/baseline_suite_paper.md`.** That is the current
   result. Everything in chapter 21 comes from it.
4. **Run the trace in §19.8.** You will see a correct pipeline give a wrong
   answer for an understandable reason, which is the fastest way to internalise
   what this project actually found.
5. **Check §27.3** for what is known-wrong before you trust any artifact.

## 30.2 Things that will bite you

> !!**Never run pytest while a GPU job is training.** The tests touch CUDA.
> Doing this once killed an hour-long benchmark run midway, with no error in
> the log — the process simply stopped producing output.

> !!**Never launch a second training job onto the same output paths.** Two
> suites ran concurrently for over an hour during this project before being
> noticed. They were writing the same JSON files; the surviving file was
> whichever finished last. The results were recoverable only because the
> per-arm elapsed times differed enough to identify which run wrote the file.
> Check for a live process before relaunching, not just for output.

Less dramatic, but still worth knowing:

- `encode()` returns a `List[int]`, not a dict (§5.5).
- `strict=False` on `load_state_dict` will silently load nothing if the key
  prefixes are wrong (§18.2).
- `data/promoters_*.csv` and `runs/` are gitignored. They are reproducible from
  the scripts; do not expect them in a fresh clone.
- `docs/*.pdf` is gitignored because the course-supplied briefing PDFs live
  there. This handbook's own PDF is therefore not tracked — regenerate it with
  the command in Appendix C.

## 30.3 The shortest path to a contribution

If you have a week:

**Days 1–2.** Dinucleotide-shuffled negatives (§28.2). One new `--negatives`
mode in `build_promoter_dataset.py`, following the structure of
`sample_negatives_gc_matched`. Then one suite run. The deliverable is a
composition ceiling for the new dataset, and the question it answers is whether
*any* of these models does sequence structure rather than composition.

**Day 3.** Hypothesis 1 of §16.5 — relax `--max-n-fraction`, re-measure the MLM
ceiling, and see how much of the gap to 0.894 N-runs account for. This is a
one-flag experiment on code that already exists.

**Days 4–5.** Multi-seed repeats of the paper-faithful suite. The fold spread
is currently ~0.04 and the effect is ~0.017; three seeds would tell you whether
the spread is irreducible or an artifact of one fold assignment. This is the
cheapest route to a result with real power.

**Days 6–7.** Write it up. See §28.1.

What **not** to spend the week on: architecture variants. Until the composition
ceiling is meaningfully below the models, an architectural difference is noise
around a ceiling that has nothing to do with architecture.

## 30.4 Where everything lives

| You want | Look at |
|---|---|
| The model | `src/logo/model.py`, chapter 12 |
| Tokenisation | `src/logo/tokenizer.py`, chapters 6 and 11 |
| The training loops | `src/logo/train.py`, §5.6 and chapters 15 and 18 |
| The dataset | `scripts/build_promoter_dataset.py`, chapter 17 |
| The benchmark | `scripts/run_baseline_suite.py`, chapter 21 |
| Current results | `runs/chr22-3mer-long/baseline_suite_paper.md` |
| What is wrong | §27.3 |
| What to do next | chapter 28 |
| Why something is the way it is | chapter 29 |
| The deployment steps | `DEPLOY.md` at the repository root |

## 30.5 A closing note on the result

This project set out to test whether a small-corpus genome language model
reproduces the *shape* of the paper's label-scarcity effect. It does not — and
the most valuable part of the work turned out to be establishing *why that
question could not be answered on this benchmark*.

Two measurement errors had to be fixed before any number meant anything, and a
control had to be added that nobody had thought to run. The benchmark then
turned out to be largely solvable by a two-coefficient regression, which means
no architectural comparison on it could have been informative no matter how
carefully it was run.

That is a real finding, it is defensible, and it is more useful to the next
person than a positive number would have been. Report it as the result.
