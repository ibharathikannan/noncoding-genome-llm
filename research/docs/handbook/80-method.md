# Part VII · Method, status, and what comes next

# 26. How to read a research paper

Using LOGO as the worked example throughout. Nothing in this chapter is
specific to genomics.

## 26.1 Read in this order

**1. Abstract and figures.** What is claimed, and what evidence is offered for
it? Figures carry the argument; the prose usually just narrates them.

**2. The tables you will have to match.** Parameter counts, dataset sizes,
headline metrics. These are your acceptance criteria, and identifying them
early changes what you build.

**3. The supplement.** This is where reproducibility actually lives, and it is
routinely skipped. For LOGO, Supplementary Text S1 (tokenisation), Text S2
(dataset construction) and Tables S1 / S5 / S7 determined almost every
implementation decision in this project. The supplement was not available when
the work was scoped, and obtaining it changed the design — the window size, the
negative-sampling strategy and the tokenisation reading all came from it.

**4. Methods, last**, once you know what you are looking for. Read cold, a
methods section is a list of facts with no indication of which ones matter.

## 26.2 Extract three lists

**Facts to match exactly.** Architecture, vocabulary construction, window size,
masking rate. Non-negotiable and usually cheap to verify.

**Ambiguities to resolve and record.** "kmer-1-stride" was this project's.
Write down the reading you chose, the evidence for it, and what the alternative
would have implied. This project's tokeniser docstring plus
`test_supplementary_text_s1_worked_example` are that done properly — and §6.2
documents what happened when a *second* file recorded the opposite conclusion.

**Deviations you are forced into.** One chromosome instead of a genome; one
8 GB GPU instead of four V100s. Record each with its reason, in a machine-readable
file if you can. The dashboard's *Scaling decisions* page exists to make that
record printable, because a supervisor will ask and "it wouldn't fit" is not an
answer on its own.

## 26.3 Verify cheaply before you verify expensively

Order your checks by cost. Most people start at step 5 and debug backwards.

| # | Check | Cost | Catches |
|---|---|---|---|
| 1 | Parameter counts against the paper's table | seconds | most architecture errors |
| 2 | A worked example from the supplement | seconds | tokenisation and preprocessing |
| 3 | Overfit a tiny set | minutes | a training loop that cannot learn at all |
| 4 | Loss decreases on learnable data | minutes | optimiser and objective wiring |
| 5 | Full pretraining | hours to days | everything else |

Step 3 deserves emphasis. `test_model_can_overfit_a_tiny_set` trains on ten
examples until it memorises them. A model that *cannot* memorise ten examples
has a bug — a detached gradient, a frozen parameter, a mis-wired loss — and no
amount of learning-rate tuning will fix it. It is the single most valuable test
in the suite and takes under a second.

## 26.4 Separate "not reproduced" from "could not reproduce"

This project's promoter numbers are **not a reproduction** of Table S7:
different k, different corpus, different scale, and chr22 yields three TATA+
promoters so the paper's headline split is impossible to construct.

Saying that plainly is not weakness. It is what makes the rest of the report
trustworthy. A reader who finds one overstated claim will discount every other
claim in the document, and they will be right to.

The distinction matters in both directions. "We did not attempt this" and "we
attempted this and failed" carry entirely different information, and conflating
them — in either direction — misleads.

## 26.5 How to improve on a paper

The most valuable contribution is rarely a better score. In practice it is
usually one of four things, and this project stumbled into three of them:

**A missing control.** The GC-content baseline of §22.4 is the example. If a
published benchmark is separable by a trivial feature, that is worth reporting
on its own, and it recontextualises every result anyone has published on that
benchmark.

**A measurement artifact.** The test-fold peeking of §22.2 inflated a weak arm
by +0.145 and a strong one by +0.050. Protocol errors of this kind are common,
rarely looked for, and almost never reported.

**An unexplained number.** The flat 0.894-across-k of §16.4 is a real puzzle
with three cheap, testable explanations. "What does masked-token accuracy on a
genome actually measure?" is a legitimate paper, and nobody has written it.

**An honest negative result, properly controlled.** Which is what this project
has.

## 26.6 A checklist

Before you believe your own result:

1. Did every arm actually converge? Check for collapsed folds explicitly.
2. What data chose your hyperparameters, your stopping point, your threshold?
3. Is your guard against failure capable of detecting the failure you have?
4. What does the dumbest possible baseline score?
5. Do the weights in your saved artifact reproduce the number you reported?
6. Is your effect larger than your fold-to-fold spread?
7. Have you stated what you did *not* do, as plainly as what you did?

---

# 27. Status

## 27.1 Done and trustworthy

- **Architecture.** Within 0.11% of Table S1 at k = 3,4,5,6 with a constant,
  vocabulary-independent offset. Cross-layer sharing, factorisation,
  padding-invariance and frozen-encoder behaviour all tested. 52 tests pass.
- **Tokenisation.** Matches the paper's own worked example, test-pinned.
- **Stage 1.** Runs end to end on real hg19 chr22; 0.154 eval MLM accuracy,
  above the 0.131 local-context ceiling.
- **Stage 2.** Five arms on identical folds, including two controls that could
  plausibly win.
- **Dataset.** 600 bp windows per Text S2 with a 99.2% coordinate self-check,
  plus GC-matched negatives that take GC rank AUROC to exactly 0.500.
- **Evaluation protocol.** Nested CV, per-fold LR selection ranked on MCC,
  four-condition degeneracy detection. Zero degenerate folds in the final
  paper-faithful run; on the GC-matched set the random-init arm posted 3/10,
  which is reported in §21.3 rather than averaged over.
- **Dashboard.** Runs locally end to end; refuses to call a sub-noise gain a
  win.

## 27.2 Not done

- **Hugging Face upload** — the user's own token, deliberately not automated.
- **Azure deployment** — specified, never applied.
- **Notebook outputs** cleared and not yet regenerated against the corrected
  pipeline.
- **The three MLM-discrepancy experiments** of §16.5 — all cheap, all untested,
  each potentially publishable.
- **Reverse-complement corpus doubling.** Text S1 uses both strands; only
  on-the-fly augmentation (`--rc-prob`) is implemented.
- **Chromatin-feature and variant-prioritisation heads.** The variant path
  additionally needs HGMD, which is commercially licensed.

## 27.3 Known-wrong, needs fixing

1. **The deployed classifier** was trained on the superseded 300 bp
   random-negative dataset, where GC alone scores 0.7993. It should be
   retrained on the paper-faithful or GC-matched set and redeployed.
2. **The classifier artifact's metadata** was corrected in place once (§22.5);
   the original reading is preserved under
   `validation_as_recorded_during_training`. The weights are still the old
   dataset's.
3. **Superseded suite outputs** remain in the run directory alongside the
   current ones. They are kept on purpose — the difference between them is
   chapter 22 — but they are not labelled in the filenames, which is a trap for
   a future reader.

---

# 28. Where to focus

In order of value per hour.

## 28.1 Write the negative result up as the result

The measurement is done and the protocol is defensible, and across three
negative-set constructions it tells one story: *"on the benchmark as published
no arm clearly beats a 67-parameter composition baseline, because the task is
separable on base composition; on a control that removes that separability by
construction, pretraining helps clearly — and a 264k-parameter CNN still beats
the 906k-parameter pretrained encoder by 0.21 AUROC."* That is an interesting,
defensible finding, and it is precisely what the brief's "appropriate
baselines" condition was asking for. The composition control is what makes it
sayable at all.


Resist the urge to keep running experiments until a positive number appears.
That urge is how both measurement errors in chapter 22 got in.

## 28.2 Harder negatives

GC-matching removed the GC shortcut, but the composition ceiling on the matched
set is still **0.6823** against the best arm's **0.6964**. The gap is one F1
point.

**Dinucleotide-shuffled negatives** would hold *all* dinucleotide frequencies
fixed, forcing the task onto sequence *organisation* rather than composition.
This is the single change most likely to make the benchmark informative, and it
is a design decision worth making deliberately rather than drifting into. It is
also a self-contained piece of work: one new `--negatives` mode, one suite run.

## 28.3 Explain the 0.894

Three testable hypotheses (§16.5), all cheap on existing code, any of which
would be a contribution. Start with N-runs, since chr22 is 32% N and the
measurement is a one-line change to the window filter.

## 28.4 More pretraining before more architecture

At 0.154 MLM accuracy there may simply not be much representation to transfer.
Scale — more chromosomes, more steps — is more likely to move the downstream
result than architectural changes, and it is also the planned corpus-scaling
study, so the work serves two purposes.

## 28.5 Retrain and redeploy the classifier

On the paper-faithful or GC-matched dataset, so that the deployed artifact and
the reported science describe the same task.

### What not to do

**Do not tune the architecture against the current benchmark.** Until the
composition ceiling is meaningfully below the models, any architectural
difference you measure is noise around a ceiling that has nothing to do with
architecture. Focus areas 2 and 4 both have to land before architecture search
means anything.
