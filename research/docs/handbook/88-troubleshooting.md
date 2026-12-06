# 31. Troubleshooting

Errors and symptoms actually met during this project, with what each turned out
to mean. The pattern worth noticing: the ones that raise are easy, and the ones
that produce plausible output are the expensive ones.

## 31.1 Errors that raise

| Symptom | Cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (32x256 and 128x256)` | a `Linear` given the wrong input width — usually `E` where `H` was expected, or the projection of §7.4 skipped | print shapes at each stage of the forward pass |
| `Expected all tensors to be on the same device` | something built on the CPU after the model moved to CUDA; typically a mask or position index created inside `forward` | pass `device=` when constructing, as `LogoLayer.forward` does for its bias |
| `CUDA out of memory` | batch too large for 8 GB | reduce `--batch-size` and raise `--grad-accum` to keep the effective batch |
| `TypeError: list indices must be integers` | `encoded["input_ids"]` — this tokeniser returns a `List[int]` | follow `SequenceClassificationDataset.__getitem__` |
| `AttributeError: 'NoneType' object has no attribute 'eval'` | every learning-rate candidate on a fold was degenerate, so selection chose nothing | the `best_model is None` guard of §20.4 — already fixed, but the shape of the bug recurs |
| `RuntimeError: encoder weights missing from checkpoint` | key-prefix mismatch on `from_pretrained_encoder` | **this is the guard working.** Check the checkpoint is from `pretrain.py` and the `k` matches |
| `view size is not compatible with input tensor's size and stride` | a `view` after a `transpose` without `.contiguous()` | see the merge step in §12 |

## 31.2 Symptoms that do not raise

These are the ones that cost days.

**Loss flat from step one.** Learning rate too low, or gradients not reaching
the parameters. Check in that order: lower the LR by 10× and see if anything
changes (if not, the LR is not the issue), then confirm `p.grad is not None`
for a parameter you expect to train. A frozen encoder that should not be frozen
produces exactly this.

**Loss becomes `nan`.** Learning rate too high, or a `log(0)` somewhere. Lower
the LR first; it is almost always that. Gradient clipping (§5.6) bounds the
damage but will not save you from a rate that is wrong by an order of
magnitude.

**Metrics noisy and slightly pessimistic.** `model.eval()` not called, so
dropout is still active during evaluation (§5.4). Nothing raises; the numbers
are merely wrong.

**Validation better than training.** Also usually dropout — the training
metric includes it, the validation metric does not. Normal in small doses;
suspicious if the gap is large.

**F1 exactly 0.667 on a balanced set.** The model is predicting everything
positive. §22.3. Check MCC, which will be ≈ 0.

**Every fold identical to four decimal places.** The model has collapsed to a
constant predictor, or the folds are not actually different. Check the fold
assignment and the per-fold confusion matrices.

**An improvement that is suspiciously clean.** Before celebrating, run the
checklist of §26.6. Both of this project's reversed results looked clean.

## 31.3 Environment and tooling

**`winget install` fails with exit 1602.** The MSI needs elevation and it was
declined. Work around it rather than requiring the tool; this project does not
depend on `gh` for that reason.

**WeasyPrint reports "could not import some external libraries".** On Windows
it needs a GTK runtime that is not installed. `docs/build_pdf.py` uses headless
Chrome through puppeteer-core instead, which is already on the machine.

**A `/tmp/...` path fails from the Bash tool.** Git Bash translates those paths
for Windows programs only in arguments, not inside scripts or heredocs. Use a
drive path (`C:/...`) or pass the path as an argument.

**Registration rejects an `@example.test` address.** The email validator treats
`.test` as reserved. Use `@example.com`.

**A background job's output file is empty and stays empty.** Python buffers
stdout when not attached to a terminal. Run with `python -u`, or redirect to a
file the process flushes. An empty log is *not* evidence the job died — check
for the process.

## 31.4 Two process failures worth naming

Both happened here, both wasted more time than any code bug.

**pytest killed a benchmark.** The tests touch CUDA. Running them while an
hour-long GPU job was in flight stopped that job with no error in its log — the
output simply ended. The symptom looked exactly like a hang.

**A duplicate job raced the real one.** A background chain assumed dead was
alive, and a replacement was launched onto the same output paths. They competed
for the GPU for over an hour. The surviving JSON was whichever finished last.

The results were recoverable only because the per-arm elapsed times differed
enough to identify which run had written the file — contention inflated one
run's timings from 474 s to 1,107 s for the same arm, which made the
attribution unambiguous. That was luck. The lesson is to check for a live
process before relaunching, and to never have two writers for one path.

## 31.5 How to debug a model that trains but is wrong

In order, because each step is cheaper than the next:

1. **Can it overfit ten examples?** If not, the bug is in the loop, not the
   data. `test_model_can_overfit_a_tiny_set` does this in under a second.
2. **What does a trivial baseline score?** If it matches your model, the
   problem is the task, not the model (§22.4).
3. **Did every arm converge?** Check per-fold metrics for degeneracy, not just
   the mean (§20.6).
4. **What chose your hyperparameters?** If the answer is "the data I am
   reporting on", stop and fix that first (§22.2).
5. **Do the saved weights reproduce the reported number?** Re-measure the
   artifact, do not re-read the log (§22.5).
6. **Trace one example by hand.** §19 is this done in full, and it found a
   real explanation for a real error in four printed lines.
