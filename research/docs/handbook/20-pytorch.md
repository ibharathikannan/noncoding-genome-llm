# Part II · Foundations

# 5. The PyTorch you actually need

You do not need all of PyTorch. You need six ideas, and this chapter is those
six ideas anchored to code in this repository.

## 5.1 Tensors

A tensor is an n-dimensional array that knows which device it lives on and,
optionally, how to differentiate itself.

```python
import torch
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])   # shape (2, 2)
x.shape    # torch.Size([2, 2])
x.dtype    # torch.float32
x.device   # cpu
```

The single most common source of bugs in this kind of code is **shape
mismatch**, and the cheapest defence is writing the expected shape in a comment.
This codebase does it throughout:

```python
# src/logo/model.py :: LogoLayer.forward
b, t, h = x.shape        # batch, tokens, hidden
```

`b` is how many sequences are being processed at once, `t` how many tokens each
has, `h` the size of each token's vector. Almost every tensor in a transformer
is some rearrangement of `(B, T, H)`. When you are lost in a forward pass, write
down the shape at each step and the confusion usually resolves itself.

**Devices.** A tensor on the CPU and a tensor on the GPU cannot be combined;
you get a runtime error. Moving data is explicit — `x.to("cuda")` — and moving
it needlessly inside a training loop is one of the commonest performance
mistakes, because each transfer blocks.

**Dtypes.** This project pretrains in `bfloat16` (see `--precision` in
`scripts/pretrain.py`), which roughly halves activation memory at a small cost
in numerical range. On an 8 GB card that is the difference between a workable
batch size and an out-of-memory error.

> **Try this.** Make a `(2, 5, 256)` tensor of zeros and confirm `x[:, 0]` has
> shape `(2, 256)`. That slice — "the first token of every sequence in the
> batch" — is exactly how the classifier reads the `[CLS]` token in §16.1.

## 5.2 Autograd: how learning actually happens

Every tensor created with `requires_grad=True` records the operations performed
on it, forming a graph. Calling `.backward()` on a scalar walks that graph
backwards and fills in `.grad` on every leaf.

```python
w = torch.tensor([2.0], requires_grad=True)
loss = (w * 3 - 12) ** 2     # a parabola with its minimum at w = 4
loss.backward()
w.grad                       # tensor([-36.]) — the slope at w = 2
```

The gradient points in the direction that *increases* the loss, so you step the
opposite way. That is the whole of gradient descent; everything else is
bookkeeping about how big the step should be.

Three practical rules follow:

**Gradients accumulate.** They are added to `.grad`, not replaced. You must zero
them between steps or you are summing this batch's gradient onto the last one's.
In the training loop: `opt.step(); opt.zero_grad(set_to_none=True)`. The
`set_to_none=True` frees the buffers rather than filling them with zeros, which
is slightly faster and makes a forgotten `zero_grad` fail loudly instead of
quietly.

**Accumulation is sometimes what you want.** Running several small batches
before stepping simulates a larger batch than memory allows. This project uses
exactly that to approach the paper's effective batch size on one GPU — see
`--grad-accum` in `scripts/pretrain.py`.

**Not everything needs gradients.** Wrapping evaluation in
`with torch.no_grad():` stops the recording, saving memory and time.
`src/logo/train.py :: predict_and_score` is decorated with `@torch.no_grad()`
for this reason. Forgetting it does not make results wrong, but it can make
evaluation run out of memory on a batch size that trains fine.

## 5.3 `nn.Module`: the unit of composition

An `nn.Module` owns parameters and defines a `forward`. Big models are small
ones nested.

```python
import torch.nn as nn

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()               # always first
        self.fc = nn.Linear(4, 1)        # weight (1,4), bias (1,)

    def forward(self, x):
        return self.fc(x)
```

`nn.Linear(in, out)` is a learned matrix multiply plus bias: `y = xWᵀ + b`. It is
the workhorse of the whole field. An attention block is four of them; a
feed-forward block is two.

Assigning a submodule to an attribute registers it, which is why parameters can
be collected automatically:

```python
# src/logo/model.py :: count_parameters
sum(p.numel() for p in model.parameters())
```

That counting is not a nicety. It is the **cheapest fidelity check available**
against the paper, and chapter 10 turns it into real evidence.

Call the module (`model(x)`), never `model.forward(x)` — the former runs
registered hooks, the latter skips them.

> **Try this.** Instantiate `Tiny()` and print
> `[(n, p.shape) for n, p in model.named_parameters()]`. You should see exactly
> `fc.weight` of shape `(1,4)` and `fc.bias` of shape `(1,)` — five parameters.

## 5.4 `train()` and `eval()`, and why forgetting them is silent

`model.train()` and `model.eval()` do not train or evaluate anything. They flip
a flag that changes the behaviour of two kinds of layer:

- **Dropout** randomly zeroes activations during training and does nothing in
  eval. Forgetting `eval()` makes your metrics noisy and pessimistic.
- **BatchNorm** uses the current batch's statistics in training and running
  averages in eval. Forgetting `eval()` here makes results depend on how the
  batch happened to be composed, which can be badly misleading at small batch
  sizes.

The 1D CNN baseline in `src/logo/baselines.py` uses BatchNorm, so this matters
in this repository specifically. `predict_and_score` calls `model.eval()` as its
first statement.

Note the failure mode: nothing raises. You get plausible numbers that are
quietly wrong. This is the first of many places in this document where the
dangerous bug is the one that produces output.

## 5.5 Dataset and DataLoader

A `Dataset` answers two questions — how many examples are there (`__len__`), and
give me example *i* (`__getitem__`). A `DataLoader` batches, shuffles and
collates them.

```python
# src/logo/data.py :: SequenceClassificationDataset
# __getitem__ returns one encoded sequence and its label
```

The `collate_fn` turns a list of examples into batched tensors. This project's
is `classification_collate`, and it is also where the **attention mask** is
built — see §7.3.

**A real bug this prevents.** This project's tokeniser returns a plain
`List[int]` from `encode()`, *not* a dict as Hugging Face tokenisers do. Code
written from HF muscle memory (`encoded["input_ids"]`) fails with
`TypeError: list indices must be integers`. When writing new inference code,
copy `SequenceClassificationDataset.__getitem__` exactly rather than guessing —
this is precisely what the production inference path in
`backend/app/ml/model_service.py` does, with a comment saying so.

**Determinism.** Shuffling uses a generator seeded from the config. Two runs
with the same seed see the same batches in the same order. That is what makes
the fold-to-fold comparisons in Part V meaningful: when two arms differ, it is
not because they saw different data.

## 5.6 The training loop

Everything above assembles into one shape, which you will recognise in
`src/logo/train.py :: finetune_once`:

```python
for epoch in range(max_epochs):
    model.train()
    for batch in train_loader:
        out = model(**batch)             # forward
        out["loss"].backward()           # backward: fill .grad
        clip_grad_norm_(params, 1.0)     # stop an exploding update
        opt.step()                       # apply
        opt.zero_grad(set_to_none=True)  # reset
    metrics = predict_and_score(model, val_ds, ...)   # evaluate
```

**Gradient clipping** rescales the gradient when its norm exceeds a threshold
(`max_grad_norm: float = 1.0`). Transformers occasionally produce one enormous
gradient that would destroy the weights in a single step; clipping bounds the
damage. It is cheap insurance and there is no good reason to omit it.

**The optimiser** is Adam with `weight_decay 0.01` and `adam_epsilon 1e-6`,
matching the paper. Adam keeps a per-parameter running estimate of gradient mean
and variance, which makes it far less sensitive to learning-rate choice than
plain SGD — though as chapter 22 shows, not insensitive enough to ignore.

> **Try this.** Add `print(out["loss"].item())` inside the inner loop of a short
> run. A loss flat from step one usually means the learning rate is too low; a
> loss that becomes `nan` means it is too high. You will meet both, and
> recognising them on sight saves hours.

## 5.7 Reading an error message

Three you will certainly see:

| Message | What it actually means |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied (32x256 and 128x256)` | A `Linear` was given the wrong input width. Check the `(B, T, H)` you *think* you have against the one you do. |
| `Expected all tensors to be on the same device` | Something was built on the CPU after the model moved to CUDA — commonly a mask or a position index created inside `forward`. |
| `CUDA out of memory` | Reduce batch size, or use gradient accumulation to keep the effective batch while shrinking the real one. |

The third is worth a note. On an 8 GB card the memory ceiling is a design
constraint, not an inconvenience, and it is why this project pretrains at batch
48 against the paper's 2,048.

---

# 6. From DNA to tokens

## 6.1 Why tokenise at all

A neural network consumes vectors of numbers. DNA is a string over
`{A, C, G, T}`, plus `N` for "not sequenced". Something must convert one into
the other, and the choice turns out to be consequential in a way that is easy to
underestimate.

The simplest scheme is one token per base — a vocabulary of 5. LOGO instead uses
**k-mers**: groups of *k* consecutive bases treated as one token. With `k = 3`,
`ACGTAC` becomes `ACG`, `TAC`, and the vocabulary is every 3-mer over 5 symbols:
`5³ = 125`. The paper's own words, quoted in the tokeniser's docstring:

> "Token vocabulary size equals to 5\*\*k when using k-mer strategy"

Supplementary Table S1 confirms 125 / 625 / 3,125 / 15,625 for k = 3..6.

Larger k means each token carries more sequence context but the vocabulary grows
geometrically, the embedding table with it, and each k-mer is seen less often
during training. That trade is why the paper reports all four.

## 6.2 The ambiguity that decides everything

The paper describes its scheme as **"kmer-1-stride"**. There are two readings.

**Reading A — overlapping.** Slide one base at a time: `ACGTAC` becomes `ACG`,
`CGT`, `GTA`, `TAC`. Adjacent tokens share `k−1` bases.

**Reading B — k non-overlapping frames.** Produce *k* separate tokenisations,
one per starting offset. Within each, the k-mers do not overlap.

Supplementary Text S1 settles it with a worked example, which this project's
test quotes verbatim:

> for a sequence `TGAATGATTTG`, using 3-mer-1-stride … resulting in three sets
> of instances, i.e. `TGA ATG ATT`, `GAA TGA TTT` and `AAT GAT TTG`

That is Reading B — three *sets*, each internally non-overlapping. The test
`test_supplementary_text_s1_worked_example` pins it, and will fail if anyone
changes the tokeniser to overlap.

**Why this is not pedantry.** Under Reading A, a masked token's neighbours
physically contain `k−1` of its `k` bases. The model can reconstruct the answer
from adjacent tokens without learning anything about biology at all. The
measurement is in `scripts/analyse_mlm_ceiling.py`:

| predictor, k=3 | masked-token accuracy |
|---|---:|
| overlapping stride-1, both neighbours | **1.000** |
| non-overlapping, both neighbours | **0.131** |

The tokenisation choice moves the ceiling of the pretraining task from
"impossible to fail" to "genuinely hard". Chapter 16 returns to what that means
for this project's 0.154.

> !!**A contradiction that was in this repository, and why it mattered.**
> `scripts/build_promoter_dataset.py` once stated in its docstring that the
> paper uses overlapping tokenisation and that this project's non-overlapping
> scheme was "a documented deviation" — the opposite of what the README and the
> passing test say. The README position is better evidenced: it quotes the
> supplement's worked example directly. The docstring has been corrected. The
> lesson is that a *recorded* ambiguity is only useful if every place recording
> it agrees; two files disagreeing is worse than neither mentioning it, because
> one of them will be believed.

## 6.3 Reading the tokeniser

`src/logo/tokenizer.py :: KmerTokenizer` is about 100 lines and worth reading
end to end. Three things matter.

**The vocabulary order is frozen.** Special tokens occupy ids 0–4; k-mers
follow in `itertools.product` order:

```python
NUCLEOTIDES = ("A", "C", "G", "T", "N")
PAD_ID, CLS_ID, SEP_ID, MASK_ID, UNK_ID = range(5)
self.itos = list(SPECIAL_TOKENS) + kmers
```

So `vocab_size` is `5**k + 5` — **130** at k=3. If anyone reorders this, every
existing checkpoint becomes garbage *silently*: the ids would still be valid,
they would simply point at different k-mers. There is no error to catch.

**The special tokens, and what each is for:**

| Token | Purpose |
|---|---|
| `[PAD]` | Filler so every sequence in a batch has equal length. Masked out of attention. |
| `[CLS]` | Prepended to every sequence. Its final hidden vector is the whole-sequence summary used for classification. |
| `[SEP]` | Marks the end of a sequence. |
| `[MASK]` | Replaces a token the model must predict during pretraining. |
| `[UNK]` | Anything not in the vocabulary. |

**Normalisation is not cosmetic.**

```python
def _normalise(self, seq):
    # hg19 marks repeat regions in lower case and unsequenced regions as N
    return "".join(ch if ch in ("A","C","G","T") else "N" for ch in seq.upper())
```

The human reference genome soft-masks repetitive regions as lowercase. Without
the `.upper()`, `acg` would not match `ACG` and would become `[UNK]` — roughly
half the genome, silently discarded. `test_soft_masked_repeats_are_upper_cased`
guards it.

> **Try this.**
> ```powershell
> cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from logo.tokenizer import KmerTokenizer; t=KmerTokenizer(3); print(t.vocab_size); print(t.tokenize_all_frames('TGAATGATTTG'))"
> ```
> You should get `130` and the paper's three frames exactly.

## 6.4 Windows, and the N problem

Pretraining needs windows of sequence. `src/logo/data.py` indexes the FASTA into
fixed-size windows and rejects those with too many `N`s
(`--max-n-fraction 0.0` by default here).

This matters more than it sounds. **chr22 is 32.0% N** — it carries an
unsequenced acrocentric arm. A pipeline that does not filter would spend a third
of its training budget learning to predict `NNN` from `NNN`, which is free
accuracy and teaches nothing. `test_window_index_rejects_n_runs` guards it, and
chapter 16 shows why this is a candidate explanation for a reference number this
project cannot otherwise account for.
