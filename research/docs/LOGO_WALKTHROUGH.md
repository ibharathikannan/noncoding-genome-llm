# P8 — From PyTorch to a Paper

**A working blueprint: the PyTorch and LLM background you need, the LOGO
architecture line by line, and a method for reading and improving on any
research paper.**

---

## 0. How to use this document

This is written for someone who can program but has not built a transformer,
and who has been handed a research paper and told to reproduce it.

Read it in order. Every concept is introduced **just before** the code in this
repository that uses it, so that by the end you are not learning PyTorch and
LOGO separately — you are reading our actual source and understanding it.

Three conventions:

- **Try this** boxes are small exercises. Do them. Reading about a tensor and
  printing one are different activities.
- File references look like `src/logo/model.py :: LogoLayer`. We name classes
  and functions rather than line numbers, because line numbers drift.
- Where this project **disagrees with the paper**, or where we **got something
  wrong and fixed it**, it is called out explicitly. Those sections are the
  most valuable part of the document, and Part VIII and Part XI exist entirely
  for them.

A note on honesty before we start. This project's central finding is currently
a *negative* one: our pretrained model does not clearly beat a 67-parameter
logistic regression on our own task. That is not a failure of the work. A
negative result you can defend is worth more than a positive result you cannot,
and most of Part VIII is about the difference.

**Setup.** Everything below assumes you are in `research/` with the virtual
environment active:

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

# PART I — The PyTorch you actually need

You do not need all of PyTorch. You need six ideas.

## 1.1 Tensors

A tensor is an n-dimensional array that knows what device it lives on (CPU or
GPU) and, optionally, how to differentiate itself.

```python
import torch
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])   # shape (2, 2)
x.shape        # torch.Size([2, 2])
x.dtype        # torch.float32
x.device       # cpu
```

The single most common source of bugs in this kind of code is **shape
mismatch**. Get into the habit of writing the expected shape in a comment. Our
code does this throughout:

```python
# src/logo/model.py :: LogoLayer.forward
b, t, h = x.shape        # batch, tokens, hidden
```

`b` = how many sequences at once, `t` = how many tokens in each, `h` = the size
of each token's vector. Almost every tensor in a transformer is some
rearrangement of `(B, T, H)`.

> **Try this.** In a Python shell, make a `(2, 5, 256)` tensor of zeros and
> confirm `x[:, 0]` has shape `(2, 256)`. That slice — "the first token of every
> sequence in the batch" — is exactly how our classifier reads the `[CLS]`
> token.

## 1.2 Autograd: how learning actually happens

Every tensor with `requires_grad=True` records the operations performed on it.
Calling `.backward()` on a scalar walks that record backwards and fills in
`.grad` on every leaf tensor.

```python
w = torch.tensor([2.0], requires_grad=True)
loss = (w * 3 - 12) ** 2     # a parabola with its minimum at w = 4
loss.backward()
w.grad                       # tensor([-36.]) -- slope at w = 2
```

The gradient tells you which direction increases the loss. You step the
opposite way. That is the whole of gradient descent.

Two rules that matter in practice:

1. **Gradients accumulate.** You must zero them between steps or you are
   summing this batch's gradient onto the last one's. In our loop:
   `opt.step(); opt.zero_grad(set_to_none=True)`.
2. **Not everything needs gradients.** Wrapping evaluation in
   `with torch.no_grad():` stops the recording, which saves memory and time.
   See `src/logo/train.py :: predict_and_score`, which is decorated with
   `@torch.no_grad()`.

## 1.3 `nn.Module`: the unit of composition

An `nn.Module` is an object that owns parameters and defines a `forward`. You
build big models by nesting small ones.

```python
import torch.nn as nn

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()               # always call this first
        self.fc = nn.Linear(4, 1)        # creates weight (1,4) and bias (1,)

    def forward(self, x):
        return self.fc(x)
```

`nn.Linear(in, out)` is a learned matrix multiply plus bias: `y = xW^T + b`. It
is the workhorse. An attention block is four of them; a feed-forward block is
two.

Modules track their parameters automatically, which is how we can write:

```python
# src/logo/model.py :: count_parameters
sum(p.numel() for p in model.parameters())
```

This counting is not a nicety. It is our **cheapest fidelity check** against the
paper — see §5.3.

Calling the module (`model(x)`) runs `forward` plus PyTorch's hooks. Never call
`model.forward(x)` directly.

> **Try this.** Instantiate `Tiny()` and print
> `[(n, p.shape) for n, p in model.named_parameters()]`. You should see exactly
> `fc.weight` of shape `(1,4)` and `fc.bias` of shape `(1,)` — 5 parameters.

## 1.4 `train()` vs `eval()`, and why it silently matters

`model.train()` and `model.eval()` do not train or evaluate anything. They flip
a flag that changes the behaviour of two kinds of layer:

- **Dropout** randomly zeroes activations during training, and does nothing in
  eval. Forgetting `eval()` makes your metrics noisy and pessimistic.
- **BatchNorm** uses the current batch's statistics in training and running
  averages in eval. Forgetting `eval()` here makes results depend on batch
  composition.

Our 1D CNN baseline uses BatchNorm (`src/logo/baselines.py`), so this matters in
this repo. `predict_and_score` calls `model.eval()` as its first line.

## 1.5 Dataset and DataLoader

A `Dataset` answers two questions: how many examples are there (`__len__`), and
give me example *i* (`__getitem__`). A `DataLoader` batches, shuffles, and
collates them.

```python
# src/logo/data.py :: SequenceClassificationDataset
# __getitem__ returns one encoded sequence and its label
```

The `collate_fn` turns a list of examples into batched tensors. Ours is
`classification_collate`. It is also where the **attention mask** is built —
see §3.3.

**A real bug this prevents you from hitting:** our tokeniser's `encode()`
returns a plain `List[int]`, *not* a dict like Hugging Face's tokenisers do.
Code written from HF muscle memory (`encoded["input_ids"]`) fails with
`TypeError: list indices must be integers`. When you write new inference code,
match `SequenceClassificationDataset.__getitem__` exactly rather than guessing.

## 1.6 The training loop

Everything above assembles into one shape, which you will recognise in
`src/logo/train.py :: finetune_once`:

```python
for epoch in range(max_epochs):
    model.train()
    for batch in train_loader:
        out = model(**batch)             # forward
        out["loss"].backward()           # backward: fill .grad
        clip_grad_norm_(params, 1.0)     # stop exploding updates
        opt.step()                       # apply the update
        opt.zero_grad(set_to_none=True)  # reset for next batch
    metrics = predict_and_score(model, val_ds, ...)   # evaluate
```

Gradient clipping (`max_grad_norm: float = 1.0` in our config) rescales the
gradient if its norm exceeds a threshold. Transformers occasionally produce a
huge gradient that would otherwise destroy the weights in one step.

> **Try this.** Add a `print` of `out["loss"]` inside the inner loop of a short
> run. A loss that is flat from step one usually means the learning rate is too
> low; a loss that becomes `nan` means it is too high. You will meet both.

---

# PART II — From DNA to tokens

## 2.1 Why tokenise at all

A neural network consumes vectors of numbers. DNA is a string over
`{A, C, G, T}`, plus `N` for "not sequenced". Something must turn one into the
other, and the choice is consequential.

The simplest scheme is one token per base — a vocabulary of 5. LOGO instead
uses **k-mers**: groups of *k* consecutive bases treated as one token.

With `k = 3`, `ACGTAC` becomes `ACG`, `TAC`. The vocabulary is every possible
3-mer over 5 symbols: `5³ = 125`.

The paper's own words, quoted in our tokeniser's docstring:

> "Token vocabulary size equals to 5\*\*k when using k-mer strategy"

Supplementary Table S1 confirms 125 / 625 / 3125 / 15625 for k = 3..6.

## 2.2 The ambiguity that decides everything

The paper says it uses **"kmer-1-stride"**. There are two readings:

**Reading A (overlapping).** Slide one base at a time: `ACGTAC` → `ACG`, `CGT`,
`GTA`, `TAC`. Adjacent tokens share k−1 bases.

**Reading B (k non-overlapping frames).** Produce *k* separate tokenisations,
one per starting offset. Within each, k-mers do not overlap.

Supplementary Text S1 settles it with a worked example, which our test quotes
verbatim:

> for a sequence `TGAATGATTTG`, using 3-mer-1-stride … resulting in three sets
> of instances, i.e. `TGA ATG ATT`, `GAA TGA TTT` and `AAT GAT TTG`

That is Reading B. Three *sets*, each internally non-overlapping. The test
`test_supplementary_text_s1_worked_example` in `tests/test_logo.py` pins it.

**Why this is not pedantry.** Under Reading A, a masked token's neighbours
physically contain k−1 of its k bases. The model can reconstruct the answer
without learning anything about biology. Our own measurement
(`scripts/analyse_mlm_ceiling.py`) puts the accuracy a trivial count-based
predictor reaches under overlapping tokenisation at **1.000**. Under
non-overlapping tokenisation at k=3 it is **0.131**.

So the tokenisation choice changes the ceiling of the pretraining task from
"impossible to fail" to "genuinely hard". Our model reaches **0.154**, above the
0.131 floor — which is the only correctness claim 9,000 steps can support, but
it *is* a real claim.

> ⚠️ **A contradiction that was in this repo, and why it mattered.**
> `scripts/build_promoter_dataset.py` used to state in its docstring that the
> paper uses overlapping tokenisation and that ours is "a documented
> deviation" — the opposite of what the README and the passing test above say.
> The README position is the better-evidenced one: it quotes the supplement's
> worked example directly. The docstring has been corrected to match. The point
> to carry away is that a *recorded* ambiguity is only useful if every place
> that records it agrees; two files disagreeing is worse than neither
> mentioning it, because one of them will be believed.

## 2.3 Reading the tokeniser

`src/logo/tokenizer.py :: KmerTokenizer`. The whole class is 100 lines and worth
reading end to end. Key points:

**Vocabulary order is frozen.** Special tokens occupy ids 0–4, k-mers follow:

```python
NUCLEOTIDES = ("A", "C", "G", "T", "N")
PAD_ID, CLS_ID, SEP_ID, MASK_ID, UNK_ID = range(5)
self.itos = list(SPECIAL_TOKENS) + kmers
```

So `vocab_size` is `5**k + 5` = **130** at k=3. If you ever reorder this, every
existing checkpoint becomes garbage, silently — the ids would point at different
k-mers.

**The special tokens, and what each is for:**

| Token | Purpose |
|---|---|
| `[PAD]` | Filler so every sequence in a batch has the same length. Masked out of attention. |
| `[CLS]` | Prepended to every sequence. Its final hidden vector is the whole-sequence summary used for classification. |
| `[SEP]` | Marks the end of a sequence. |
| `[MASK]` | Replaces a token the model must predict during pretraining. |
| `[UNK]` | Anything not in the vocabulary. |

**Normalisation is not cosmetic:**

```python
def _normalise(self, seq):
    # hg19 marks repeat regions in lower case and unsequenced regions as N
    return "".join(ch if ch in ("A","C","G","T") else "N" for ch in seq.upper())
```

The human reference genome soft-masks repetitive regions as lowercase. Without
the `.upper()`, `acg` would not match `ACG` and would become `[UNK]` — about
half the genome, silently discarded.

> **Try this.**
> ```powershell
> .venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from logo.tokenizer import KmerTokenizer; t=KmerTokenizer(3); print(t.vocab_size); print(t.tokenize_all_frames('TGAATGATTTG'))"
> ```
> Confirm you get 130 and the three frames from the paper.

---

# PART III — Embeddings

## 3.1 What an embedding is

A token id is a meaningless integer — `ACG` being id 7 says nothing about `ACG`.
An **embedding** is a lookup table mapping each id to a learned vector. Those
vectors start random and become meaningful through training.

```python
nn.Embedding(vocab_size, embedding_size)   # a (V, E) matrix
```

Feeding it ids of shape `(B, T)` returns `(B, T, E)`. That is all it does: a
row lookup. The learning is in making the rows useful.

## 3.2 Three embeddings, summed

`src/logo/model.py :: LogoEmbeddings` adds three:

```python
x = (self.word_embeddings(input_ids)        # which k-mer is this?
     + self.position_embeddings(pos_ids)    # where in the sequence is it?
     + self.token_type_embeddings(...))     # which segment? (unused here)
```

**Position embeddings exist because attention has no sense of order.** Attention
computes relationships between all pairs of tokens simultaneously; permute the
input and the output permutes identically. Adding a position-dependent vector is
what tells the model that token 5 came before token 6.

`token_type_embeddings` is BERT's sentence-A/sentence-B marker. LOGO discards
Next Sentence Prediction, so it is always zero here — kept only because the
parameter count must match Table S1.

## 3.3 The attention mask

Batched sequences must be the same length, so short ones are padded. Padding
must not influence the result. The mask is a `(B, T)` tensor of 1s (real) and 0s
(padding), built by comparing against the pad id:

```python
attention_mask = (input_ids != tokenizer.pad_id).long()
```

In the attention computation it becomes an additive bias of `-inf` at padded
positions, so after the softmax those positions receive exactly zero weight:

```python
# src/logo/model.py :: LogoLayer.forward
bias = torch.zeros(b, 1, 1, t, ...).masked_fill(
    attention_mask[:, None, None, :] == 0, float("-inf"))
```

Our test `test_padding_does_not_change_real_token_outputs` verifies this: the
output for real tokens must be identical with and without padding. If this test
ever fails, every batched result in the project is suspect.

## 3.4 Factorised embeddings — LOGO's first ALBERT trick

Standard BERT uses one size everywhere: embedding size = hidden size. ALBERT
separates them, and LOGO follows:

- `embedding_size E = 128`
- `hidden_size H = 256`
- a learned `nn.Linear(E, H)` projection between them

The paper's justification, quoted in our docstring: *"hidden layers are meant to
learn context-dependent representations"*, so H should exceed E, while the
embedding table cost stays `V × E` rather than `V × H`.

The reasoning: a token embedding is **context-independent** — `ACG` gets the
same vector everywhere. The hidden states are **context-dependent**. There is no
reason the context-free table needs to be as wide as the contextual one, and the
table is the part that scales with vocabulary. At k=6, V = 15,630, so the
saving is real.

---

# PART IV — Attention and the transformer block

## 4.1 The intuition

Each token asks: *which other tokens should I pay attention to, and what should
I take from them?*

Three vectors per token, each a learned linear projection of its hidden state:

- **Query** — what I am looking for
- **Key** — what I offer
- **Value** — what I pass on if selected

Token *i* scores every token *j* by `query_i · key_j`. Softmax those scores into
weights summing to 1. The output for *i* is the weighted sum of all `value_j`.

So attention is a **soft, learned, content-based lookup**. Unlike a convolution,
which sees a fixed window, attention can relate position 3 to position 300
directly — which is precisely what you want for regulatory DNA, where a binding
site far upstream can matter.

## 4.2 Why "scaled" dot product

```
Attention(Q,K,V) = softmax(QKᵀ / √d) V
```

The `√d` divisor matters. The dot product of two d-dimensional random vectors
has variance proportional to d. Without scaling, large d produces large scores,
softmax saturates to nearly one-hot, and gradients vanish. Dividing by `√d`
keeps the variance around 1.

In our code this is handled by PyTorch's fused kernel, which is faster and more
memory-efficient than writing it by hand:

```python
ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=...)
```

## 4.3 Multi-head attention

One attention operation produces one kind of relationship. Multi-head splits the
hidden size into `A` independent heads, each with its own Q/K/V, runs attention
in parallel, and concatenates.

With `H = 256` and `A = 8`, each head works in 32 dimensions. One head might
track local sequence composition, another a long-range periodicity. The reshape:

```python
def _shape(self, x):
    b, t, _ = x.shape
    return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
    # (B, T, H) -> (B, A, T, H/A)
```

Our config enforces divisibility in `__post_init__`, because `256 % 7 != 0`
would otherwise produce a confusing crash deep in the reshape.

## 4.4 The full block

`src/logo/model.py :: LogoLayer.forward`, reduced to its skeleton:

```python
ctx = scaled_dot_product_attention(q, k, v, ...)
x = self.attn_norm(x + self.dropout(self.attn_out(ctx)))   # residual + norm
y = self.ffn_out(F.gelu(self.ffn(x)))                      # feed-forward
return self.ffn_norm(x + self.dropout(y))                  # residual + norm
```

Two sub-layers, each wrapped the same way: `LayerNorm(x + Sublayer(x))`.

**The residual connection `x + ...`** gives the gradient a path that skips the
sublayer entirely. Without it, deep stacks do not train. This is the single idea
that made depth practical.

**LayerNorm** normalises each token's vector to zero mean and unit variance,
then applies a learned scale and shift. It keeps activations in a stable range
across layers.

Note this is **post-LayerNorm** (norm *after* the residual add), matching
BERT/ALBERT. Modern models often use pre-LayerNorm, which trains more stably at
depth. We keep post-LN because we are reproducing a specific paper. With L=2 the
difference is immaterial.

**The feed-forward network** expands to `intermediate_size = 4 × H = 1024`,
applies GELU, and contracts back. Attention mixes information *between* tokens;
the FFN transforms each token *independently*. Alternating the two is the
transformer.

> **Try this.** Set `num_attention_heads=1` in a scratch `LogoConfig`, run the
> parameter count, and compare to `A=8`. They are identical — splitting into
> heads does not change parameter count, only how the hidden dimension is
> partitioned. A surprising number of people assume otherwise.

---

# PART V — What makes it ALBERT, and what makes it LOGO

## 5.1 Cross-layer parameter sharing

This is ALBERT's headline idea and the second one LOGO adopts. Instead of `L`
distinct transformer blocks, there is **one** block applied `L` times:

```python
# src/logo/model.py :: LogoEncoder
if config.share_layer_weights:
    self.layer = LogoLayer(config)      # one block
    self.layers = None
...
for _ in range(self.config.num_hidden_layers):
    x = self.layer(x, attention_mask)   # applied L times
```

Parameters do not grow with depth. A 12-layer shared model costs the same as a
1-layer one. The trade is capacity for size, and ALBERT's finding was that the
trade is often worth it.

With LOGO's `L = 2` the saving is one block — small. We keep it because it is
part of the architecture being reproduced, and `test_cross_layer_sharing_actually_shares`
verifies the weights really are the same object rather than two copies that
happen to be initialised identically.

## 5.2 The full configuration

From `src/logo/config.py :: LogoConfig`, the paper's values:

| Symbol | Value | Meaning |
|---|---|---|
| `L` | 2 | transformer blocks (shared) |
| `E` | 128 | embedding size |
| `H` | 256 | hidden size |
| `A` | 8 | attention heads |
| intermediate | 1024 | FFN width (4H) |
| vocab | 5^k + 5 | 130 at k=3 |
| window | 1000 bp | 333 tokens at k=3 |
| lr | 1e-5 | Adam |

Also from the paper: **no Next Sentence Prediction**, and the **MLM decoder is
tied to the input embedding** (`tie_mlm_decoder: bool = True`) — the output
projection reuses the embedding matrix instead of learning a second `V × E` one.

## 5.3 The parameter count as a fidelity test

Here is the most useful idea in this document for reproducing any paper.

If a paper reports parameter counts, **you can verify your architecture is
correct before training anything at all.** Shapes are determined entirely by the
config. If your count matches at every setting, your layer sizes, your
vocabulary, and your factorisation are all right.

```python
REFERENCE_PARAMETER_COUNTS = {3: 939_786, 4: 1_004_286, 5: 1_326_786, 6: 2_939_286}
```

`test_parameter_count_matches_table_s1` asserts we are within 0.5% at k = 3,4,5,6.

The second test is cleverer, and worth stealing:

```python
def test_parameter_offset_is_vocabulary_independent():
    """If the residual scaled with k, the vocabulary-sized tensors would be
    wrong. A constant offset proves they are right."""
```

Our count differs from Table S1 by a constant **1,032** at every k. Because the
difference does not scale with vocabulary, the `V × E` embedding and the `V`
decoder bias must be correct — the discrepancy is in some fixed-size component,
most likely a bookkeeping difference in what the authors counted. A *varying*
offset would have meant a real structural error.

This is how you turn "roughly matches" into evidence.

---

# PART VI — Stage 1: pretraining with masked language modelling

## 6.1 The objective

There is far more unlabelled DNA than labelled DNA. **Self-supervised**
pretraining invents a task from the raw data: hide part of the input and predict
it.

BERT's recipe, which LOGO keeps (`src/logo/config.py`):

- Select **15%** of tokens (`mlm_probability: 0.15`)
- Of those: **80%** → `[MASK]`, **10%** → a random k-mer, **10%** → unchanged

Why the last two? If `[MASK]` were the only substitution, the model would only
ever see `[MASK]` at prediction time during training and never at fine-tuning
time, creating a train/serve mismatch. The random and unchanged cases force the
model to build a useful representation of *every* token, not just masked ones.

## 6.2 How the loss ignores everything else

Unmasked positions must not contribute. The convention is a label of `-100`:

```python
# src/logo/data.py
labels[~selected] = -100

# src/logo/model.py :: LogoForMaskedLM.forward
out["loss"] = F.cross_entropy(logits.view(-1, V), labels.view(-1), ignore_index=-100)
```

`ignore_index=-100` tells cross-entropy to skip those positions entirely. Also
note special tokens are never selected for masking — `prob.masked_fill_(special, 0.0)`.
Asking a model to predict `[PAD]` would be free accuracy.

## 6.3 Reading the numbers honestly

Our run reaches **eval MLM accuracy 0.154** against the paper's **0.894**
plateau. A beginner's instinct is "the model is broken". The right question is
*what is this number actually measuring?*

`scripts/analyse_mlm_ceiling.py` builds explicit count-based predictors on real
chr22:

| predictor (k=3, non-overlapping) | masked-token accuracy |
|---|---|
| both neighbours, count-based | **0.131** |
| this model, 9,000 steps | **0.154** |
| overlapping stride-1, both neighbours | **1.000** |
| reference, Table S5 | 0.894 |

Two conclusions follow, and neither is obvious:

1. **The model is above the local-context ceiling.** It is using the window, not
   just its two immediate neighbours. The encoder is doing something.
2. **0.894 needs an explanation, not a target.** It is essentially flat from
   k=3 to k=6, yet a 6-mer has 15,625 possibilities against a 3-mer's 125. An
   honest predictor should get *worse* as k grows. Theirs does not.

The README lists three testable explanations — unfiltered N-runs, overlapping
tokens somewhere in their pipeline, and memorised repeats. All three remain
**untested**, and any of them would be a genuine contribution.

This is the posture to copy: *the reference number is a claim to be understood,
not a score to be chased.*

---

# PART VII — Stage 2: fine-tuning

## 7.1 Transfer learning

Pretraining produced an encoder that turns DNA into contextual vectors. Now we
attach a small head and train on a labelled task.

```python
# src/logo/model.py :: LogoForSequenceClassification.forward
h = self.encoder(input_ids, attention_mask)
pooled = self.dropout(h[:, 0])        # the [CLS] token's final vector
logits = self.classifier(pooled)      # nn.Linear(H, 1)
```

`h[:, 0]` is the `[CLS]` position. Because attention lets it read every other
token, its final vector is a summary of the whole sequence. The classifier is a
single `Linear(256, 1)` — **257 parameters**.

## 7.2 Loading pretrained weights safely

```python
# from_pretrained_encoder
enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
if missing:
    raise RuntimeError(f"encoder weights missing from checkpoint: {missing}")
```

`strict=False` is necessary because the checkpoint also holds MLM-head weights
we do not want. But `strict=False` alone would **silently load nothing** if the
key prefixes were wrong — and you would then compare a "pretrained" model that
is actually random against a random one, and conclude pretraining does not help.

The explicit `if missing: raise` converts a silent wrong answer into a loud
crash. **Every `strict=False` deserves a check like this.**

## 7.3 Three arms, and why the frozen one matters

| Arm | Trainable | What it tests |
|---|---|---|
| random init | 905,729 | the architecture alone, no pretraining |
| pretrained, frozen | **257** | are the pretrained features linearly useful? |
| pretrained, full FT | 905,729 | pretraining + adaptation |

The frozen probe is the sharpest instrument. With only 257 trainable parameters
it cannot learn the task itself, so whatever it achieves comes from the frozen
representation. If a linear probe on your features beats a from-scratch network,
your pretraining genuinely learned something.

---

# PART VIII — Measuring honestly

**This is the most important part of the document.** Every mistake below was
actually made in this project, by competent people, and each produced a
confident wrong number.

## 8.1 Trap 1 — the control that never trained

The first pretrained-vs-random comparison reported **+0.102 F1** for
pretraining. It was wrong. Three of five random-init folds had collapsed: they
predicted a single class throughout. At `lr 1e-5` the control had simply not
trained.

Re-run with a workable learning rate, the gain was **+0.008**.

> **Lesson.** A baseline that fails to converge looks exactly like a baseline
> your method beats. Before believing any improvement, confirm the thing you
> beat actually learned.

## 8.2 Trap 2 — choosing the stopping epoch on the test set

Our `cross_validate` passed the held-out fold to `finetune_once` as the
early-stopping set, and `finetune_once` returned the **best** F1 it ever saw on
that set. Every reported score was a maximum over every epoch it trained for,
measured on
the very data it claimed to generalise to.

This inflates results, and — the dangerous part — **it does not inflate them
evenly**. The bias tracks how noisy an arm's learning curve is:

| | peeking | honest | inflation |
|---|---:|---:|---:|
| n=100, random init | 0.8605 | 0.7158 | **+0.145** |
| n=100, pretrained | 0.8544 | 0.8049 | +0.050 |

The weaker, noisier arm gained three times as much. That asymmetry is enough to
reverse a comparison's sign.

**The fix is nested cross-validation.** Each outer fold carves an inner split
out of its *training* data, chooses the stopping epoch there, and the outer fold
is scored exactly once:

```python
# src/logo/train.py :: cross_validate
inner_tr, inner_va = _stratified_split(tr, y[tr], cfg.inner_val_fraction, ...)
finetune_once(model, Subset(dataset, inner_tr), Subset(dataset, inner_va), ...)
m = predict_and_score(model, Subset(dataset, te), ...)   # scored once
```

`test_cross_validate_never_stops_on_the_outer_fold` guards it, and was verified
to **fail** against the old behaviour rather than passing vacuously. A
regression test you have never seen fail is not evidence.

> **Lesson.** Any choice made by looking at data — epoch, learning rate,
> threshold, architecture — must be made on data you are not reporting on.

## 8.3 Trap 3 — the metric that cannot see the failure

The suite had a guard: `collapsed_folds = sum(1 for f in per_fold if f["f1"] < 0.05)`.

It never fired. On a balanced set, a model predicting *everything positive*
scores precision 0.5, recall 1.0, **F1 0.667** — it sails past an F1 threshold
while having learned nothing. The guard could only catch an all-*negative*
predictor, which is the rarer failure.

On the GC-matched task, `logo_random_init` was degenerate in **8 of 10 folds**
(Sn 0.95, Sp 0.09, MCC 0.046) and the guard reported zero.

The corrected test uses specificity, recall and MCC:

```python
if f["f1"] < 0.05 or f["specificity"] < 0.2 or f["recall"] < 0.2 or not (abs(f["mcc"]) > 0.05)
```

**MCC (Matthews correlation coefficient)** is the metric to reach for here. It
uses all four cells of the confusion matrix and is ~0 for any constant
predictor, whatever the class balance. F1 ignores true negatives entirely.

> **Lesson.** Choose the metric that can detect the failure mode you actually
> have. Then check that your guard fires on a known-bad input.

## 8.4 Trap 4 — the task that needed no model

The deepest one. Nobody had asked: *how hard is this task?*

Promoters are GC-rich and CpG-island-dense. Our negatives were ordinary genomic
windows. So, on the paper-faithful 600 bp set, 10-fold, same folds for every row:

| predictor | trainable params | F1 |
|---|---:|---:|
| **GC fraction alone** | **2** | **0.7745** |
| CpG density alone | 2 | 0.7383 |
| 3-mer frequencies | 65 | 0.7882 |
| GC + CpG + 3-mer | 67 | 0.7882 |
| LOGO pretrained, full FT | 905,729 | 0.7801 |
| LOGO pretrained, frozen | 257 | 0.7928 |
| 1D CNN (scratch) | 263,937 | 0.7860 |

Separability of the raw features, as rank AUROC with no model at all: **GC
fraction 0.847**, CpG density 0.827. One number, two coefficients, and it
matched a 906,000-parameter transformer. The entire benchmark was measuring base
composition.

This also explains why the label-scarcity curve was flat: one coefficient needs
~50 examples, so the task saturates at the smallest budget and there is no
label-scarce regime left to study.

**The fix** was `--negatives gc-matched` in `scripts/build_promoter_dataset.py`:
sweep the chromosome for candidate windows and match each negative to its
positive's GC content. Measured effect: mean GC gap between classes
`+0.1347 → +0.0000`, GC rank AUROC `0.847 → 0.500`, GC-only F1
`0.7745 → 0.4662`, and the full composition ceiling `0.7882 → 0.6817`.

The suite now carries a permanent **composition-only arm**, scored on the same
folds, so this control can never go missing again.

> **Lesson.** Always run the dumbest possible baseline first. If it wins, your
> benchmark is measuring the wrong thing, and no amount of model work will fix
> that.

## 8.5 Trap 5 — the artifact that was not the model

`classifier.pt` recorded a held-out F1 of **0.8621**. Re-measuring the weights
in the file gave **0.8485**.

The file was saved before `finetune_once` restored best weights, so it held the
**last** epoch's weights while the recorded metric came from the **best** epoch.
The dashboard was advertising a model that was never shipped.

> **Lesson.** The number in your results file and the weights in your artifact
> must come from the same model. Verify by re-measuring the saved file.

---

# PART IX — How to read a research paper

Using LOGO as the worked example.

## 9.1 Read in this order

1. **Abstract and figures.** What is claimed, and what evidence is offered?
2. **The tables you must match.** Parameter counts, dataset sizes, metrics.
3. **The supplement.** This is where reproducibility actually lives. For LOGO,
   Text S1 (tokenisation), Text S2 (dataset construction) and Tables S1/S5/S7
   determined almost every implementation decision. The supplement was not
   available when this project was scoped, and finding it changed the design.
4. **Methods**, last, once you know what to look for.

## 9.2 Extract three lists

**Facts to match exactly** — architecture, vocabulary, window size, masking
rate. These are not negotiable and are usually cheap to verify.

**Ambiguities to resolve and record** — "kmer-1-stride" was ours. Write down the
reading you chose, the evidence, and what the alternative would have implied.
Our tokeniser docstring and `test_supplementary_text_s1_worked_example` are this
done properly.

**Deviations you are forced into** — one chromosome instead of a genome; one
8 GB GPU instead of 4×V100. Record each with its reason. The dashboard's
*Scaling decisions* page exists to make this record printable, because a
supervisor will ask.

## 9.3 Verify cheaply before you verify expensively

Order your checks by cost:

1. **Parameter counts** — seconds, no training, catches most architecture errors.
2. **A worked example from the paper** — seconds, pins tokenisation.
3. **Overfit a tiny set** — minutes. `test_model_can_overfit_a_tiny_set` confirms
   the training loop can learn *at all*. A model that cannot memorise 10
   examples has a bug, not a tuning problem.
4. **Loss decreases on learnable data** — minutes.
5. **Full pretraining** — hours.

Most people start at step 5 and debug backwards. Do not.

## 9.4 Separate "not reproduced" from "could not reproduce"

Our promoter numbers are **not a reproduction** of Table S7: different k,
different corpus, different scale, and chr22 yields only 3 TATA+ promoters so
the paper's TATA split is impossible. Saying so plainly is not weakness; it is
what makes the rest of the report trustworthy.

## 9.5 How to improve on a paper

The most valuable contribution is rarely a better score. It is usually one of:

- **A missing control.** Our GC-content baseline is the example. If a published
  benchmark is separable by a trivial feature, that is worth reporting.
- **A measurement artifact.** Our test-fold peeking inflated a weak arm by
  +0.145. Protocol errors are common and under-reported.
- **An unexplained number.** The flat 0.894-across-k is a real puzzle with
  testable explanations. "What does masked-token accuracy on a genome actually
  measure?" is a legitimate paper.
- **An honest negative result,** properly controlled.

---

# PART X — The codebase

```
research/
├── src/logo/
│   ├── config.py        LogoConfig, FinetuneConfig, reference constants
│   ├── tokenizer.py     KmerTokenizer, k-mer frames, special tokens
│   ├── data.py          datasets, MLM masking, collate, subsampling
│   ├── model.py         LogoEmbeddings/Layer/Encoder, MaskedLM, Classification
│   ├── baselines.py     CNN1DForSequenceClassification (non-transformer control)
│   ├── train.py         pretrain, finetune_once, cross_validate, metrics plumbing
│   └── evaluate.py      compute_metrics, aggregate_folds
├── scripts/
│   ├── pretrain.py                Stage 1
│   ├── finetune.py                Stage 2, pretrained vs random
│   ├── build_promoter_dataset.py  EPDnew → labelled CSV (3 negative modes)
│   ├── train_classifier.py        the deployable classifier
│   ├── run_baseline_suite.py      4 arms + composition, scarcity curve
│   ├── analyse_mlm_ceiling.py     count-based ceilings
│   └── export_for_hf.py           package for Hugging Face
└── tests/test_logo.py   41 tests
```

**Where to start reading:** `tokenizer.py` → `model.py` → `train.py`. Those
three are the project. Everything else orchestrates them.

**Start every session with the tests.** They encode the fidelity claims:

```powershell
cd C:\NUS-ISS\Projects\p8-dashboard\research; .venv\Scripts\python.exe -m pytest tests/ -q
```

⚠️ Do not run the test suite while a GPU job is training. The tests touch CUDA,
and doing this once already killed an hour-long benchmark run.

---

# PART XI — Status: what is done, what is not

## Done and trustworthy

- **Architecture.** Parameter counts within 0.5% of Table S1 at k = 3,4,5,6 with
  a constant offset. Cross-layer sharing, factorisation, padding-invariance and
  frozen-encoder behaviour all tested. 41 tests pass.
- **Tokenisation.** Matches the paper's own worked example, test-pinned.
- **Stage 1 pretraining.** Runs; 0.154 eval MLM accuracy, above the 0.131
  local-context ceiling.
- **Stage 2.** Three arms plus a 1D CNN and a composition-only control, on
  identical folds.
- **Dataset.** 600 bp windows (−200..+400) and flanking negatives per Text S2,
  with a 99.2% coordinate self-check against EPDnew's own SE field.
- **Evaluation protocol.** Nested CV, per-fold learning-rate selection ranked by
  MCC, degeneracy detection.
- **Dashboard.** Runs locally end to end; refuses to call a sub-noise gain a win.

## The benchmark result, under the corrected protocol

`runs/chr22-3mer-long/baseline_suite_paper.md`. 600 bp paper-faithful windows,
n=1,490, 10-fold nested CV, LR selected per fold on the inner split and ranked
on MCC, every arm on identical folds, **0 degenerate folds anywhere**:

| arm | trainable / total | F1 |
|---|---:|---:|
| LOGO (pretrained, frozen) | 257 / 905,729 | **0.7928 ± 0.0397** |
| 1D CNN (scratch) | 263,937 / 263,937 | 0.7860 ± 0.0329 |
| LOGO (pretrained, full FT) | 905,729 / 905,729 | 0.7801 ± 0.0491 |
| Composition only | 67 / 67 | 0.7751 ± 0.0285 |
| LOGO (random init) | 905,729 / 905,729 | 0.7630 ± 0.0301 |

Pretraining gain **+0.0171** against a fold spread of ~0.041 — not a win. The
whole range spans five architectures from 67 to 906,000 parameters, which *is*
the finding. Two details repay attention: the **frozen probe is the best arm**,
consistent with the pretrained features carrying signal that 1,490 labels cannot
adapt 906k parameters to without overfitting; and the scarcity curve has no
trend (gains −0.0411 / +0.0155 / +0.0102 / +0.0305 / +0.0102), with composition
the *best* arm at n=100 and n=250.

`comparison.json` is derived from this file by
`scripts/comparison_from_suite.py`, which copies the arms through without
recomputing anything — if the dashboard and the suite disagree, one is wrong.

## Not done

- **The GC-matched suite** under the same corrected protocol is still executing;
  the figures quoted in §8.4 for that dataset come from an earlier run of it.
- **Hugging Face upload** — the user's own token, deliberately not automated.
- **Notebook outputs** cleared and not yet regenerated.
- **The three MLM-discrepancy experiments** (N-runs, overlapping tokens,
  repeats) — all cheap, all untested, each potentially publishable.

## Known-wrong, needs fixing

1. **The deployed classifier** was trained on the superseded 300 bp
   random-negative dataset, where GC alone scores 0.80.
2. **The deployed classifier's own metadata** was corrected in place once (the
   file held last-epoch weights while advertising best-epoch metrics; the
   original reading is preserved under `validation_as_recorded_during_training`).
   The weights themselves are still the ones trained on the superseded dataset.

---

# PART XII — Where to focus

In order of value per hour.

**1. Write the negative result up as the result.** The measurement is done and
in Part XI. "No arm clearly beats a 67-parameter composition baseline, under a
protocol we fixed two measurement errors to obtain, and the best arm is a
257-parameter linear probe on a frozen encoder" is a defensible and interesting
finding. It is also the one the supervisor's "appropriate baselines" condition
was asking for. Resist the urge to keep running experiments until a positive
number appears — that is how the two measurement errors got in.

**2. Harder negatives.** GC-matching removed the GC shortcut but the composition
ceiling is still 0.682 versus the best model's 0.688. **Dinucleotide-shuffled
negatives** hold *all* dinucleotide frequencies fixed, forcing the task onto
sequence *organisation*. This is the single change most likely to make the
benchmark informative, and it is a design decision worth making deliberately.

**3. Explain the 0.894.** Three testable hypotheses, cheap on existing code.

**4. More pretraining before more architecture.** At 0.154 MLM accuracy there
may simply not be much representation to transfer. Scale (more chromosomes, more
steps) is more likely to move the result than architectural changes.

**5. Retrain and redeploy the classifier** on the paper-faithful or GC-matched
dataset.

---

## Appendix A — Glossary

| Term | Meaning |
|---|---|
| **Tensor** | n-dimensional array with device and gradient tracking |
| **Autograd** | automatic differentiation; `.backward()` fills `.grad` |
| **Epoch** | one pass over the training set |
| **Batch** | examples processed together before one weight update |
| **Learning rate** | step size; the most important hyperparameter |
| **Token** | one unit of input; here, one k-mer |
| **Embedding** | learned vector per token id |
| **Attention** | content-based weighted lookup across positions |
| **Head** | one independent attention subspace |
| **Residual** | `x + f(x)`; gives gradients a shortcut |
| **LayerNorm** | per-token normalisation, learned scale and shift |
| **MLM** | masked language modelling; predict hidden tokens |
| **`[CLS]`** | prepended token whose final vector summarises the sequence |
| **Fine-tuning** | adapting a pretrained model to a labelled task |
| **Linear probe** | frozen encoder + linear head; tests feature quality |
| **Nested CV** | model selection on an inner split, scoring on the outer |
| **MCC** | Matthews correlation; ~0 for any constant predictor |
| **AUROC** | ranking quality, threshold-free |
| **Degenerate model** | predicts ~one class regardless of input |

## Appendix B — Exercises

1. Print the shape of every intermediate tensor in `LogoLayer.forward`. Confirm
   `(B,T,H) → (B,A,T,H/A) → (B,T,H)`.
2. Set `share_layer_weights=False` with `num_hidden_layers=12` and compare
   parameter counts to `True`. Quantify ALBERT's saving.
3. Break `_normalise` so it does not upper-case. Re-run the tokeniser tests and
   explain every failure.
4. Run the composition baseline on both datasets and reproduce
   `0.7745 → 0.4662`.
5. Set `inner_val_fraction=0.0` and watch
   `test_cross_validate_never_stops_on_the_outer_fold` fail. Read the assertion.
6. Write a dinucleotide-shuffle negative sampler, add it as a fourth
   `--negatives` mode, and report the composition ceiling it produces. This is
   focus area 2 and a real contribution.

---

*Reference: Yang, M. et al. (2022). Integrating convolution and self-attention
improves language model of human genome for interpreting non-coding regions at
base-resolution. Nucleic Acids Research 50(14):e81.*
