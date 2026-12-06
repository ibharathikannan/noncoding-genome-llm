# Part IV · Reading the source

Chapters 5 to 9 built the concepts. This part walks the four files that matter,
with the real code and commentary on the lines that are easy to misread. If you
have followed to here, you should be able to read these files unaided by the
end of it — which is the actual goal.

# 11. `tokenizer.py`

About 157 lines. The whole file is worth reading; these are the parts that
repay a second look.

### Construction

```python
NUCLEOTIDES = ("A", "C", "G", "T", "N")
PAD, CLS, SEP, MASK, UNK = "[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"
SPECIAL_TOKENS = (PAD, CLS, SEP, MASK, UNK)
PAD_ID, CLS_ID, SEP_ID, MASK_ID, UNK_ID = range(5)
```

Module-level constants, not instance attributes. The ids are positional and
every checkpoint depends on them, so they are stated once where they cannot
drift apart from the vocabulary built below.

```python
kmers = ["".join(p) for p in itertools.product(NUCLEOTIDES, repeat=k)]
self.itos = list(SPECIAL_TOKENS) + kmers
self.stoi = {s: i for i, s in enumerate(self.itos)}
```

`itertools.product` with `repeat=k` enumerates in a fixed, deterministic order.
The vocabulary is therefore reproducible from `k` alone — no file to ship, no
ordering to get wrong, and `test_vocab_size_is_five_to_the_k` checks the size.

### Frames

```python
def tokenize(self, seq: str, frame: int = 0) -> List[str]:
    s = self._normalise(seq)[frame:]
    return [s[i:i + self.k] for i in range(0, len(s) - self.k + 1, self.k)]
```

The `self.k` step is what makes tokens **non-overlapping** — §6.2 is the
argument for that step size, and changing it to `1` would silently make the
pretraining task trivial. The `frame` offset is what produces the paper's `k`
sets.

```python
def tokenize_all_frames(self, seq: str) -> List[List[str]]:
    return [self.tokenize(seq, frame=f) for f in range(self.k)]
```

Three lines that implement Supplementary Text S1, and the reason this project's
corpus has 104,658 training items from 34,886 windows — exactly 3×.

### Encoding

```python
def encode(self, seq, frame=0, add_special_tokens=True,
           max_length=None, pad_to_max_length=False) -> List[int]:
```

Returns a **`List[int]`**, not a dict. This is the single most common integration
mistake with this codebase, because Hugging Face tokenisers return a mapping and
everyone's fingers type `encoded["input_ids"]`. §5.5 and the inference service
both call it out.

---

# 12. `model.py`

325 lines, five classes. `LogoLayer` is the heart; here it is in full, with
commentary.

```python
def __init__(self, config: LogoConfig):
    super().__init__()
    self.num_heads = config.num_attention_heads
    self.head_dim = config.hidden_size // config.num_attention_heads
    self.attn_dropout_p = config.attention_probs_dropout_prob

    self.query = nn.Linear(config.hidden_size, config.hidden_size)
    self.key   = nn.Linear(config.hidden_size, config.hidden_size)
    self.value = nn.Linear(config.hidden_size, config.hidden_size)
    self.attn_out = nn.Linear(config.hidden_size, config.hidden_size)
    self.attn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    self.ffn      = nn.Linear(config.hidden_size, config.intermediate_size)
    self.ffn_out  = nn.Linear(config.intermediate_size, config.hidden_size)
    self.ffn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
    self.dropout  = nn.Dropout(config.hidden_dropout_prob)
```

Six `Linear` layers and two `LayerNorm`s. That is the entire parameter content
of a transformer block. `head_dim` is computed once here rather than in
`forward`, because `forward` runs millions of times.

Note that Q, K and V are each full `H × H`, not `H × head_dim`. All heads are
computed in one matrix multiply and split afterwards — which is why head count
does not change the parameter count (§8.3).

```python
def _shape(self, x: torch.Tensor) -> torch.Tensor:
    b, t, _ = x.shape
    return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
```

`view` reinterprets the last dimension as `(heads, head_dim)` without copying;
`transpose` then moves heads ahead of tokens so attention operates per head.
`view` requires contiguous memory, which is why the inverse operation in
`forward` needs `.contiguous()` before its own `view`.

```python
def forward(self, x, attention_mask=None):
    b, t, h = x.shape
    q, k, v = self._shape(self.query(x)), self._shape(self.key(x)), self._shape(self.value(x))

    bias = None
    if attention_mask is not None:
        bias = torch.zeros(
            b, 1, 1, t, dtype=q.dtype, device=q.device
        ).masked_fill(attention_mask[:, None, None, :] == 0, float("-inf"))
```

Three things in that `torch.zeros` call, all load-bearing:

- **`dtype=q.dtype`** — under bf16, a float32 bias would silently upcast the
  attention computation and cost memory.
- **`device=q.device`** — omit it and you get
  `Expected all tensors to be on the same device`, the error of §5.7.
- **shape `(B, 1, 1, T)`** — broadcasts across heads and query positions, so
  one small tensor masks the whole `(B, A, T, T)` score matrix.

```python
    ctx = F.scaled_dot_product_attention(
        q, k, v, attn_mask=bias,
        dropout_p=self.attn_dropout_p if self.training else 0.0,
    )
```

`if self.training` is the §5.4 point made explicit. The fused kernel does not
consult `self.training`; the module must.

```python
    ctx = ctx.transpose(1, 2).contiguous().view(b, t, h)
    x = self.attn_norm(x + self.dropout(self.attn_out(ctx)))
    y = self.ffn_out(F.gelu(self.ffn(x)))
    return self.ffn_norm(x + self.dropout(y))
```

Heads merged back, then the two post-LN residual blocks of §8.4. Read
`x + self.dropout(...)` carefully: dropout applies to the *sublayer output*,
never to the residual path. Dropping the residual would defeat its purpose.

### The sharing switch

```python
# src/logo/model.py :: LogoEncoder
if config.share_layer_weights:
    self.layer = LogoLayer(config)
    self.layers = None
else:
    self.layers = nn.ModuleList([LogoLayer(config) for _ in range(...)])
    self.layer = None
```

Exactly one of the two attributes is populated. Setting both to `None` in the
unused branch means a mistake downstream raises `AttributeError: 'NoneType'`
rather than silently using a stale module.

### The tied decoder

```python
# LogoForMaskedLM
h = self.transform(h)                       # H -> E
logits = F.linear(h, w, self.decoder_bias)  # w is the embedding matrix
```

`F.linear(h, w)` computes `h @ w.T`. Passing the embedding matrix as `w` *is*
the tying — there is no second weight tensor, and a gradient from the MLM loss
flows into the embedding table. Only the bias is separate, which is why the
parameter residual of §10.2 includes a `V`-length term and still cancels.

---

# 13. `data.py`

354 lines. Four pieces matter.

### `build_window_index`

Walks the FASTA and records the start offset of every acceptable window. It
stores **offsets, not sequences** — chr22 is 50 Mb and materialising every
window would be tens of gigabytes. `__getitem__` slices the string on demand.

The acceptance test is `n_fraction(seq) <= max_n_fraction`, which is how the
32%-N acrocentric arm of chr22 is excluded (§6.4).

### `MLMCollator`

Where the 15% / 80-10-10 rule lives. The order of operations matters:

1. compute a selection probability per position
2. **zero it at special tokens** — `prob.masked_fill_(special, 0.0)`
3. sample the selection mask
4. set `labels[~selected] = -100`
5. apply `[MASK]` / random / unchanged to the selected positions

Step 2 before step 3 is the whole guard. Doing it afterwards would need a
correction, and `test_special_tokens_are_never_masked` would catch the mistake —
but only because someone wrote that test.

Step 4 captures the **original** token ids, which is why
`test_labels_hold_original_tokens_not_masked_ones` exists: an implementation
that recorded the post-masking ids would train the model to predict `[MASK]`
and would report excellent accuracy doing it.

### `SequenceClassificationDataset`

Encodes frame 0 only, with special tokens, padded to `max_length`. Frame 0 only
because a classification example is one sequence with one label; the k-frame
expansion belongs to pretraining, where every frame is independent data.

### `subsample_labelled`

```python
per_class = max(1, budget // max(1, len(by_class)))
```

The label-scarcity knob, and it is class-balanced by construction rather than by
luck. `test_label_budget_is_class_balanced` pins it. An unbalanced n=100 subset
would confound label scarcity with class imbalance, and the resulting curve
would be uninterpretable.

---

# 14. `baselines.py` — the CNN control

134 lines, and the most important 134 lines in the repository for the
credibility of the result.

```
input_ids (B, T)
  -> Embedding(V, E)                        -> (B, T, E)
  -> transpose                              -> (B, E, T)
  -> parallel Conv1d(E -> F, k) + BN + GELU -> list of (B, F, T)
  -> masked global max-pool over T          -> list of (B, F)
  -> concat                                 -> (B, len(K) * F)
  -> Dropout -> Linear -> logits            -> (B, num_labels)
```

```python
embedding_size: int = 128
num_filters: int = 128
kernel_sizes: Tuple[int, ...] = (3, 5, 7)
dropout_prob: float = 0.2
```

The kernel sizes are chosen from biology, not from habit. With 3-mer tokens,
kernels of 3, 5 and 7 span **9, 15 and 21 bp** — the scale of canonical
regulatory motifs such as TATA boxes and transcription-factor binding sites. A
baseline whose receptive field was wrong for the task would not be a fair
control.

**Masked global max-pooling** is the detail that makes it correct. Padding
positions are set to `-inf` before the max, so a padded batch gives the same
answer as an unpadded one — `test_cnn1d_padding_positions_are_masked` is the
CNN's counterpart to the transformer's padding test. Without it, a short
sequence in a long batch would pool over whatever the padding embedding
happened to produce.

Why a CNN at all? Because "the transformer helped" and "any learned model
helped" are different claims, and only a non-transformer control separates
them. 263,937 parameters against the transformer's 905,729 — a comparable
budget, a completely different inductive bias. On the paper-faithful benchmark
it placed **second of five**, ahead of full fine-tuning. That is information.

---

# 15. `train.py`

421 lines, three entry points: `pretrain`, `finetune_once`, `cross_validate`.
The protocol logic is dissected in chapter 20; this is the shape of the file.

| Function | Role |
|---|---|
| `pretrain` | stage 1 loop, checkpointing, history |
| `finetune_once` | train one model on one split, early stop, restore best |
| `stratified_folds` | fold assignment, exported so non-neural arms share it |
| `_stratified_split` | the inner split for nested CV |
| `cross_validate` | outer loop, LR grid, degeneracy handling |
| `predict_and_score` | `@torch.no_grad()` evaluation |

The dependency direction is worth noting: `cross_validate` calls
`finetune_once`, which calls `predict_and_score`. Nothing calls upward. That is
what let the regression test of §22.2 monkeypatch `finetune_once` and observe
exactly which indices `cross_validate` hands it — a testable seam that exists
because the layering is clean.
