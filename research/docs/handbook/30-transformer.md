# 7. Embeddings

## 7.1 What an embedding is

A token id is a meaningless integer — `ACG` being id 7 says nothing about `ACG`.
An **embedding** is a lookup table mapping each id to a learned vector. The
vectors start random and become meaningful through training.

```python
nn.Embedding(vocab_size, embedding_size)   # a (V, E) matrix
```

Feed it ids of shape `(B, T)` and it returns `(B, T, E)`. Mechanically it is a
row lookup, nothing more. All the learning is in making the rows useful.

The reason this works is that gradient descent has a strong incentive to place
tokens that behave similarly near each other in the space: if two k-mers appear
in similar contexts, giving them similar vectors reduces loss. Nobody specifies
that; it falls out.

## 7.2 Three embeddings, summed

`src/logo/model.py :: LogoEmbeddings` adds three together:

```python
x = (self.word_embeddings(input_ids)        # which k-mer is this?
     + self.position_embeddings(pos_ids)    # where in the sequence is it?
     + self.token_type_embeddings(...))     # which segment? (unused here)
```

**Position embeddings exist because attention has no sense of order.** Attention
computes relationships between all pairs of tokens simultaneously; permute the
input and the output permutes identically. Without a position-dependent signal,
`ACG TTT` and `TTT ACG` would be indistinguishable. Adding a learned vector per
position is what tells the model token 5 came before token 6.

Summing rather than concatenating may look odd — surely the model cannot
separate "which token" from "where"? In a high-dimensional space it largely can,
because the two sets of vectors are free to occupy near-orthogonal subspaces,
and training arranges exactly that. It is also far cheaper than concatenation,
which would widen every downstream layer.

`token_type_embeddings` is BERT's sentence-A / sentence-B marker. LOGO discards
next-sentence prediction so it is always zero here. It is kept only because the
parameter count must match Table S1 — a small example of fidelity costing
something, and of why you should not "tidy away" parts of an architecture you
are reproducing.

After summing, a LayerNorm and dropout are applied, then the projection to
hidden size described in §7.4.

## 7.3 The attention mask

Batched sequences must be equal length, so short ones are padded. Padding must
not influence the result. The mask is a `(B, T)` tensor of 1s for real tokens
and 0s for padding, built by comparison with the pad id:

```python
attention_mask = (input_ids != tokenizer.pad_id).long()
```

Inside attention it becomes an additive bias of `-inf` at padded positions, so
after the softmax those positions receive exactly zero weight:

```python
# src/logo/model.py :: LogoLayer.forward
bias = torch.zeros(b, 1, 1, t, ...).masked_fill(
    attention_mask[:, None, None, :] == 0, float("-inf"))
```

The shape `(B, 1, 1, T)` broadcasts across heads and query positions — every
query, in every head, is told to ignore the same padded keys.

`test_padding_does_not_change_real_token_outputs` verifies this: the output for
real tokens must be bit-for-bit identical with and without padding appended. If
that test ever fails, every batched result in the project is suspect, because
scores would depend on what else happened to be in the batch.

## 7.4 Factorised embeddings — LOGO's first ALBERT trick

Standard BERT uses one width everywhere: embedding size equals hidden size.
ALBERT separates them, and LOGO follows:

- `embedding_size E = 128`
- `hidden_size H = 256`
- a learned `nn.Linear(E, H)` projection between them

The paper's justification, quoted in the docstring: *"hidden layers are meant to
learn context-dependent representations"*, so `H` should exceed `E`, while the
embedding table cost stays `V × E` rather than `V × H`.

The reasoning is worth internalising because it generalises. A token embedding
is **context-independent** — `ACG` gets the same vector wherever it appears. The
hidden states are **context-dependent** — they encode this particular `ACG` in
this particular neighbourhood. There is no principled reason the context-free
table needs to be as wide as the contextual one, and the table is the part that
scales with vocabulary. At `k=6`, `V = 15,630`, so halving its width saves
around a million parameters in a model that only has three.

`test_embedding_is_factorised` asserts the projection exists and has the right
shape, so nobody can "simplify" it away.

---

# 8. Attention and the transformer block

## 8.1 The intuition

Each token asks: *which other tokens should I pay attention to, and what should
I take from them?*

Three vectors per token, each a learned linear projection of its hidden state:

- **Query** — what I am looking for
- **Key** — what I offer
- **Value** — what I pass on if selected

Token *i* scores every token *j* by `query_i · key_j`. Those scores go through a
softmax into weights that sum to 1. The output for *i* is the weighted sum of
all `value_j`.

So attention is a **soft, learned, content-based lookup**. The contrast with a
convolution is the point: a convolution sees a fixed window around each
position, whereas attention can relate position 3 to position 300 directly, in
one step, if the content warrants it. For regulatory DNA — where a binding site
far upstream can determine what a promoter does — that is exactly the inductive
bias you want, and it is the central argument for using a transformer here at
all.

The cost is quadratic: attention computes `T × T` scores. At `T = 333` tokens
(1,000 bp at k=3) that is fine. It is the reason genome models cannot trivially
be given megabase context windows.

## 8.2 Why "scaled" dot product

```text
                                 Q Kᵀ
    Attention(Q, K, V) = softmax( ———— ) V
                                   √d
```

The `√d` divisor is not decoration. The dot product of two *d*-dimensional
random vectors has variance proportional to *d*. Without scaling, large *d*
produces large scores, the softmax saturates towards one-hot, and the gradient
through it vanishes — the model stops learning in a way that looks like a bad
learning rate but is not. Dividing by `√d` keeps the score variance near 1.

This project uses PyTorch's fused kernel, which is faster and more
memory-efficient than an explicit implementation and handles the masking:

```python
ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=...)
```

## 8.3 Multi-head attention

One attention operation produces one kind of relationship. Multi-head splits the
hidden size into `A` independent heads, each with its own Q/K/V projections,
runs attention in parallel, and concatenates the results.

With `H = 256` and `A = 8`, each head works in 32 dimensions. One head might
track local composition, another a longer-range periodicity. The reshape:

```python
def _shape(self, x):
    b, t, _ = x.shape
    return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
    # (B, T, H) -> (B, A, T, H/A)
```

`LogoConfig.__post_init__` enforces that `H` divides by `A`, because `256 % 7`
would otherwise produce a confusing crash deep inside the reshape rather than a
clear message at construction.

> **Try this.** Set `num_attention_heads=1` in a scratch `LogoConfig` and
> compare the parameter count to `A=8`. They are identical — splitting into
> heads changes how the hidden dimension is partitioned, not how many
> parameters there are. A surprising number of people assume otherwise.

## 8.4 The full block

`src/logo/model.py :: LogoLayer.forward`, reduced to its skeleton:

```python
ctx = scaled_dot_product_attention(q, k, v, ...)
x = self.attn_norm(x + self.dropout(self.attn_out(ctx)))   # residual + norm
y = self.ffn_out(F.gelu(self.ffn(x)))                      # feed-forward
return self.ffn_norm(x + self.dropout(y))                  # residual + norm
```

Two sub-layers, each wrapped identically: `LayerNorm(x + Sublayer(x))`.

**The residual connection `x + …`** gives the gradient a path that skips the
sublayer entirely. Without it, deep stacks do not train — the signal degrades
multiplicatively through the layers. This single idea is what made depth
practical, and it is why you should be suspicious of any custom block that
omits it.

**LayerNorm** normalises each token's vector to zero mean and unit variance,
then applies a learned scale and shift. It keeps activations in a stable range
across layers, which in turn keeps gradients well-behaved.

Note this is **post-LayerNorm** — the norm comes *after* the residual add,
matching BERT and ALBERT. Modern models often use pre-LayerNorm, which trains
more stably at depth and usually needs less warmup. This project keeps post-LN
because it is reproducing a specific paper; at `L = 2` the difference is
immaterial, but at `L = 24` it would not be. If you ever port this architecture
to a deeper setting, that is the first thing to revisit.

**The feed-forward network** expands to `intermediate_size = 4 × H = 1024`,
applies GELU, and contracts back. The division of labour is clean: attention
mixes information *between* tokens; the FFN transforms each token
*independently*. Alternating the two is the transformer.

GELU rather than ReLU, again following the reference. The practical difference
is small; the fidelity argument is that you do not change things you are not
measuring.

## 8.5 Putting a forward pass together

For one batch of DNA at `k=3`, 1,000 bp windows, `L=2`:

| step | tensor | shape |
|---|---|---|
| token ids | `input_ids` | (B, 335) |
| word + position + type | embeddings | (B, 335, 128) |
| projection to hidden | after `projection` | (B, 335, 256) |
| per head | q, k, v | (B, 8, 335, 32) |
| attention output | `ctx` | (B, 8, 335, 32) |
| merged heads | after `attn_out` | (B, 335, 256) |
| FFN inner | after `ffn` | (B, 335, 1024) |
| block output | `x` | (B, 335, 256) |
| **repeat the same block once more** | | |
| `[CLS]` slice | `h[:, 0]` | (B, 256) |
| classifier | `logits` | (B, 1) |

335 is 333 k-mer tokens plus `[CLS]` and `[SEP]`.

> **Try this.** Insert a `print(x.shape)` at each stage of `LogoLayer.forward`
> and run one batch. Confirm the `(B,T,H) → (B,A,T,H/A) → (B,T,H)` round trip.
> Doing this once makes every subsequent transformer you read legible.
