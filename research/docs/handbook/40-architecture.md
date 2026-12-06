# Part III · The architecture

# 9. What makes it ALBERT, and what makes it LOGO

## 9.1 Cross-layer parameter sharing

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

Parameters stop growing with depth. A 12-layer shared model costs what a
1-layer model costs. The trade is capacity for size, and ALBERT's finding was
that the trade is frequently worth taking — a shared-weight model can be made
deeper or wider for the same budget.

With LOGO's `L = 2` the saving is one block, which is small. This project keeps
it because it is part of the architecture being reproduced, and because
`test_cross_layer_sharing_actually_shares` verifies the weights really are the
same tensor rather than two copies that happen to be initialised identically.
That distinction is invisible at construction and obvious after one training
step, which is exactly the kind of thing a test should catch.

## 9.2 The three ideas together

| Idea | What it buys | What it costs |
|---|---|---|
| Cross-layer sharing | parameters flat in depth | less per-layer specialisation |
| Factorised embedding | table is `V×E` not `V×H` | one extra projection |
| No NSP | simpler objective, no sentence pairs | no inter-segment signal |

None is individually novel. The contribution is showing the combination holds up
on genomic sequence at a parameter count an order of magnitude below the
contemporary default.

## 9.3 The configuration, in full

From `src/logo/config.py :: LogoConfig`, with the paper's values:

| Field | Value | Meaning |
|---|---|---|
| `num_hidden_layers` | 2 | transformer blocks (shared) |
| `embedding_size` | 128 | E, the token-embedding width |
| `hidden_size` | 256 | H, the contextual width |
| `num_attention_heads` | 8 | A, parallel attention subspaces |
| `intermediate_size` | 1024 | FFN width (4H) |
| `max_position_embeddings` | 512 | longest sequence the model can index |
| `type_vocab_size` | 2 | BERT segment ids; unused, kept for fidelity |
| `sequence_bp` | 1000 | pretraining window in bases |
| `kmer` | 3 | token size; vocabulary is 5^k + 5 |
| `share_layer_weights` | `True` | the ALBERT trick |
| `tie_mlm_decoder` | `True` | MLM output reuses the embedding matrix |
| `mlm_probability` | 0.15 | fraction of tokens selected for masking |
| `mask_replace_prob` | 0.80 | of those, replaced with `[MASK]` |
| `random_replace_prob` | 0.10 | of those, replaced with a random k-mer |
| `hidden_dropout_prob` | 0.0 | — |
| `attention_probs_dropout_prob` | 0.0 | — |
| `layer_norm_eps` | 1e-12 | — |
| `weight_decay` | 0.01 | Adam |
| `adam_epsilon` | 1e-6 | Adam |
| `max_grad_norm` | 1.0 | gradient clipping |
| `seed` | 42 | — |

Two entries deserve comment.

**`tie_mlm_decoder`.** The masked-LM head projects hidden states back to
vocabulary logits. Tying means it reuses the input embedding matrix transposed
rather than learning a second `V × E` matrix. Beyond the parameter saving there
is a representational argument: the same notion of "what token is this" should
serve both reading and writing.

**`learning_rate`.** `LogoConfig` carries the paper's `1e-5`. That value is
correct for pretraining and, as chapter 22 shows at length, catastrophically
wrong for fine-tuning the small classification head — a control trained at
`1e-5` simply fails to converge and then looks like a baseline the method beats.
Fine-tuning learning rates are now selected per fold from a grid.

## 9.4 Reading `model.py`

The file defines five things, in dependency order:

| Class | Responsibility |
|---|---|
| `LogoEmbeddings` | word + position + type, LayerNorm, dropout, projection E→H |
| `LogoLayer` | one post-LN transformer block |
| `LogoEncoder` | applies the block L times (shared or not) |
| `LogoForMaskedLM` | encoder + tied decoder, cross-entropy with `ignore_index` |
| `LogoForSequenceClassification` | encoder + `[CLS]` pooling + `Linear(H, 1)` |

Plus two helpers: `count_parameters` and `parameter_report`, which exist for the
fidelity check in the next chapter.

---

# 10. Fidelity, and how to prove it cheaply

## 10.1 The parameter count as a test

Here is the most transferable idea in this handbook.

**If a paper reports parameter counts, you can verify your architecture is
correct before training anything at all.** Shapes are determined entirely by the
configuration. If your count matches at every setting the paper reports, then
your layer widths, your vocabulary construction and your factorisation are all
right — and you have learned that in seconds rather than after a training run
that was doomed from the start.

```python
REFERENCE_PARAMETER_COUNTS = {3: 939_786, 4: 1_004_286, 5: 1_326_786, 6: 2_939_286}
```

`test_parameter_count_matches_table_s1` asserts agreement within 0.5% at
k = 3, 4, 5, 6. Measured:

| k | vocabulary | this implementation | Table S1 | difference | relative |
|---:|---:|---:|---:|---:|---:|
| 3 | 130 | 938,754 | 939,786 | 1,032 | 0.110% |
| 4 | 630 | 1,003,254 | 1,004,286 | 1,032 | 0.103% |
| 5 | 3,130 | 1,325,754 | 1,326,786 | 1,032 | 0.078% |
| 6 | 15,630 | 2,938,254 | 2,939,286 | 1,032 | 0.035% |

## 10.2 The second test, which is the clever one

A match within 0.5% is reassuring. The constant offset is *evidence*.

```python
def test_parameter_offset_is_vocabulary_independent():
    """If the residual scaled with k, the vocabulary-sized tensors would be
    wrong. A constant offset proves they are right."""
```

The difference is **exactly 1,032 at every k**. Because it does not scale with
vocabulary, the `V × E` embedding table and the `V`-length decoder bias must
both be correct — those are the only tensors whose size depends on `k`. The
discrepancy therefore lives in some fixed-size component, most plausibly a
bookkeeping difference in what the authors counted (an optimiser slot, a
pooler the released code includes and the description omits).

A *varying* offset would have meant a real structural error, and would have been
indistinguishable from this one if you only looked at a single `k`. Checking the
*shape of the error* rather than its size is the move worth stealing.

## 10.3 The full fidelity test inventory

| Test | What it pins |
|---|---|
| `test_vocab_size_is_five_to_the_k` | vocabulary construction |
| `test_supplementary_text_s1_worked_example` | the paper's own tokenisation example |
| `test_token_count_matches_paper` | tokens per window |
| `test_all_frames_are_distinct_and_k_of_them` | k frames, no duplicates |
| `test_encode_decode_roundtrip` | ids survive a round trip |
| `test_non_acgt_becomes_n_not_unk` | ambiguity handling |
| `test_soft_masked_repeats_are_upper_cased` | hg19 lowercase repeats |
| `test_window_index_rejects_n_runs` | unsequenced-region filtering |
| `test_parameter_count_matches_table_s1` | every layer width |
| `test_parameter_offset_is_vocabulary_independent` | the vocabulary-sized tensors |
| `test_embedding_is_factorised` | E ≠ H with a projection |
| `test_cross_layer_sharing_actually_shares` | one block, not two copies |
| `test_padding_does_not_change_real_token_outputs` | attention masking |
| `test_masking_rate_and_split` | 15% / 80-10-10 |
| `test_special_tokens_are_never_masked` | no free accuracy |
| `test_labels_hold_original_tokens_not_masked_ones` | MLM label construction |
| `test_frozen_encoder_blocks_gradients` | the linear-probe arm is really frozen |
| `test_checkpoint_roundtrip_preserves_encoder` | save/load is lossless |
| `test_model_can_overfit_a_tiny_set` | the training loop can learn at all |
| `test_mlm_loss_decreases_on_learnable_data` | stage 1 optimises |
| `test_metrics_on_a_known_confusion_matrix` | the metric code itself |
| `test_auroc_endpoints` | AUROC edge cases |
| `test_aggregate_folds_reports_std` | fold aggregation |
| `test_label_budget_is_class_balanced` | scarcity sampling |
| `test_stratified_split_keeps_both_classes_and_is_disjoint` | inner-split construction |
| `test_cross_validate_never_stops_on_the_outer_fold` | the protocol fix of §22.2 |

Plus four for the CNN baseline. 41 in total.

## 10.4 Scaling decisions, recorded

Condition 2 of the brief. Every departure from the published setup, with its
reason, from `runs/chr22-3mer-long/scaling_decisions.json`:

| Dimension | Reference | This project | Reason |
|---|---|---|---|
| Hardware | 4× Tesla V100 32 GB | 1× RTX 5060 Laptop 8 GB | what is available |
| Effective batch | 2,048 | 48 | the reference needs 17,016 MiB *per GPU*; gradient accumulation matches the effective batch where it affects the learning rate |
| Corpus | full hg19, >180M records | chr22, 34,886 windows (34.9 Mbp), 104,658 items | corpus size is the independent variable of the planned scaling study, so reducing it is a design choice as well as a constraint |
| Steps | 4,000/epoch × many | 9,000 total | Table S5 shows 0.885 after one epoch against a 0.894 plateau, and Table S8 shows two epochs capture most of the downstream benefit — short runs are informative, not merely cheap |
| Precision | not stated | bf16 | roughly halves activation memory |
| Framework | TensorFlow | PyTorch | approved 2 Dec 2026; the released code also targets a CUDA release predating this hardware |

This table is also rendered as a page in the dashboard, because a supervisor
will ask and a JSON file is not an answer.
