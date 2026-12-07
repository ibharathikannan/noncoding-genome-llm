# Architecture figures

Four diagrams, increasing in complexity. Rebuild them with:

```
python docs/architecture/build_diagrams.py
```

They are generated, not drawn, so a change to the model is one edit away from
a correct figure. `preview.html` shows all four side by side in a browser.

| Figure | State | What it is |
| --- | --- | --- |
| [A · As implemented](01-as-implemented.svg) | **built, benchmarked** | The LOGO encoder with a `[CLS]` head. Attention only, no convolution. 905,729 parameters. |
| [B · Paper's Conv1D module](02-paper-conv1d.svg) | **built, benchmarked** | Adds the multi-scale Conv1D module between the embeddings and the Transformer, per Supplementary Text S2/S7. 1,758,721 parameters. |
| [C · Pooled head](03-pooled-head.svg) | **built, benchmarked** | Replaces `[CLS]`-only pooling with `[CLS] ⊕ mean ⊕ max` (`pooling="cls_mean_max"`). 906,241 params (linear, 0.7775 AUROC) / 1,102,593 params (MLP, 0.7618 AUROC). |
| [D · Parallel hybrid](04-parallel-hybrid.svg) | **built, benchmarked** | Runs pretrained pooled LOGO and 1D CNN motif scanner side by side with linear late fusion (1,172,481 params, 0.8359 AUROC), frozen-branch ablations, and width-matched 1D CNN control (0.9131 AUROC). |

## Why this ladder

Each step is motivated by a measurement, not by a guess at what might help.

**A → B.** Figure A is what the project first benchmarked, and on k=3
shuffled negatives a 263,937-parameter 1D CNN reaches AUROC 0.8960 against its
0.6873. But the paper's title is *Integrating convolution and self-attention*,
and Supplementary Text S2 puts a multi-scale Conv1D module before the
Transformer; Text S7 credits it with roughly +3% median AUC in the paper's own
ablation. Without B, "a CNN beats the pretrained transformer" is a statement
about LOGO *minus its convolution*, which is not a statement about LOGO.

**B → C.** `[CLS]` is one position of a two-layer encoder pretrained for
masked-token prediction. Nothing in that objective trains it to summarise a
sequence. If the pretrained signal is present but not reachable through that
one vector, a pooled head will find it and a `[CLS]` head will not — so this
separates "the encoder learned little" from "the head cannot read it".

**C → D.** If convolution carries the local motif signal and attention carries
longer-range context, the two should be complementary rather than rivals.
Late fusion tests that directly, and freezing either branch in turn says how
much each contributes.

## Reading the diagrams

Arrows carry the tensor name on the left and its shape on the right, with `B`
the batch and `T = 102` tokens — 300 bp of 3-mers plus `[CLS]` and `[SEP]`.
Box colour repeats the role the label already gives, so nothing depends on
colour alone.
