# 19. One sequence, traced end to end

Everything in Parts II to IV described a stage. This chapter takes a single
real sequence and follows it all the way through, printing what is actually in
the tensors at each step. Every number below was produced by running the code;
nothing is illustrative.

The ending is not the one you would expect, and it is the most useful part.

## 19.1 The sequence

The first positive in `data/promoters_chr22_paper.csv`:

```text
name:  XKR3_2
label: 1  (promoter)
length: 600 bp
first 60 bp:
  ACAGCTATAGCATAGTTTGTTTGAACTGAAATTCACATAAAATAATCATATTGAAGTCCA
GC fraction: 0.3033
```

A real EPDnew promoter on chromosome 22, windowed −200..+400 around its TSS per
Supplementary Text S2 (§17.2). Note the GC fraction — **0.3033** — and hold on
to it; it is the point of the chapter.

## 19.2 Tokenisation

```text
frames: 3
tokens per frame: [200, 199, 199]
frame 0, first 8 tokens:
  ['ACA', 'GCT', 'ATA', 'GCA', 'TAG', 'TTT', 'GTT', 'TGA']
```

Three frames, because `k = 3` (§6.2). Frame 0 gets 200 tokens from 600 bases;
frames 1 and 2 get 199, because dropping one or two leading bases leaves a
shorter remainder. Within each frame the tokens do not overlap — `ACA` then
`GCT`, not `ACA`, `CAG`, `AGC`.

For a classification example only frame 0 is used (§13). All three frames are
used in pretraining, which is why 34,886 windows produce 104,658 training
items.

## 19.3 Encoding

```text
encoded type: list        <- NOT a dict; see §5.5
length: 202               <- 200 tokens + [CLS] + [SEP]
first 10 ids: [1, 10, 63, 20, 60, 82, 98, 73, 90, 13]
last 6 ids:   [81, 93, 33, 8, 15, 2]
```

Id `1` at the front is `[CLS]`; id `2` at the end is `[SEP]`. Ids 0–4 are the
special tokens, so every k-mer id is ≥ 5 — `ACG`, for instance, is id **12**.

Reading the first few by hand: `ACA` → 10, `GCT` → 63, `ATA` → 20. You can
verify any of these with `tok.stoi['ACA']`, and the fact that you *can* is the
value of a vocabulary generated deterministically from `k` rather than loaded
from a file.

## 19.4 Batching and the mask

```text
input_ids:  (1, 202)
mask sum:   202          <- every position is a real token
```

One sequence, so nothing is padded and the mask is all ones. In a real batch of
mixed lengths the shorter sequences carry zeros, which become `-inf` in the
attention bias (§7.3) so that padding contributes nothing. The test that this
makes no difference to real tokens is
`test_padding_does_not_change_real_token_outputs`.

## 19.5 Through the model

```text
params: 905,729

after embeddings:  (1, 202, 256)
encoder output:    (1, 202, 256)
CLS slice:         (1, 256)
logits:            (1, 1)
```

Four shapes, and each is a chapter:

**`(1, 202, 256)` after embeddings.** The ids became vectors. Internally this
was `(1, 202, 128)` — the factorised embedding width `E` — then projected up to
`H = 256` (§7.4). The projection is why the two widths can differ at all.

**`(1, 202, 256)` out of the encoder.** Same shape in, same shape out. The
transformer block does not change dimensionality; it *rewrites* each token's
vector using the others. Two blocks ran, and they were the same block applied
twice (§9.1).

**`(1, 256)` for the `[CLS]` slice.** `h[:, 0]` — position 0 of every sequence
in the batch. Because attention let that position read all 202 others, its
vector is a summary of the whole window (§18.1).

**`(1, 1)` logits.** `Linear(256, 1)`, 257 parameters, turning the summary into
one number.

A sigmoid converts the logit to a probability. On a freshly initialised model
that probability is near 0.5 and differs on every run, because the weights are
random — if you run the trace yourself you will get a different value from the
one printed here, and that is correct behaviour, not a discrepancy.

## 19.6 The trained model's answer

Now the deployed classifier, loaded from `classifier.pt` with its own config
and tokenisation read out of the file (§23.1):

```text
window_bp:   300
max_length:  102
logit:       -1.8986
probability: 0.1303
```

**0.1303.** The model says this is *not* a promoter.

It is a promoter. The label says so, EPDnew says so, and the window was built
around a curated TSS.

## 19.7 Why it is wrong, and why that is the right ending

The temptation is to look for a bug — a framing error, an off-by-one in the
window, a tokenisation mismatch between training and inference. That hypothesis
was checked during this project: five promoters and five background windows
were probed in both the 300 bp and 600 bp formats, and the endpoint handles
both correctly. There is no bug here.

Go back to the first panel of this chapter. **GC fraction 0.3033.**

The population of promoters is GC-rich; this one is not. And chapter 22.4
established that the dataset this classifier was trained on is largely
separable *on GC content alone* — a two-coefficient logistic regression reaches
0.7993 F1 on it. A model trained on that dataset has every incentive to become
an elaborate GC detector, because on that data a GC detector is almost
optimal.

So when a GC-poor promoter arrives, the model does exactly what its training
rewarded: it calls it background. The error is not a defect in the code. It is
the composition shortcut, showing up in a single prediction.

This is what the chain of reasoning looks like when it works:

| Observation | Chapter |
|---|---|
| Model misses a real promoter | here |
| That promoter is GC-poor (0.3033) | here |
| The training task is separable on GC alone | §22.4 |
| So the model learned GC, not promoter structure | §21.1 |
| Which is why GC-matched negatives were built | §17.3 |
| And why the deployed classifier should be retrained | §27.3 |

**The model's held-out F1 is 0.8485.** It is also wrong about the first
promoter in the file, for a reason that is fully explained by a measurement
decision made three chapters earlier. Both of those are true at once, and a
reader who has only seen the 0.8485 does not understand the model.

> **Try this.** Run the trace yourself on a *GC-rich* promoter — filter the CSV
> for `label == 1` and GC > 0.55 — and watch the probability go the other way.
> Then do the same for a GC-rich *negative*. The pattern you find is the finding
> of chapter 22, rediscovered one sequence at a time.

## 19.8 The code

The whole trace, for repeating it:

```python
import sys, torch, pandas as pd
sys.path.insert(0, 'src')
from logo.tokenizer import KmerTokenizer
from logo.config import LogoConfig
from logo.model import LogoForSequenceClassification

df = pd.read_csv('data/promoters_chr22_paper.csv')
row = df[df.label == 1].iloc[0]
seq = row['sequence']

blob = torch.load('runs/chr22-3mer-long/classifier.pt',
                  map_location='cpu', weights_only=False)
meta = {k: v for k, v in blob.items() if k != 'model_state_dict'}

tok = KmerTokenizer(meta['kmer'])
cfg = LogoConfig(**meta['config'])
model = LogoForSequenceClassification(
    cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id)
model.load_state_dict(blob['model_state_dict'])
model.eval()

ids = tok.encode(seq[:cfg.sequence_bp], frame=0, add_special_tokens=True,
                 max_length=meta['max_length'], pad_to_max_length=True)
x = torch.tensor([ids])
mask = (x != tok.pad_id).long()

with torch.no_grad():
    logit = model(input_ids=x, attention_mask=mask)["logits"]
print(float(torch.sigmoid(logit[0, 0])))
```

Note the pattern: **the artifact tells you how to use it.** `meta['kmer']`,
`meta['config']` and `meta['max_length']` all come out of the file, so nothing
here is hard-coded and nothing can drift out of step with the weights. That is
§23.1's argument, in nine lines.
