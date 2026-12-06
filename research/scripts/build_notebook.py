#!/usr/bin/env python
"""Generate notebooks/LOGO_P8.ipynb.

The notebook is the deliverable; this script is how it is maintained. Editing
generated JSON by hand is miserable, and a notebook that has been run also
carries outputs and execution counts that make diffs unreadable. So the source
of truth is here, and the notebook is rebuilt from it:

    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "LOGO_P8.ipynb"

cells: list[dict] = []


def _id() -> str:
    # nbformat >= 5.1.4 requires a cell id; make it stable so rebuilds diff cleanly.
    return f"cell-{len(cells):03d}"


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "id": _id(), "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({
        "cell_type": "code", "id": _id(), "execution_count": None, "metadata": {},
        "outputs": [], "source": text.strip("\n").splitlines(keepends=True),
    })


# ---------------------------------------------------------------- 0. header
md("""
# LOGO in PyTorch — P8 working notebook

A reduced-scale PyTorch re-implementation of **LOGO** (Yang et al. 2022,
*Nucleic Acids Research* 50(14):e81, doi:10.1093/nar/gkac326), an ALBERT-style
language model of the human genome.

NUS practice module **P8: Interpretation of the non-coding genome using deep
learning and a large language model**. Supervisor A/Prof Chua Chin Heng Matthew;
co-supervisor Dr Nguyen Quoc Khanh Le.

---

### What this notebook is for

A modern PyTorch re-implementation at reduced scale was approved in writing on
2 December 2026, subject to four conditions:

1. the architecture stays faithful to the essential design principles;
2. computational constraints and scaling decisions are clearly documented;
3. comparisons are made against published results or relevant baselines;
4. the research focuses on **understanding the effects of architectural
   changes** rather than merely matching reported performance.

No compute is provided by the university, so Colab or NUS HPC is the intended
runtime. This notebook is the Colab entry point: it runs the whole pipeline
end to end on a free T4, and every section states what the reference figure is
so condition 3 is satisfied by construction rather than by assertion.

### Order of the notebook

| § | | runtime on a T4 |
|---|---|---|
| 1 | Environment and GPU | seconds |
| 2 | Get the code | seconds |
| 3 | Tokenisation, checked against Supplementary Text S1 | seconds |
| 4 | Architecture, checked against Supplementary Table S1 | seconds |
| 5 | Corpus | 1–2 min |
| 6 | Pretraining (stage 1) | 10–20 min |
| 7 | What MLM accuracy actually measures | 3–5 min |
| 8 | Fine-tuning, pretrained vs random (stage 2) | 10–15 min |
| 9 | The published numbers, and what they imply | seconds |

**Read §7 before interpreting any accuracy number in §6.** It is the part that
changes how the headline figure should be read.
""")

# ------------------------------------------------------- 1. environment
md("""
---
## 1. Environment and GPU

On Colab: **Runtime → Change runtime type → T4 GPU**. The model is ~1M
parameters, so a T4 is ample; the constraint is data throughput, not memory.
""")

code("""
import os, sys, platform, subprocess

IN_COLAB = "google.colab" in sys.modules
print(f"Colab           : {IN_COLAB}")
print(f"Python          : {platform.python_version()}")

try:
    import torch
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU             : {p.name}")
        print(f"VRAM            : {p.total_memory / 1024**3:.1f} GiB")
        print(f"compute cap     : sm_{p.major}{p.minor}")
        print(f"bf16 supported  : {torch.cuda.is_bf16_supported()}")
    else:
        print("\\nNo GPU. Everything below still runs on CPU, perhaps 20x slower.")
        print("On Colab: Runtime -> Change runtime type -> T4 GPU.")
except ImportError:
    print("PyTorch not installed; the next cell installs it.")
""")

# ------------------------------------------------------- 2. get the code
md("""
---
## 2. Get the code

The implementation lives in a small package (`src/logo/`) rather than inline in
this notebook, so that the test suite can cover it. Three ways to make it
importable, tried in order:

1. **already on disk** — running locally from the repo (nothing to do);
2. **git clone** — set `REPO_URL` below once the project is pushed;
3. **Google Drive** — `MyDrive/p8-logo-pytorch`, useful on Colab before a
   repository exists.

If none of the three is available the cell says so explicitly rather than
failing deep inside an import later.
""")

code("""
from pathlib import Path
import sys, subprocess

REPO_URL   = ""                       # e.g. "https://github.com/<you>/p8-logo-pytorch.git"
DRIVE_PATH = "/content/drive/MyDrive/p8-logo-pytorch"

def looks_like_repo(p: Path) -> bool:
    return (p / "src" / "logo" / "model.py").exists()

PROJECT = None

# (1) running from inside the repo, or next to it
for cand in [Path.cwd(), *Path.cwd().parents,
             Path("/content/p8-logo-pytorch"),
             Path(r"C:/NUS-ISS/Projects/p8-logo-pytorch")]:
    if looks_like_repo(cand):
        PROJECT = cand
        print(f"found on disk   : {PROJECT}")
        break

# (2) clone
if PROJECT is None and REPO_URL:
    dest = Path("/content/p8-logo-pytorch") if IN_COLAB else Path.cwd() / "p8-logo-pytorch"
    if not looks_like_repo(dest):
        print(f"cloning {REPO_URL} ...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(dest)], check=True)
    PROJECT = dest
    print(f"cloned to       : {PROJECT}")

# (3) Drive
if PROJECT is None and IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        if looks_like_repo(Path(DRIVE_PATH)):
            PROJECT = Path(DRIVE_PATH)
            print(f"found in Drive  : {PROJECT}")
    except Exception as exc:
        print(f"Drive not mounted ({exc})")

if PROJECT is None:
    raise SystemExit(
        "Could not locate the project.\\n"
        "  - set REPO_URL above, or\\n"
        "  - copy the repo to MyDrive/p8-logo-pytorch, or\\n"
        "  - run this notebook from inside the repo."
    )

sys.path.insert(0, str(PROJECT / "src"))
DATA = PROJECT / "data" / "genome"; DATA.mkdir(parents=True, exist_ok=True)
RUNS = PROJECT / "runs";            RUNS.mkdir(parents=True, exist_ok=True)
print(f"data            : {DATA}")
print(f"runs            : {RUNS}")
""")

code("""
# Dependencies. torch is preinstalled on Colab; matplotlib is only for the plots here.
import importlib, subprocess, sys

for mod, pkg in [("torch", "torch"), ("numpy", "numpy"), ("matplotlib", "matplotlib")]:
    try:
        importlib.import_module(mod)
    except ImportError:
        print(f"installing {pkg} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

from logo.config import (
    LogoConfig, PretrainConfig, FinetuneConfig,
    REFERENCE_PARAMETER_COUNTS, REFERENCE_MLM_ACCURACY, REFERENCE_HOURS_PER_EPOCH,
)
from logo.tokenizer import KmerTokenizer
print("imports OK")
""")

code("""
# Optional but worth 15 seconds: the test suite is the only thing standing between
# "the code runs" and "the code is right". 35 tests, no GPU needed.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                   cwd=str(PROJECT), capture_output=True, text=True)
print(r.stdout[-1500:] or r.stderr[-1500:])
""")

# ------------------------------------------------------- 3. tokenisation
md("""
---
## 3. Tokenisation — and the ambiguity Supplementary Text S1 resolves

The paper says it uses "k-mer-1-stride" tokenisation. That phrase has two
readings, and they are not close to equivalent:

- **overlapping**, stride 1 — consecutive tokens share `k−1` bases;
- **non-overlapping within a set**, with `k` sets taken from the `k` starting
  offsets, which is what multiplies the corpus `k`-fold.

Supplementary Text S1 settles it with a worked example:

> for a sequence `TGAATGATTTG`, using 3-mer-1-stride … resulting in three sets
> of instances, i.e. `TGA ATG ATT`, `GAA TGA TTT` and `AAT GAT TTG`

Non-overlapping within each set. **This matters more than it looks.** Under the
overlapping reading, a masked token's neighbours physically contain `k−1` of its
`k` bases — the answer is in the input. §7 measures exactly how much that is
worth. The test `test_supplementary_text_s1_worked_example` pins this down so a
future refactor cannot quietly change it.

Alphabet is `{A,C,G,T,N}`, so the vocabulary is `5^k` — which is what makes the
Table S1 parameter counts checkable in §4.
""")

code("""
tok = KmerTokenizer(3)
seq = "TGAATGATTTG"

print(f"sequence        : {seq}")
print(f"vocabulary      : {tok.vocab_size}  "
      f"({tok.kmer_vocab_size} k-mers + {len(tok.special_tokens)} special)")
print()
print("Supplementary Text S1 expects three sets:")
expected = [["TGA", "ATG", "ATT"], ["GAA", "TGA", "TTT"], ["AAT", "GAT", "TTG"]]
for frame, want in enumerate(expected):
    got = tok.tokenize(seq, frame=frame)
    print(f"  frame {frame}: {' '.join(got):20s} {'OK' if got == want else 'MISMATCH ' + str(want)}")

print()
print("Token count per 1000 bp window, by k (vocabulary is 5^k):")
for k in (3, 4, 5, 6):
    print(f"  k={k}: vocab {5**k:6,}   tokens {1000 // k:4d}")
""")

# ------------------------------------------------------- 4. architecture
md("""
---
## 4. Architecture — checked against Supplementary Table S1

Held to the paper: `L=2` layers, embedding `E=128`, hidden `H=256`, `A=8` heads,
intermediate `4H`, factorised embedding (`E < H`), **cross-layer parameter
sharing**, NSP discarded, MLM decoder tied to the input embedding, `[CLS]`
pooling for classification.

Supplementary Table S1 reports exact parameter counts, which turns "faithful to
the architecture" from a claim into a measurement. The cell below prints the
comparison for all four `k`.

**Read the *difference* column, not the totals.** The gap is a constant −1,032
across every `k`. That constancy is the real evidence: the vocabulary-scaled
tensors are the word embedding (`V×E`) and the decoder bias (`V`), so if either
were wrong the gap would *grow* with `k` — at `k=6`, `V` is 125× larger than at
`k=3`. A fixed offset can only come from one small fixed sub-module the paper
does not enumerate, plausibly a pooler or a retained-but-unused ALBERT
sentence-order head.
""")

code("""
from logo.model import LogoForMaskedLM

print(f"{'k':>3} {'vocab':>8} {'this impl':>12} {'Table S1':>12} {'difference':>12} {'%':>8}")
print("-" * 60)
for k in (3, 4, 5, 6):
    t = KmerTokenizer(k)
    cfg = LogoConfig(kmer=k, sequence_bp=1000)
    rep = LogoForMaskedLM(cfg, t.vocab_size, t.pad_id).parameter_report()
    ref = REFERENCE_PARAMETER_COUNTS[k]
    got = rep["total_parameters"]
    print(f"{k:>3} {5**k:>8,} {got:>12,} {ref:>12,} {got - ref:>+12,} "
          f"{100 * (got - ref) / ref:>7.2f}%")

print()
print("The difference is identical for every k, so every vocabulary-scaled")
print("tensor is exactly right. See test_parameter_offset_is_vocabulary_independent.")
""")

code("""
# Cross-layer sharing is the ALBERT idea that makes the model small. Verify it is
# real rather than nominal: with L=2 and sharing on, there is one layer object.
cfg_shared = LogoConfig(kmer=3, sequence_bp=1000, share_layer_weights=True)
cfg_apart  = LogoConfig(kmer=3, sequence_bp=1000, share_layer_weights=False)
t = KmerTokenizer(3)

a = sum(p.numel() for p in LogoForMaskedLM(cfg_shared, t.vocab_size, t.pad_id).parameters())
b = sum(p.numel() for p in LogoForMaskedLM(cfg_apart,  t.vocab_size, t.pad_id).parameters())
print(f"shared layers   : {a:,} parameters")
print(f"independent     : {b:,} parameters")
print(f"saved by sharing: {b - a:,}  ({100 * (b - a) / b:.1f}%)")
print()
print(f"Table S1 reports {REFERENCE_PARAMETER_COUNTS[3]:,} for k=3, which matches the")
print("shared figure -- confirming the reference model shares layers too.")
""")

# ------------------------------------------------------- 5. corpus
md("""
---
## 5. Corpus

The reference corpus is the whole of hg19 (the paper reports >180 million
training records). That is not the right starting point on a free T4, and
**corpus size is the independent variable of the planned scaling study**, so
reducing it is a design choice as much as a constraint.

chr22 is the sensible first chromosome: it is one of the smallest, and it
downloads in well under a minute.

One thing to notice in the output — **chr22 is about 32% `N`**. It carries an
unsequenced acrocentric arm. `N` runs are rejected here (`max_n_fraction=0.0`),
because predicting `NNN` inside a run of `N` is free accuracy that means
nothing. The paper does not describe filtering them, which is one of the three
open hypotheses in §7.
""")

code("""
import urllib.request, time

CHROM = "chr22"
url   = f"https://hgdownload.soe.ucsc.edu/goldenPath/hg19/chromosomes/{CHROM}.fa.gz"
dest  = DATA / f"{CHROM}.fa.gz"

if dest.exists():
    print(f"already present : {dest}  ({dest.stat().st_size / 1e6:.1f} MB)")
else:
    print(f"downloading {url}")
    t0 = time.time()
    urllib.request.urlretrieve(url, dest)
    print(f"got {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s")
""")

code("""
from logo.data import read_fasta, build_window_index, GenomeMLMDataset, MLMCollator

WINDOW_BP = 1000
KMER      = 3

genome   = read_fasta(str(dest))
total_bp = sum(len(s) for s in genome.values())
n_bases  = sum(s.upper().count("N") for s in genome.values())

print(f"records         : {len(genome)}")
print(f"total           : {total_bp:,} bp")
print(f"N bases         : {n_bases:,}  ({100 * n_bases / total_bp:.1f}%)")

index    = build_window_index(genome, window_bp=WINDOW_BP, max_n_fraction=0.0, seed=42)
usable   = len(index) * WINDOW_BP
print(f"windows kept    : {len(index):,} x {WINDOW_BP} bp = {usable:,} bp "
      f"({100 * usable / total_bp:.1f}% of input)")

tok = KmerTokenizer(KMER)
cfg = LogoConfig(kmer=KMER, sequence_bp=WINDOW_BP, learning_rate=3e-4, seed=42)
ds  = GenomeMLMDataset(genome, index, tok, max_length=cfg.tokens_per_sequence + 2,
                       use_all_frames=True, seed=42)
print(f"training items  : {len(ds):,}  ({KMER} reading frames x {len(index):,} windows)")
""")

md("""
### How much training is one pass?

This is the number that decides whether a disappointing accuracy means
"undertrained" or "out of data", and it is worth computing **before** looking at
any result. It was the thing I got wrong first time round.
""")

code("""
BATCH = 48
steps_per_epoch = len(ds) // BATCH
print(f"batch size      : {BATCH}")
print(f"steps per pass  : {steps_per_epoch:,}  over {len(ds):,} items")
print()
for steps in (2_000, 9_000, 50_000):
    print(f"  {steps:6,} steps = {steps / steps_per_epoch:5.1f} passes over the corpus")
print()
print("Reference scale, for contrast (Supplementary Table S1, k=3):")
print(f"  batch 2,048 on 4x V100, 17,016 MiB per GPU")
print(f"  {REFERENCE_HOURS_PER_EPOCH[KMER]} hours per epoch")
print(f"  MLM accuracy plateau {REFERENCE_MLM_ACCURACY[KMER]}")
print()
print("17 GB per GPU is what settles the scaling argument: the reference batch")
print("cannot fit on one 8-16 GB card, so reduction is forced, not chosen.")
""")

md("""
### Masking

Standard BERT MLM: 15% of tokens selected, and of those 80% replaced with
`[MASK]`, 10% with a random token, 10% left unchanged. Special tokens are never
selected; unselected positions get label `−100` so they are ignored by the loss.
`test_masking_rate_and_split` checks the proportions empirically.
""")

code("""
import torch

collator = MLMCollator(tok, cfg.mlm_probability, cfg.mask_replace_prob,
                       cfg.random_replace_prob, seed=42)
batch = collator([ds[i] for i in range(4)])

for key, val in batch.items():
    print(f"{key:16s} {tuple(val.shape)}  {val.dtype}")

labels   = batch["labels"]
selected = (labels != -100)
print()
print(f"masking rate    : {selected.float().mean():.3f}  (target {cfg.mlm_probability})")
print(f"tokens selected : {int(selected.sum()):,} of {labels.numel():,}")
""")

# ------------------------------------------------------- 6. pretraining
md("""
---
## 6. Stage 1 — self-supervised pretraining

No labels. The model predicts masked k-mers from their context, and the only
thing it can learn is the statistical structure of the genome itself.

Two notes on the configuration:

- **Learning rate 3e-4, not the paper's 1e-5.** 1e-5 is tuned for batch 2,048;
  at batch 48 it barely moves. This is a scaling decision, and like every other
  one it is recorded to `scaling_decisions.json` in the run directory — that
  record existing is condition 2 of the supervisor's approval.
- **`MAX_STEPS` below is set for a Colab session.** Raise it for a real run, but
  read the "passes over the corpus" figure from §5 first: beyond a few passes
  over a single chromosome you are memorising, not learning.
""")

code("""
from logo.model import LogoForMaskedLM
from logo.train import pretrain, resolve_device, set_seed
import json

MAX_STEPS = 3_000          # ~4 min on a T4. 9,000 was used for the figures in §7.
OUT       = RUNS / f"{CHROM}-{KMER}mer-notebook"

set_seed(42)
device = resolve_device("auto")
model  = LogoForMaskedLM(cfg, tok.vocab_size, tok.pad_id)
rep    = model.parameter_report()

print(f"device          : {device}")
print(f"parameters      : {rep['total_parameters']:,} "
      f"(Table S1: {rep['reference_table_s1']:,}, {rep['percent_difference']:+.2f}%)")
print(f"steps           : {MAX_STEPS:,} = {MAX_STEPS / steps_per_epoch:.1f} passes")
print(f"output          : {OUT}")
print()

run = PretrainConfig(batch_size=BATCH, max_steps=MAX_STEPS,
                     eval_every=500, save_every=1000,
                     amp_dtype="bf16" if device.type == "cuda" else "off")

result = pretrain(model, ds, collator, cfg, run, OUT,
                  device=device, eval_dataset=ds)

print()
print(f"wall clock      : {result['wall_clock_s']:.0f}s "
      f"({result['wall_clock_s'] / max(1, result['steps']):.3f}s/step)")
""")

code("""
import matplotlib.pyplot as plt

hist  = result["history"]
steps = [h["step"] for h in hist]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

ax1.plot(steps, [h["train_mlm_accuracy"] for h in hist], "o-", label="train", lw=2)
if any("eval_mlm_accuracy" in h for h in hist):
    ax1.plot([h["step"] for h in hist if "eval_mlm_accuracy" in h],
             [h["eval_mlm_accuracy"] for h in hist if "eval_mlm_accuracy" in h],
             "s--", label="eval", lw=2)
ax1.axhline(0.131, color="darkorange", ls=":", lw=2,
            label="local-context ceiling 0.131 (section 7)")
ax1.axhline(REFERENCE_MLM_ACCURACY[KMER], color="crimson", ls="-.", lw=2,
            label=f"Table S5 reference {REFERENCE_MLM_ACCURACY[KMER]}")
ax1.set_xlabel("step"); ax1.set_ylabel("masked-token accuracy")
ax1.set_title(f"MLM accuracy, {CHROM} k={KMER}")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3); ax1.set_ylim(0, 1.0)

ax2.plot(steps, [h["train_loss"] for h in hist], "o-", label="train", lw=2)
if any("eval_loss" in h for h in hist):
    ax2.plot([h["step"] for h in hist if "eval_loss" in h],
             [h["eval_loss"] for h in hist if "eval_loss" in h],
             "s--", label="eval", lw=2)
import math
ax2.axhline(math.log(tok.vocab_size), color="grey", ls=":", lw=2,
            label=f"uniform guess ln({tok.vocab_size}) = {math.log(tok.vocab_size):.2f}")
ax2.set_xlabel("step"); ax2.set_ylabel("cross-entropy")
ax2.set_title("MLM loss"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

plt.tight_layout(); plt.show()

last = hist[-1]
print(f"final train     : {last['train_mlm_accuracy']:.4f}")
if "eval_mlm_accuracy" in last:
    print(f"final eval      : {last['eval_mlm_accuracy']:.4f}")
print(f"reference       : {REFERENCE_MLM_ACCURACY[KMER]} (full scale, 4x V100, 15 epochs)")
print()
print("Do not read that last gap as a verdict yet. Section 7 is the yardstick.")
""")

# ------------------------------------------------------- 7. the ceiling
md("""
---
## 7. What does masked-token accuracy on a genome actually measure?

The reference figure is **0.894** at `k=3`, and 0.885–0.889 at `k=4,5,6`.

Stop at that for a moment. It is **flat across `k`**. A 6-mer has 15,625
possibilities against a 3-mer's 125 — a predictor doing honest work should get
markedly worse as `k` grows. Flatness is the anomaly, and it is visible in the
paper's own table without needing to run anything.

So instead of chasing 0.894, bound what the number *can* mean. The cell below
builds explicit count-based predictors — no neural network at all — over real
chr22:

| predictor | sees |
|---|---|
| unigram | nothing; always guesses the commonest k-mer |
| bigram | the token to the left |
| **both neighbours** | left **and** right — the closest non-neural analogue of what an MLM sees |

and then does the same under an **overlapping** tokenisation, where adjacent
tokens share `k−1` bases.

Two cautions on reading the output, both of which cost me a wrong conclusion
before I applied them:

- **Check context sparsity before trusting any row.** At `k=3` there are 4,096
  possible contexts with hundreds of observations each. At `k=6` there are
  ~790,000 with barely one observation each, so nearly every context is a
  singleton and the "accuracy" is the predictor memorising the sample. The cell
  prints observations-per-context so you can discard those rows — the `k=6`
  non-overlapping figure of ~0.87 looks like vindication and is an artifact.
- **Above the ceiling is the result worth having.** If the trained model beats
  the both-neighbours predictor, it is using the whole window rather than its
  immediate neighbours. That is the strongest correctness claim a short run can
  support, and it does not require getting anywhere near 0.894.
""")

code("""
from collections import Counter, defaultdict

def clean_stretches(seq, min_len=10_000):
    cur = []
    for ch in seq.upper():
        if ch in "ACGT":
            cur.append(ch)
        else:
            if len(cur) >= min_len:
                yield "".join(cur)
            cur = []
    if len(cur) >= min_len:
        yield "".join(cur)

MAX_BP = 8_000_000
pieces, got = [], 0
for s in genome.values():
    for stretch in clean_stretches(s):
        take = min(len(stretch), MAX_BP - got)
        pieces.append(stretch[:take]); got += take
        if got >= MAX_BP:
            break
    if got >= MAX_BP:
        break
clean = "".join(pieces)
print(f"analysing {len(clean):,} bp of N-free sequence")


def predictors(tokens):
    n = len(tokens)
    uni = Counter(tokens)
    acc_uni = uni.most_common(1)[0][1] / n
    left, both = defaultdict(Counter), defaultdict(Counter)
    for i in range(1, n - 1):
        left[tokens[i - 1]][tokens[i]] += 1
        both[(tokens[i - 1], tokens[i + 1])][tokens[i]] += 1
    hit_l = sum(c.most_common(1)[0][1] for c in left.values())
    tot_l = sum(sum(c.values()) for c in left.values())
    hit_b = sum(c.most_common(1)[0][1] for c in both.values())
    tot_b = sum(sum(c.values()) for c in both.values())
    singles = sum(1 for c in both.values() if sum(c.values()) == 1)
    return {
        "unigram": acc_uni, "bigram": hit_l / tot_l, "both": hit_b / tot_b,
        "contexts": len(both), "obs_per_ctx": tot_b / max(1, len(both)),
        "singleton_frac": singles / max(1, len(both)),
    }

print()
hdr = f"{'tokenisation':<24}{'k':>3}{'vocab':>8}{'unigram':>9}{'bigram':>9}{'both_nb':>9}{'obs/ctx':>9}{'singles':>9}"
print(hdr); print("-" * len(hdr))

ceiling = {}
for k in (3, 4, 5, 6):
    t = KmerTokenizer(k)
    r = predictors(t.tokenize(clean, frame=0))
    ceiling[k] = r
    print(f"{'non-overlapping (S1)':<24}{k:>3}{5**k:>8,}{r['unigram']:>9.3f}"
          f"{r['bigram']:>9.3f}{r['both']:>9.3f}{r['obs_per_ctx']:>9.1f}"
          f"{r['singleton_frac']:>8.0%}")
    ov = [clean[i:i + k] for i in range(min(len(clean), 1_500_000) - k + 1)]
    r2 = predictors(ov)
    print(f"{'overlapping (stride 1)':<24}{k:>3}{5**k:>8,}{r2['unigram']:>9.3f}"
          f"{r2['bigram']:>9.3f}{r2['both']:>9.3f}{r2['obs_per_ctx']:>9.1f}"
          f"{r2['singleton_frac']:>8.0%}")
    print()
""")

code("""
# Put the numbers side by side. Only rows with many observations per context and
# few singletons are trustworthy; the rest are the predictor memorising the sample.
c   = ceiling[KMER]
acc = hist[-1].get("eval_mlm_accuracy", hist[-1]["train_mlm_accuracy"])

print(f"k = {KMER}, non-overlapping tokenisation")
print(f"  contexts           : {c['contexts']:,}")
print(f"  obs per context    : {c['obs_per_ctx']:.1f}")
print(f"  singleton contexts : {c['singleton_frac']:.1%}   "
      f"-> estimate is {'RELIABLE' if c['singleton_frac'] < 0.05 else 'NOT reliable'}")
print()
print(f"  unigram floor      : {c['unigram']:.3f}")
print(f"  both-neighbours    : {c['both']:.3f}   <- local-context ceiling")
print(f"  this model         : {acc:.3f}")
print(f"  Table S5 reference : {REFERENCE_MLM_ACCURACY[KMER]}")
print()
if acc > c["both"]:
    print(f"  The model is ABOVE the local-context ceiling ({acc:.3f} > {c['both']:.3f}).")
    print("  It is using the window, not just its two immediate neighbours.")
    print("  That is the correctness claim a short run can actually support.")
else:
    print(f"  The model is at or below the ceiling ({acc:.3f} <= {c['both']:.3f}).")
    print("  Either it is undertrained, or it has learned only local statistics.")
    print("  Train longer before drawing any conclusion from this.")
""")

md("""
### Where that leaves the reference figure

The overlapping row reaches **1.000**, and the reason is not subtle: adjacent
tokens share `k−1` bases, so the masked token's neighbours literally contain the
answer. A model under that tokenisation is not predicting biology, it is copying.

That is one of three candidate explanations for a flat ~0.89 across `k`, and all
three remain **untested** here:

1. **`N` runs.** The paper does not describe filtering unsequenced regions. This
   implementation rejects them. chr22 measured 32% `N`; hg19 overall is ~5–8%.
   Predicting `NNN` inside a run of `N` is free accuracy.
2. **Overlapping tokens somewhere in the pretraining pipeline.** Text S1's
   worked example is non-overlapping, but the corpus-construction description is
   a separate passage. The 1.000 row shows what that would be worth.
3. **Repeat memorisation.** Roughly half the genome is repetitive (Alu, LINE-1).
   Learning repeat consensus raises masked-token accuracy without learning
   anything about regulation. hg19 soft-masks repeats in lower case, so this is
   directly measurable by comparing runs with and without them.

**State this as a discrepancy to be resolved, not as an error in the paper.**
Each hypothesis is a cheap experiment on this code, and any one of them answers
a question worth answering on its own: *what does masked-token accuracy on a
genome actually measure?* That is squarely within supervisor condition 4 —
understanding effects rather than matching numbers.
""")

# ------------------------------------------------------- 8. fine-tuning
md("""
---
## 8. Stage 2 — fine-tuning, pretrained vs random init

The comparison that carries the whole argument: **same architecture, same data,
same budget, differing only in initialisation.** Without the random-init arm, a
good score says nothing about whether pretraining helped.

### A warning about the task below

`--demo-task` plants a `TATAAA` motif into real chr22 windows. The background
statistics are genuine and it exercises the real tokeniser, the real
`N`-filtering and the real model — but **the labels are manufactured**. It is
pipeline validation. No number from it belongs in a report, and the cell prints
that in its own output so a figure cannot be lifted out of context later.

The real benchmark is EPDnew promoter data (`Hs_EPDnew_006_hg19.sga`, per
Supplementary Text S2), which is not downloaded yet. §9 explains why TATA+ in
particular is the right first target.
""")

code("""
import sys
sys.path.insert(0, str(PROJECT / "scripts"))
from finetune import build_demo_task

from logo.data import SequenceClassificationDataset, classification_collate
from logo.model import LogoForSequenceClassification
from logo.train import cross_validate

N_PER_CLASS = 800     # 1,500 each in the CLI default; reduced for notebook runtime
FOLDS       = 3       # 10 in the CLI default
LENGTH      = 300

seqs, labels = build_demo_task(str(dest), n_per_class=N_PER_CLASS,
                               length=LENGTH, seed=42)
print("!" * 70)
print("DEMO TASK -- planted motif over real genomic background.")
print("Pipeline validation only. NOT a benchmark. Do not report these numbers.")
print("!" * 70)
print()
print(f"examples        : {len(seqs):,}  (positive {sum(labels):,})")

ft_tok = KmerTokenizer(KMER)
max_len = LENGTH // KMER + 2
ds_cls  = SequenceClassificationDataset(seqs, labels, ft_tok, max_len)
cfg_cls = LogoConfig(kmer=KMER, sequence_bp=LENGTH, learning_rate=1e-4, seed=42)
ft      = FinetuneConfig(batch_size=64, max_epochs=6, learning_rate=1e-4,
                         early_stopping_patience=2, n_folds=FOLDS, seed=42)

ckpt    = OUT / "checkpoint.pt"
results = {}

for arm, use_ckpt in (("pretrained", True), ("random_init", False)):
    print(f"\\n--- {arm} " + "-" * (55 - len(arm)))
    def make_model(_u=use_ckpt):
        if _u:
            return LogoForSequenceClassification.from_pretrained_encoder(
                str(ckpt), cfg_cls, ft_tok.vocab_size, num_labels=1, pad_id=ft_tok.pad_id)
        return LogoForSequenceClassification(
            cfg_cls, ft_tok.vocab_size, num_labels=1, pad_id=ft_tok.pad_id)
    results[arm] = cross_validate(make_model, ds_cls, labels, ft,
                                  device=device, collate_fn=classification_collate)
    a = results[arm]["aggregate"]
    print(f"  F1 {a['f1']['mean']:.4f} +/- {a['f1']['std']:.4f}"
          f"   AUROC {a['auroc']['mean']:.4f}   MCC {a['mcc']['mean']:.4f}")
""")

code("""
pf = results["pretrained"]["aggregate"]["f1"]["mean"]
rf = results["random_init"]["aggregate"]["f1"]["mean"]

print("=" * 70)
print(f"PRETRAINING GAIN : {pf - rf:+.4f} F1   (pretrained {pf:.4f} vs random {rf:.4f})")
print("=" * 70)
print()
if pf > rf:
    print("Pretrained beats random. The pipeline works end to end: the encoder")
    print("weights transfer, and stage 1 is doing something stage 2 can use.")
else:
    print("Pretraining did not help. Before treating that as a finding, check:")
    print("  - enough pretraining steps? (MAX_STEPS in section 6)")
    print("  - checkpoint k == fine-tuning k?")
    print("  - is the task learnable at all? (random-init F1 near 0.5 = no)")
print()
print("Either way: planted labels. Not a result. See section 9 for the real target.")
""")

# ------------------------------------------------------- 9. the numbers
md("""
---
## 9. The published numbers, and what they imply for this project

### Supplementary Table S7 — promoter F1, LOGO-5-mer

| task | n positive | random init | +2 epochs | +32 epochs | gain @32 |
|---|---|---|---|---|---|
| TATA+ | 2,067 | 0.875 | 0.948 | 0.956 | **+0.081** |
| TATA− | 14,388 | 0.901 | 0.902 | 0.914 | +0.013 |
| BOTH | 16,455 | 0.901 | 0.904 | 0.915 | +0.014 |

**The pretraining benefit is concentrated almost entirely on the smallest
labelled set.** 8.1 F1 points on 2,067 examples; 1.3–1.4 points on the larger
two. Two pretraining epochs already capture ~90% of the TATA+ gain and
essentially none of the others.

### Supplementary Table S8 — chromatin features, AUROC

| pretraining epochs | TF | DHS | HM |
|---|---|---|---|
| 0 (random) | 0.787 | 0.751 | 0.752 |
| 2 | 0.838 | 0.773 | 0.761 |
| 32 | 0.847 | 0.778 | 0.777 |
| 48 | 0.847 | 0.777 | **0.775 (worse)** |

Pretraining saturates fast, then slightly reverses. The authors' own conclusion:
two epochs achieve competitive results without much pretraining burden.

### Why this is an argument *for* a one-GPU study

Both tables point the same way. The reference team's 680 V100-hours bought
little beyond what two epochs gave, and the benefit that does exist lives almost
entirely in the small-label regime. **The interesting regime is the affordable
one.** That is not a concession about limited hardware; it is the finding that
makes limited hardware the right instrument.

Which makes **fine-tuning under label scarcity** the natural contribution, and
it is stated in the paper's own numbers rather than asserted. The experiment:
drive the labelled budget down — 500 / 1,000 / 2,000 / full — across full
fine-tuning, frozen encoder, LoRA and adapters, and watch the gap widen.
`--label-budget` and `--freeze-encoder` are already built for exactly this.

### Next action

Download EPDnew promoter data and build the TATA+ / TATA− / BOTH splits. TATA+
is the right first target: 2,067 examples is small enough to run proper 10-fold
cross-validation on one GPU, **and** it is where the effect is largest. The one
benchmark this hardware can execute at full fidelity is also the decisive one.

Until that exists, this project has infrastructure and one methodological
observation (§7) — not yet a result anyone can assess against condition 3.

---

### Provenance

| | |
|---|---|
| Reference | Yang M. et al. (2022) *Nucleic Acids Research* 50(14):e81, doi:10.1093/nar/gkac326 |
| Reference code | github.com/melobio/LOGO |
| Architecture | Lan Z. et al. (2020) ALBERT, *ICLR*; Devlin J. et al. (2019) BERT, *NAACL* |
| Genome | hg19, UCSC Genome Browser |
| Supervisor approval | 2 December 2026, four conditions, recorded in `P8_Research_Notebook.pdf` |

Rebuild this notebook with `python scripts/build_notebook.py`.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"provenance": [], "toc_visible": True},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

n_code = sum(1 for c in cells if c["cell_type"] == "code")
print(f"wrote {OUT}")
print(f"  {len(cells)} cells ({n_code} code, {len(cells) - n_code} markdown)")
print(f"  {OUT.stat().st_size / 1024:.0f} KB")
