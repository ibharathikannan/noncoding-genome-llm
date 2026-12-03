#!/usr/bin/env python
"""Package a training checkpoint as a Hugging Face model repository.

A training checkpoint carries the Adam optimiser state, which is roughly twice
the size of the weights and useless for inference. This writes a clean,
inference-only folder instead:

    config.json          the LogoConfig this model was built with
    model.safetensors    weights only
    tokenizer.json       the k-mer tokeniser's settings
    training.json        step, history and the run's scaling decisions
    README.md            the model card

Nothing here is uploaded. Upload is yours to run, with your own token, because
it publishes to a public hub:

    python scripts/export_for_hf.py --run runs/chr22-3mer-long --out build/hf
    huggingface-cli login
    huggingface-cli upload <your-username>/logo-p8-chr22-3mer build/hf . --repo-type model

Usage
-----
    python scripts/export_for_hf.py --run runs/chr22-3mer-long
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from safetensors.torch import save_file

from logo.config import LogoConfig
from logo.model import LogoForMaskedLM, count_parameters
from logo.tokenizer import KmerTokenizer

CARD = """---
license: mit
tags:
  - biology
  - genomics
  - dna
  - masked-lm
  - pytorch
library_name: pytorch
pipeline_tag: fill-mask
---

# LOGO-P8 — a small DNA language model ({kmer}-mer, chromosome 22)

A PyTorch re-implementation of **LOGO** (Yang et al. 2022, *Nucleic Acids
Research* 50(14):e81), trained at reduced scale on a single 8 GB RTX 5060.

**This is a teaching and research artefact, not a production model.** It was
trained on human chromosome 22 alone, and its held-out masked-language-model
accuracy is **{eval_acc:.4f}** against the **{ref_acc}** the paper reports at
the same k on the full hg19 genome across 4xV100. Those two numbers are not
comparable, and this one should not be used as if it were the paper's model.

## What it is

| | |
|---|---|
| Architecture | ALBERT-style encoder, cross-layer weight sharing |
| Parameters | {params:,} |
| k-mer size | {kmer} |
| Layers / hidden / heads | {layers} / {hidden} / {heads} |
| Input window | {seq_bp} bp |
| Vocabulary | {vocab} tokens |
| Training corpus | human hg19, chromosome 22 only |
| Training | {steps:,} steps at effective batch {batch} ({passes}) |
| Objective | masked language modelling, 15% masking |

## What it is honestly good for

Showing that the pipeline works end to end, and serving as the pretrained arm
of a pretrained-vs-random-init comparison. The project's question is whether
pretraining helps when labelled data is scarce — this checkpoint is the thing
being tested, not a model anyone should deploy for genomics.

## Known limitations

- One chromosome. It has seen about 1.6% of the human genome.
- Non-overlapping k-mer tokenisation, which caps how much of a masked token is
  recoverable from its neighbours. A count-based predictor using both
  neighbours tops out at 0.131 at k=3 on this data; this model reaches
  {eval_acc:.3f}, above that floor but far below the paper's figure.
- No evaluation on any standard genomics benchmark.

## Usage

The architecture is custom, so this is not a `transformers` model. Load it with
the project's own code:

```python
import json, torch
from safetensors.torch import load_file
from logo.config import LogoConfig
from logo.model import LogoForMaskedLM

config = LogoConfig(**json.load(open("config.json")))
model = LogoForMaskedLM(config)
model.load_state_dict(load_file("model.safetensors"))
model.eval()
```

Source, training scripts and the dashboard that serves it:
<https://github.com/> (see the project's own README).

## Citation

The architecture and the reference numbers are from:

> Yang, M. et al. (2022). Integrating convolution and self-attention improves
> language model of human genome for interpreting non-coding regions at
> base-resolution. *Nucleic Acids Research* 50(14):e81.
"""

# The paper's MLM accuracy plateau by k (Supplementary Table S5).
REFERENCE_PLATEAU = {3: 0.894, 4: 0.889, 5: 0.885, 6: 0.888}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/chr22-3mer-long", help="run directory holding checkpoint.pt")
    p.add_argument("--out", default=None, help="output folder (default: build/hf/<run name>)")
    args = p.parse_args(argv)

    run = Path(args.run)
    ckpt_path = run / "checkpoint.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"no checkpoint at {ckpt_path}")

    out = Path(args.out) if args.out else Path("build/hf") / run.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config_dict = dict(ckpt["config"])
    config = LogoConfig(**config_dict)

    # Weights only: contiguous CPU tensors, no optimiser state.
    state = {k: v.contiguous().cpu() for k, v in ckpt["model_state_dict"].items()}
    save_file(state, str(out / "model.safetensors"))

    (out / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")

    (out / "tokenizer.json").write_text(json.dumps({
        "type": "kmer",
        "kmer": config.kmer,
        "stride": config.stride,
        "alphabet": "ACGTN",
        "note": "Non-overlapping k-mers when stride == kmer. Reconstruct with logo.tokenizer.KmerTokenizer.",
    }, indent=2), encoding="utf-8")

    history = ckpt.get("history") or []
    last = history[-1] if history else {}
    scaling_path = run / "scaling_decisions.json"
    scaling = json.loads(scaling_path.read_text(encoding="utf-8")) if scaling_path.exists() else {}
    (out / "training.json").write_text(json.dumps({
        "step": ckpt.get("step"),
        "run_config": ckpt.get("run_config"),
        "scaling_decisions": scaling,
        "history": history,
    }, indent=2), encoding="utf-8")

    this_run = scaling.get("this_run", {}) if isinstance(scaling, dict) else {}
    items = this_run.get("training_items")
    batch = this_run.get("effective_batch_size")
    step = ckpt.get("step") or last.get("step") or 0
    passes = (f"{step * batch / items:.1f} passes over the corpus"
              if items and batch else "corpus passes unknown")

    # Vocabulary size comes from the tokeniser, not the config: it is a
    # function of k plus the special tokens.
    tokenizer = KmerTokenizer(config.kmer)
    model = LogoForMaskedLM(config, tokenizer.vocab_size)
    card = CARD.format(
        kmer=config.kmer,
        eval_acc=last.get("eval_mlm_accuracy") or 0.0,
        ref_acc=REFERENCE_PLATEAU.get(config.kmer, "the published figure"),
        params=count_parameters(model),
        layers=config.num_hidden_layers,
        hidden=config.hidden_size,
        heads=config.num_attention_heads,
        seq_bp=config.sequence_bp,
        vocab=tokenizer.vocab_size,
        steps=step,
        batch=batch or "?",
        passes=passes,
    )
    (out / "README.md").write_text(card, encoding="utf-8")

    # The fine-tuned classifier, if one has been trained. This is what the
    # dashboard actually serves; the MLM weights above are the pretrained
    # encoder the classifier was built from.
    clf_path = run / "classifier.pt"
    if clf_path.exists():
        clf = torch.load(clf_path, map_location="cpu", weights_only=False)
        clf_state = {k: v.contiguous().cpu() for k, v in clf["model_state_dict"].items()}
        save_file(clf_state, str(out / "classifier.safetensors"))
        (out / "classifier_config.json").write_text(json.dumps(
            {k: v for k, v in clf.items() if k != "model_state_dict"}, indent=2,
        ), encoding="utf-8")
        print(f"included the fine-tuned classifier ({clf['task']}, "
              f"held-out F1 {clf['validation']['f1']:.4f})")
    else:
        print(f"no classifier at {clf_path} — run scripts/train_classifier.py to include one")

    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"wrote {out}  ({total / 1e6:.1f} MB, checkpoint was {ckpt_path.stat().st_size / 1e6:.1f} MB)")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:20s} {f.stat().st_size / 1e6:7.2f} MB")
    print("\nUpload it yourself (it publishes publicly, so it needs your own token):")
    print("  huggingface-cli login")
    print(f"  huggingface-cli upload <your-username>/logo-p8-{run.name} {out} . --repo-type model")
    return 0


if __name__ == "__main__":
    sys.exit(main())
