#!/usr/bin/env python
"""Priority 1: External validation & low-label sample-efficiency benchmark.

Evaluates five controlled arms on independent downstream DNA benchmarks:
  - enhancer_layer1          (iEnhancer-2L benchmark — Liu et al. 2016/2018; 200 bp, dedup train)
  - methyl_5hmC_Hsapiens     (Zheng et al., 2023 — MaskDNA-PGD / iDNA-MS, 41 nt)
  - methyl_6mA_Hsapiens      (Zheng et al., 2023 — MaskDNA-PGD / iDNA-MS, 41 nt, dedup train)
  - methyl_4mC_Scerevisiae   (Zheng et al., 2023 — MaskDNA-PGD / iDNA-MS, 41 nt)

Arms (shared LR grid across LOGO arms; exact same stratified subsamples per seed):
  1. comp67                        -- 67-param GC + CpG O/E + AT-skew + 3-mer logistic regression
  2. logo_pretrained_cls           -- Rung A: Pretrained LOGO + [CLS] linear (905,729 params)
  3. logo_pretrained_pooled_linear -- Rung C winner: Pretrained LOGO + Pooled linear (906,241 params)
  4. logo_scratch_pooled_linear    -- Scratch LOGO + Pooled linear (906,241 params, pretraining control)
  5. cnn_1d_baseline               -- Multi-scale 1D CNN (263,937 params, motif-scanner ceiling)

Budgets: 100, 250, 500, full (class-balanced stratified subsamples of train, evaluated on the
exact published independent test set).

Saves incremental JSON after every completed (task, budget, arm, seed) so runs are fully resumable.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from logo.baselines import CNN1DConfig, CNN1DForSequenceClassification
from logo.config import FinetuneConfig, LogoConfig
from logo.data import SequenceClassificationDataset, classification_collate
from logo.model import LogoForSequenceClassification, count_parameters
from logo.tokenizer import KmerTokenizer
from logo.train import finetune_once, predict_and_score, resolve_device, set_seed

KMERS_3 = ["".join(p) for p in itertools.product("ACGT", repeat=3)]
KMER_IDX = {k: i for i, k in enumerate(KMERS_3)}

DEFAULT_TASKS = [
    "enhancer_layer1",
    "methyl_5hmC_Hsapiens",
    "methyl_6mA_Hsapiens",
    "methyl_4mC_Scerevisiae",
]

ARMS = [
    "comp67",
    "logo_pretrained_cls",
    "logo_pretrained_pooled_linear",
    "logo_scratch_pooled_linear",
    "cnn_1d_baseline",
]

ARM_LABELS = {
    "comp67": "67-param Composition LR",
    "logo_pretrained_cls": "LOGO Pretrained [CLS] Linear (Rung A)",
    "logo_pretrained_pooled_linear": "LOGO Pretrained Pooled Linear (Rung C)",
    "logo_scratch_pooled_linear": "LOGO Scratch Pooled Linear (Control)",
    "cnn_1d_baseline": "1D CNN Baseline (Scratch)",
}

PUBLISHED_BASELINES = {
    # Liu et al. (2016) report NO independent test set: iEnhancer-2L is evaluated
    # by jackknife on the 2,968-sequence benchmark (Table 1), so its figures are
    # not comparable to the independent-set numbers below. The 400-sequence
    # independent set comes from iEnhancer-EL (Liu et al. 2018).
    "enhancer_layer1": "iEnhancer-2L (Liu et al. 2016, jackknife on benchmark, not this test set): Acc 76.89%, MCC 0.54, AUC 0.85 | iEnhancer-EL (2018): AUC 0.8173 | Tan et al. (2019): Acc 75.50%, MCC 0.510, AUC 0.7704",
    "methyl_5hmC_Hsapiens": "MaskDNA-PGD (2023): Acc 94.97%, MCC 0.8993, AUC 0.9772",
    "methyl_6mA_Hsapiens": "MaskDNA-PGD (2023): Acc 89.99%, MCC 0.7992, AUC 0.9633",
    "methyl_4mC_Scerevisiae": "MaskDNA-PGD (2023): Acc 71.13%, MCC 0.4230, AUC 0.7763",
}


def extract_67_features(seqs: List[str]) -> np.ndarray:
    X = np.zeros((len(seqs), 67), dtype=np.float64)
    for row_i, s in enumerate(seqs):
        n = len(s)
        counts = np.zeros(64, dtype=np.float64)
        for j in range(n - 2):
            idx = KMER_IDX.get(s[j : j + 3])
            if idx is not None:
                counts[idx] += 1.0
        total = counts.sum()
        if total > 0:
            counts /= total
        X[row_i, :64] = counts
        a, c, g, t = s.count("A"), s.count("C"), s.count("G"), s.count("T")
        X[row_i, 64] = (g + c) / max(n, 1)
        X[row_i, 65] = (s.count("CG") * n) / max(c * g, 1)
        X[row_i, 66] = (a - t) / max(a + t, 1)
    return X


def load_task_splits(
    ext_dir: Path, task: str, dedup_train: bool = True
) -> Tuple[List[str], np.ndarray, List[str], np.ndarray, int]:
    def _read(p: Path) -> Tuple[List[str], np.ndarray]:
        seqs, labels = [], []
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seqs.append(r["sequence"].strip().upper())
                labels.append(int(r["label"]))
        return seqs, np.array(labels, dtype=np.int64)

    tr_seqs, y_tr = _read(ext_dir / task / "train.csv")
    te_seqs, y_te = _read(ext_dir / task / "test.csv")
    removed = 0
    if dedup_train:
        te_set = set(te_seqs)
        keep = [i for i, s in enumerate(tr_seqs) if s not in te_set]
        removed = len(tr_seqs) - len(keep)
        tr_seqs = [tr_seqs[i] for i in keep]
        y_tr = y_tr[keep]
    return tr_seqs, y_tr, te_seqs, y_te, removed


def stratified_subsample_and_split(
    y: np.ndarray, budget: int | str, val_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Class-balanced subsample of size `budget` (or all if 'full'), then 80/20 stratified train/val."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0].copy()
    neg_idx = np.where(y == 0)[0].copy()
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    if budget != "full":
        b = int(budget)
        half = b // 2
        pos_sel = pos_idx[: min(half, len(pos_idx))]
        neg_sel = neg_idx[: min(b - len(pos_sel), len(neg_idx))]
    else:
        pos_sel = pos_idx
        neg_sel = neg_idx

    n_val_pos = max(2, int(round(len(pos_sel) * val_fraction)))
    n_val_neg = max(2, int(round(len(neg_sel) * val_fraction)))
    val_idx = np.concatenate([pos_sel[:n_val_pos], neg_sel[:n_val_neg]]).tolist()
    tr_idx = np.concatenate([pos_sel[n_val_pos:], neg_sel[n_val_neg:]]).tolist()
    rng.shuffle(tr_idx)
    rng.shuffle(val_idx)
    return tr_idx, val_idx


def run_comp67(
    tr_seqs: List[str], y_tr: np.ndarray, te_seqs: List[str], y_te: np.ndarray, seed: int
) -> dict:
    t0 = time.time()
    X_tr = extract_67_features(tr_seqs)
    X_te = extract_67_features(te_seqs)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    probs = clf.predict_proba(X_te_s)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "total_params": 68,
        "best_lr": None,
        "auroc": float(roc_auc_score(y_te, probs)),
        "auprc": float(average_precision_score(y_te, probs)),
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_te, preds)),
        "collapsed": bool(len(np.unique(preds)) < 2),
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def make_model_factory(arm: str, checkpoint: str, cfg: LogoConfig, tok: KmerTokenizer):
    pooled_linear_cfg = replace(cfg, pooling="cls_mean_max", head_type="linear")
    cls_linear_cfg = replace(cfg, pooling="cls", head_type="linear")
    cnn_cfg = CNN1DConfig()

    if arm == "logo_pretrained_cls":
        return lambda: LogoForSequenceClassification.from_pretrained_encoder(
            checkpoint, cls_linear_cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id, freeze_encoder=False
        )
    if arm == "logo_pretrained_pooled_linear":
        return lambda: LogoForSequenceClassification.from_pretrained_encoder(
            checkpoint, pooled_linear_cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id, freeze_encoder=False
        )
    if arm == "logo_scratch_pooled_linear":
        return lambda: LogoForSequenceClassification(
            pooled_linear_cfg, tok.vocab_size, num_labels=1, pad_id=tok.pad_id, freeze_encoder=False
        )
    if arm == "cnn_1d_baseline":
        return lambda: CNN1DForSequenceClassification(
            tok.vocab_size, num_labels=1, pad_id=tok.pad_id, config=cnn_cfg
        )
    raise ValueError(f"Unknown arm: {arm}")


def run_neural_arm(
    arm: str,
    tr_seqs: List[str],
    y_tr: np.ndarray,
    val_seqs: List[str],
    y_val: np.ndarray,
    te_ds: SequenceClassificationDataset,
    tok: KmerTokenizer,
    cfg: LogoConfig,
    task_max_len: int,
    checkpoint: str,
    lr_grid: List[float],
    batch_size: int,
    max_epochs: int,
    patience: int,
    device: torch.device,
    seed: int,
) -> dict:
    t0 = time.time()
    factory = make_model_factory(arm, checkpoint, cfg, tok)
    tr_ds = SequenceClassificationDataset(tr_seqs, y_tr.tolist(), tok, max_length=task_max_len)
    val_ds = SequenceClassificationDataset(val_seqs, y_val.tolist(), tok, max_length=task_max_len)
    collate = classification_collate

    best_val_key = (-1.0, -1.0)
    best_model = None
    best_lr = None
    total_params = None

    for lr in lr_grid:
        set_seed(seed)
        model = factory()
        if total_params is None:
            total_params = count_parameters(model)
        ft_cfg = FinetuneConfig(
            learning_rate=lr,
            batch_size=min(batch_size, max(8, len(tr_ds))),
            max_epochs=max_epochs,
            early_stopping_patience=patience,
        )
        val_m, _ = finetune_once(model, tr_ds, val_ds, ft_cfg, device=device, collate_fn=collate)
        key = (val_m.auroc, val_m.f1)
        if key > best_val_key:
            best_val_key = key
            best_model = model
            best_lr = lr
        else:
            del model

    test_m = predict_and_score(best_model, te_ds, device=device, batch_size=256, collate_fn=collate)
    del best_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    collapsed = bool(abs(test_m.mcc) < 1e-9 and (test_m.f1 < 1e-9 or abs(test_m.accuracy - 0.5) < 1e-6))
    return {
        "total_params": int(total_params),
        "best_lr": float(best_lr),
        "val_auroc": float(best_val_key[0]),
        "val_f1": float(best_val_key[1]),
        "auroc": float(test_m.auroc),
        "auprc": float(test_m.auprc),
        "accuracy": float(test_m.accuracy),
        "f1": float(test_m.f1),
        "mcc": float(test_m.mcc),
        "collapsed": collapsed,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _sign_test_p(wins: int, n: int) -> float:
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def render_markdown(payload: dict) -> str:
    seeds = [str(s) for s in payload["seeds"]]
    budgets = [str(b) for b in payload["budgets"]]
    L = [
        "# Priority 1: External Validation & Low-Label Sample-Efficiency Benchmark",
        "",
        f"- **Checkpoint:** `{payload['checkpoint']}`",
        f"- **Seeds:** {', '.join(seeds)} | **Budgets:** {', '.join(budgets)} | **Dedup train:** `{payload['dedup_train']}`",
        "",
    ]

    for task, tdata in payload["tasks"].items():
        L.append(f"## {task}")
        L.append("")
        L.append(
            f"- **Split:** train={tdata['train_n']} (removed {tdata['dedup_removed']} exact test duplicates), "
            f"test={tdata['test_n']}"
        )
        if task in PUBLISHED_BASELINES:
            L.append(f"- **Published baseline:** {PUBLISHED_BASELINES[task]}")
        L.append("")
        L.append("| Budget | Arm | Params | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---:|")

        for b in budgets:
            bdata = tdata["budgets"].get(b, {})
            for arm in ARMS:
                sdict = bdata.get(arm, {})
                present = [sdict[s] for s in seeds if s in sdict]
                if not present:
                    continue
                aucs = [r["auroc"] for r in present]
                auprcs = [r["auprc"] for r in present]
                accs = [r["accuracy"] for r in present]
                mccs = [r["mcc"] for r in present]
                col = sum(1 for r in present if r.get("collapsed"))
                auc_sd = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
                mcc_sd = statistics.stdev(mccs) if len(mccs) > 1 else 0.0
                L.append(
                    f"| {b} | {ARM_LABELS[arm]} | {present[0]['total_params']:,} | "
                    f"{statistics.mean(aucs):.4f} ({auc_sd:.4f}) | {statistics.mean(auprcs):.4f} | "
                    f"{statistics.mean(accs):.4f} | {statistics.mean(mccs):.4f} ({mcc_sd:.4f}) | "
                    f"{col}/{len(present)} |"
                )

        # Paired contrasts per budget
        L.append("")
        L.append("### Key Paired Contrasts (AUROC)")
        L.append("")
        L.append("| Budget | Pooled vs [CLS] (Δ, wins, p) | Pretrained vs Scratch Pooled (Δ, wins, p) | Pretrained Pooled vs 1D CNN (Δ, wins, p) |")
        L.append("|---:|---|---|---|")
        for b in budgets:
            bdata = tdata["budgets"].get(b, {})

            def _contrast(a_arm: str, b_arm: str) -> str:
                da = bdata.get(a_arm, {})
                db = bdata.get(b_arm, {})
                common = [s for s in seeds if s in da and s in db]
                if not common:
                    return "—"
                diffs = [db[s]["auroc"] - da[s]["auroc"] for s in common]
                wins = sum(1 for d in diffs if d > 0)
                p = _sign_test_p(wins, len(common))
                return f"{statistics.mean(diffs):+.4f} ({wins}/{len(common)}, p={p:.3f})"

            c1 = _contrast("logo_pretrained_cls", "logo_pretrained_pooled_linear")
            c2 = _contrast("logo_scratch_pooled_linear", "logo_pretrained_pooled_linear")
            c3 = _contrast("cnn_1d_baseline", "logo_pretrained_pooled_linear")
            L.append(f"| {b} | {c1} | {c2} | {c3} |")
        L.append("")

    return "\n".join(L) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ext-dir", default="data/external")
    p.add_argument("--checkpoint", default="runs/chr22-3mer-long/checkpoint.pt")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    p.add_argument("--budgets", nargs="+", default=["100", "250", "500", "full"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--no-dedup-train", action="store_true")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--lr-grid-logo", type=float, nargs="+", default=[5e-5, 1e-4, 3e-4, 1e-3])
    p.add_argument("--lr-grid-cnn", type=float, nargs="+", default=[3e-4, 1e-3, 3e-3])
    p.add_argument("--out-json", default="runs/external_validation/external_validation.json")
    p.add_argument("--out-md", default="runs/external_validation/external_validation.md")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    ext_dir = ROOT / args.ext_dir if not Path(args.ext_dir).is_absolute() else Path(args.ext_dir)
    ckpt_path = ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    out_json = ROOT / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)
    out_md = ROOT / args.out_md if not Path(args.out_md).is_absolute() else Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LogoConfig(**ckpt["config"])
    tok = KmerTokenizer(cfg.kmer)
    dedup_train = not args.no_dedup_train

    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        # Ensure current CLI seeds/budgets are unioned cleanly
        payload["seeds"] = sorted(set(payload.get("seeds", [])) | set(args.seeds))
        existing_b = [str(b) for b in payload.get("budgets", [])]
        for b in args.budgets:
            if str(b) not in existing_b:
                existing_b.append(str(b))
        payload["budgets"] = existing_b
    else:
        payload = {
            "checkpoint": str(args.checkpoint),
            "dedup_train": dedup_train,
            "seeds": list(args.seeds),
            "budgets": [str(b) for b in args.budgets],
            "tasks": {},
        }

    print(f"Device: {device} | Checkpoint: {ckpt_path.name} | Tasks: {args.tasks} | Budgets: {args.budgets} | Seeds: {args.seeds}")

    for task in args.tasks:
        tr_seqs, y_tr, te_seqs, y_te, removed = load_task_splits(ext_dir, task, dedup_train=dedup_train)
        max_bp = max(max(len(s) for s in tr_seqs), max(len(s) for s in te_seqs))
        # Exact token count for non-overlapping k-mer + [CLS]/[SEP], rounded up to multiple of 8
        raw_toks = (max_bp // cfg.kmer) + 2
        task_max_len = min(cfg.max_position_embeddings, ((raw_toks + 7) // 8) * 8)
        te_ds = SequenceClassificationDataset(te_seqs, y_te.tolist(), tok, max_length=task_max_len)

        tdata = payload["tasks"].setdefault(
            task,
            {"train_n": len(tr_seqs), "test_n": len(te_seqs), "dedup_removed": removed, "budgets": {}},
        )
        print(
            f"\n=== Task: {task} (train={len(tr_seqs)}, test={len(te_seqs)}, "
            f"dedup_removed={removed}, max_len={task_max_len}) ==="
        )

        for b_str in args.budgets:
            b_val = "full" if b_str == "full" else int(b_str)
            bdata = tdata["budgets"].setdefault(str(b_str), {})

            for seed in args.seeds:
                s_str = str(seed)
                tr_idx, val_idx = stratified_subsample_and_split(y_tr, b_val, val_fraction=0.2, seed=seed)
                sub_tr_seqs = [tr_seqs[i] for i in tr_idx]
                sub_y_tr = y_tr[tr_idx]
                sub_val_seqs = [tr_seqs[i] for i in val_idx]
                sub_y_val = y_tr[val_idx]
                all_sub_seqs = sub_tr_seqs + sub_val_seqs
                all_sub_y = np.concatenate([sub_y_tr, sub_y_val])

                for arm in args.arms:
                    adict = bdata.setdefault(arm, {})
                    if s_str in adict:
                        continue  # already completed (resumable!)

                    if arm == "comp67":
                        res = run_comp67(all_sub_seqs, all_sub_y, te_seqs, y_te, seed=seed)
                    else:
                        lr_grid = args.lr_grid_cnn if arm == "cnn_1d_baseline" else args.lr_grid_logo
                        res = run_neural_arm(
                            arm=arm,
                            tr_seqs=sub_tr_seqs,
                            y_tr=sub_y_tr,
                            val_seqs=sub_val_seqs,
                            y_val=sub_y_val,
                            te_ds=te_ds,
                            tok=tok,
                            cfg=cfg,
                            task_max_len=task_max_len,
                            checkpoint=str(ckpt_path),
                            lr_grid=lr_grid,
                            batch_size=args.batch_size,
                            max_epochs=args.max_epochs,
                            patience=args.patience,
                            device=device,
                            seed=seed,
                        )
                    adict[s_str] = res
                    print(
                        f"  [{task} | b={b_str:<4} | s={seed} | {arm:<29}] "
                        f"AUROC={res['auroc']:.4f} Acc={res['accuracy']:.4f} MCC={res['mcc']:.4f} "
                        f"({res['elapsed_seconds']}s)",
                        flush=True,
                    )
                    # Incremental save after every run
                    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    out_md.write_text(render_markdown(payload), encoding="utf-8")

    print(f"\nDone! Saved JSON -> {out_json}\nSaved Markdown -> {out_md}")


if __name__ == "__main__":
    main()
