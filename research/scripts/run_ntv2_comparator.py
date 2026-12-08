#!/usr/bin/env python
"""Priority 2: Strong Pretrained Comparator (Nucleotide Transformer v2 50M).

Evaluates `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` (whole-genome
pretrained across 850 species including human, ~53.8M encoder params) with both:
  - `ntv2_cls_linear`    : [CLS] token -> Linear(512, 1)
  - `ntv2_pooled_linear` : [CLS] + masked_mean + masked_max -> Linear(1536, 1)

Two complementary suites on the exact same splits & seeds as LOGO:
  1. External validation & low-label sample efficiency (Priority 1 splits):
     - enhancer_layer1 (dedup train, 100/250/500/full)
     - methyl_5hmC_Hsapiens (100/250/500/full)
     - methyl_4mC_Scerevisiae (100/250/500/full)
     - methyl_6mA_Hsapiens (100/250/500)
  2. Chr22 shuf3 promoter benchmark (exact 10-fold pair-grouped CV):
     - Directly tests whether whole-genome pretraining closes the gap to 1D CNN
       (0.9131 AUROC) and whether Pooled Linear still beats [CLS] at 50M scale.

Saves incremental JSON & Markdown after every completed run (100% resumable).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from logo.evaluate import ClassificationMetrics, compute_metrics
from logo.train import resolve_device, set_seed, stratified_folds
from finetune import load_csv  # noqa: E402
from run_external_validation import (  # noqa: E402
    load_task_splits,
    stratified_subsample_and_split,
)

_spec = importlib.util.spec_from_file_location("suite", ROOT / "scripts" / "run_baseline_suite.py")
suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(suite)
groups_from_names = suite.groups_from_names

MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"


class TokenizedSeqDataset(Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: List[int]):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class NTv2ForSequenceClassification(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_size: int, pooling: str = "cls_mean_max", dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        in_dim = hidden_size * 3 if pooling == "cls_mean_max" else hidden_size
        self.head = nn.Linear(in_dim, 1)
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor | None = None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state  # [B, L, H]
        cls = h[:, 0]
        if self.pooling == "cls_mean_max":
            mask = attention_mask.unsqueeze(-1).to(h.dtype)  # [B, L, 1]
            # Exclude [CLS] at pos 0 from mean/max if length > 1, matching LOGO
            if h.size(1) > 1:
                body_h = h[:, 1:]
                body_m = mask[:, 1:]
            else:
                body_h = h
                body_m = mask
            denom = body_m.sum(dim=1).clamp(min=1.0)
            mean_p = (body_h * body_m).sum(dim=1) / denom
            neg_inf = torch.finfo(h.dtype).min
            max_p = body_h.masked_fill(body_m == 0, neg_inf).max(dim=1).values
            feat = torch.cat([cls, mean_p, max_p], dim=-1)
        else:
            feat = cls

        logits = self.head(self.dropout(feat))
        res = {"logits": logits}
        if labels is not None:
            res["loss"] = self.loss_fn(logits.squeeze(-1), labels.to(logits.dtype))
        return res


@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device) -> ClassificationMetrics:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        labels = batch["labels"]
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
            logits = model(input_ids=ids, attention_mask=mask)["logits"]
        probs = torch.sigmoid(logits.squeeze(-1)).float().cpu().numpy()
        ps.extend(probs.tolist())
        ys.extend(labels.numpy().tolist())
    return compute_metrics(ys, ps)


def train_one_split(
    encoder: nn.Module,
    base_state: Dict[str, torch.Tensor],
    hidden_size: int,
    pooling: str,
    tr_ds: Dataset,
    val_ds: Dataset,
    te_ds: Dataset,
    lr_grid: List[float],
    batch_size: int,
    max_epochs: int,
    patience: int,
    device: torch.device,
    seed: int,
) -> dict:
    t0 = time.time()
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)

    best_val_key = (-1.0, -1.0)
    best_state_full = None
    best_lr = None
    total_params = None

    for lr in lr_grid:
        set_seed(seed)
        encoder.load_state_dict(base_state)
        model = NTv2ForSequenceClassification(encoder, hidden_size, pooling=pooling).to(device)
        if total_params is None:
            total_params = sum(p.numel() for p in model.parameters())

        # Differential LR: slightly higher head LR helps small-budget convergence
        opt = torch.optim.AdamW(
            [
                {"params": model.encoder.parameters(), "lr": lr, "weight_decay": 0.01},
                {"params": model.head.parameters(), "lr": lr * 5.0, "weight_decay": 0.01},
            ]
        )
        tr_loader = DataLoader(tr_ds, batch_size=min(batch_size, max(8, len(tr_ds))), shuffle=True, drop_last=False)

        best_ep_key = (-1.0, -1.0)
        best_ep_state = None
        bad = 0

        for _epoch in range(max_epochs):
            model.train()
            for batch in tr_loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False):
                    loss = model(input_ids=ids, attention_mask=mask, labels=lbls)["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            vm = eval_model(model, val_loader, device)
            ep_key = (vm.auroc, vm.f1)
            if ep_key > (best_ep_key[0] + 1e-6, best_ep_key[1]):
                best_ep_key = ep_key
                best_ep_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

        if best_ep_key > best_val_key:
            best_val_key = best_ep_key
            best_state_full = best_ep_state
            best_lr = lr

    # Score best model on test
    model = NTv2ForSequenceClassification(encoder, hidden_size, pooling=pooling).to(device)
    model.load_state_dict(best_state_full)
    tm = eval_model(model, te_loader, device)
    collapsed = bool(abs(tm.mcc) < 1e-9 and (tm.f1 < 1e-9 or abs(tm.accuracy - 0.5) < 1e-6))
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "total_params": int(total_params),
        "best_lr": float(best_lr),
        "val_auroc": float(best_val_key[0]),
        "val_f1": float(best_val_key[1]),
        "auroc": float(tm.auroc),
        "auprc": float(tm.auprc),
        "accuracy": float(tm.accuracy),
        "f1": float(tm.f1),
        "mcc": float(tm.mcc),
        "collapsed": collapsed,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def _sign_test_p(wins: int, n: int) -> float:
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)


def render_markdown(payload: dict) -> str:
    L = [
        "# Priority 2: Strong Pretrained Comparator (Nucleotide Transformer v2 50M)",
        "",
        f"- **Model:** `{payload['model_id']}` (~53.8M encoder params, whole-genome pretrained)",
        f"- **LR grid:** `{payload['lr_grid']}` | **Batch size:** `{payload['batch_size']}`",
        "",
    ]

    if payload.get("promoters_shuf3"):
        L += [
            "## 1. Chr22 `shuf3` Promoters (10-fold pair-grouped CV)",
            "",
            "| Arm | Seeds | AUROC (sd) | AUPRC | F1 | MCC (sd) | Collapsed folds |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, sdict in payload["promoters_shuf3"].items():
            vals = list(sdict.values())
            if not vals:
                continue
            aucs = [v["auroc"] for v in vals]
            auprcs = [v["auprc"] for v in vals]
            f1s = [v["f1"] for v in vals]
            mccs = [v["mcc"] for v in vals]
            col = sum(v["collapsed_folds"] for v in vals)
            tot = sum(v["folds"] for v in vals)
            auc_sd = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
            mcc_sd = statistics.stdev(mccs) if len(mccs) > 1 else 0.0
            L.append(
                f"| `{arm}` | {len(vals)} | {statistics.mean(aucs):.4f} ({auc_sd:.4f}) | "
                f"{statistics.mean(auprcs):.4f} | {statistics.mean(f1s):.4f} | "
                f"{statistics.mean(mccs):.4f} ({mcc_sd:.4f}) | {col}/{tot} |"
            )
        L.append("")

    if payload.get("external"):
        L.append("## 2. External Validation & Low-Label Regime")
        L.append("")
        for task, tdata in payload["external"].items():
            L.append(f"### {task}")
            L.append("")
            L.append("| Budget | Arm | Seeds | AUROC (sd) | AUPRC | Acc | MCC (sd) | Collapsed |")
            L.append("|---:|---|---:|---:|---:|---:|---:|---:|")
            for b, bdata in tdata.get("budgets", {}).items():
                for arm in ["ntv2_cls_linear", "ntv2_pooled_linear"]:
                    sdict = bdata.get(arm, {})
                    vals = list(sdict.values())
                    if not vals:
                        continue
                    aucs = [v["auroc"] for v in vals]
                    auprcs = [v["auprc"] for v in vals]
                    accs = [v["accuracy"] for v in vals]
                    mccs = [v["mcc"] for v in vals]
                    col = sum(1 for v in vals if v.get("collapsed"))
                    auc_sd = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
                    mcc_sd = statistics.stdev(mccs) if len(mccs) > 1 else 0.0
                    L.append(
                        f"| {b} | `{arm}` | {len(vals)} | {statistics.mean(aucs):.4f} ({auc_sd:.4f}) | "
                        f"{statistics.mean(auprcs):.4f} | {statistics.mean(accs):.4f} | "
                        f"{statistics.mean(mccs):.4f} ({mcc_sd:.4f}) | {col}/{len(vals)} |"
                    )
            L.append("")
    return "\n".join(L) + "\n"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ext-dir", default="data/external")
    p.add_argument("--promoter-csv", default="data/promoters_chr22_shuf3.csv")
    p.add_argument("--run-promoters", action="store_true", default=True)
    p.add_argument("--skip-promoters", action="store_true")
    p.add_argument("--promoter-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--promoter-folds", type=int, default=10)
    p.add_argument(
        "--tasks",
        nargs="*",
        default=["enhancer_layer1", "methyl_5hmC_Hsapiens", "methyl_4mC_Scerevisiae", "methyl_6mA_Hsapiens"],
    )
    p.add_argument("--budgets", nargs="+", default=["100", "250", "500", "full"])
    p.add_argument("--max-full-train", type=int, default=5000,
                   help="Skip 'full' budget when train_n > this (e.g. 6mA 18k) unless --include-large-full.")
    p.add_argument("--include-large-full", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--arms", nargs="+", default=["ntv2_cls_linear", "ntv2_pooled_linear"])
    p.add_argument("--lr-grid", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--out-json", default="runs/priority2_ntv2/ntv2_comparator.json")
    p.add_argument("--out-md", default="runs/priority2_ntv2/ntv2_comparator.md")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    ext_dir = ROOT / args.ext_dir if not Path(args.ext_dir).is_absolute() else Path(args.ext_dir)
    prom_csv = ROOT / args.promoter_csv if not Path(args.promoter_csv).is_absolute() else Path(args.promoter_csv)
    out_json = ROOT / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)
    out_md = ROOT / args.out_md if not Path(args.out_md).is_absolute() else Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    full_mlm = AutoModelForMaskedLM.from_pretrained(MODEL_ID, trust_remote_code=True)
    encoder = full_mlm.esm
    hidden_size = int(full_mlm.config.hidden_size)
    del full_mlm
    base_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    print(f"Loaded NT-v2 encoder (hidden={hidden_size}, params={sum(p.numel() for p in encoder.parameters()):,})", flush=True)

    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        payload = {
            "model_id": MODEL_ID,
            "lr_grid": args.lr_grid,
            "batch_size": args.batch_size,
            "promoters_shuf3": {},
            "external": {},
        }

    def save():
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        out_md.write_text(render_markdown(payload), encoding="utf-8")

    # ---------------- Suite 1: External Validation & Low-Label ----------------
    for task in args.tasks:
        tr_seqs, y_tr, te_seqs, y_te, removed = load_task_splits(ext_dir, task, dedup_train=True)
        # Pre-tokenize once per task (huge speedup!)
        tr_enc = tok(tr_seqs, return_tensors="pt", padding=True, truncation=True)
        te_enc = tok(te_seqs, return_tensors="pt", padding=True, truncation=True)
        te_ds = TokenizedSeqDataset(te_enc["input_ids"], te_enc["attention_mask"], y_te.tolist())

        tdata = payload["external"].setdefault(
            task, {"train_n": len(tr_seqs), "test_n": len(te_seqs), "dedup_removed": removed, "budgets": {}}
        )
        print(f"\n=== External Task: {task} (train={len(tr_seqs)}, test={len(te_seqs)}, tok_len={tr_enc['input_ids'].shape[1]}) ===", flush=True)

        for b_str in args.budgets:
            if b_str == "full" and len(tr_seqs) > args.max_full_train and not args.include_large_full:
                print(f"  [skip] {task} b=full (train_n={len(tr_seqs)} > {args.max_full_train})", flush=True)
                continue
            b_val = "full" if b_str == "full" else int(b_str)
            bdata = tdata["budgets"].setdefault(str(b_str), {})

            for seed in args.seeds:
                s_str = str(seed)
                tr_idx, val_idx = stratified_subsample_and_split(y_tr, b_val, val_fraction=0.2, seed=seed)
                tr_ds = TokenizedSeqDataset(
                    tr_enc["input_ids"][tr_idx], tr_enc["attention_mask"][tr_idx], y_tr[tr_idx].tolist()
                )
                val_ds = TokenizedSeqDataset(
                    tr_enc["input_ids"][val_idx], tr_enc["attention_mask"][val_idx], y_tr[val_idx].tolist()
                )

                for arm in args.arms:
                    adict = bdata.setdefault(arm, {})
                    if s_str in adict:
                        continue
                    pooling = "cls_mean_max" if "pooled" in arm else "cls"
                    res = train_one_split(
                        encoder=encoder,
                        base_state=base_state,
                        hidden_size=hidden_size,
                        pooling=pooling,
                        tr_ds=tr_ds,
                        val_ds=val_ds,
                        te_ds=te_ds,
                        lr_grid=args.lr_grid,
                        batch_size=args.batch_size,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        device=device,
                        seed=seed,
                    )
                    adict[s_str] = res
                    print(
                        f"  [{task} | b={b_str:<4} | s={seed} | {arm:<18}] "
                        f"AUROC={res['auroc']:.4f} Acc={res['accuracy']:.4f} MCC={res['mcc']:.4f} ({res['elapsed_seconds']}s)",
                        flush=True,
                    )
                    save()

    # ---------------- Suite 2: Chr22 shuf3 Promoters (10-fold grouped CV) ----------------
    if not args.skip_promoters:
        import csv as _csv
        seqs, labels, names = [], [], []
        with prom_csv.open("r", newline="", encoding="utf-8") as _fh:
            for _row in _csv.DictReader(_fh):
                seqs.append(_row["sequence"])
                labels.append(int(_row["label"]))
                names.append(_row.get("name", ""))
        y_all = np.array(labels, dtype=np.int64)
        groups = np.asarray(groups_from_names(names), dtype=object)
        all_enc = tok(seqs, return_tensors="pt", padding=True, truncation=True)
        print(f"\n=== Promoters shuf3 (n={len(seqs)}, folds={args.promoter_folds}, tok_len={all_enc['input_ids'].shape[1]}) ===", flush=True)

        for arm in args.arms:
            pooling = "cls_mean_max" if "pooled" in arm else "cls"
            adict = payload["promoters_shuf3"].setdefault(arm, {})
            for seed in args.promoter_seeds:
                s_str = str(seed)
                if s_str in adict:
                    continue
                t_seed = time.time()
                fold_ids = stratified_folds(y_all, n_folds=args.promoter_folds, seed=seed, groups=groups)
                fold_res = []
                for f in range(args.promoter_folds):
                    te_idx = np.where(fold_ids == f)[0]
                    trval_idx = np.where(fold_ids != f)[0]
                    # 85/15 stratified inner split by group
                    rng = np.random.default_rng(seed * 100 + f)
                    trval_groups = np.unique(groups[trval_idx])
                    rng.shuffle(trval_groups)
                    n_val_g = max(2, int(round(len(trval_groups) * 0.15)))
                    val_g_set = set(trval_groups[:n_val_g].tolist())
                    val_idx = [i for i in trval_idx if groups[i] in val_g_set]
                    tr_idx = [i for i in trval_idx if groups[i] not in val_g_set]

                    tr_ds = TokenizedSeqDataset(all_enc["input_ids"][tr_idx], all_enc["attention_mask"][tr_idx], y_all[tr_idx].tolist())
                    val_ds = TokenizedSeqDataset(all_enc["input_ids"][val_idx], all_enc["attention_mask"][val_idx], y_all[val_idx].tolist())
                    te_ds = TokenizedSeqDataset(all_enc["input_ids"][te_idx], all_enc["attention_mask"][te_idx], y_all[te_idx].tolist())

                    r = train_one_split(
                        encoder=encoder,
                        base_state=base_state,
                        hidden_size=hidden_size,
                        pooling=pooling,
                        tr_ds=tr_ds,
                        val_ds=val_ds,
                        te_ds=te_ds,
                        lr_grid=args.lr_grid,
                        batch_size=args.batch_size,
                        max_epochs=args.max_epochs,
                        patience=args.patience,
                        device=device,
                        seed=seed * 100 + f,
                    )
                    fold_res.append(r)

                agg = {
                    "folds": args.promoter_folds,
                    "total_params": fold_res[0]["total_params"],
                    "auroc": float(statistics.mean(r["auroc"] for r in fold_res)),
                    "auprc": float(statistics.mean(r["auprc"] for r in fold_res)),
                    "accuracy": float(statistics.mean(r["accuracy"] for r in fold_res)),
                    "f1": float(statistics.mean(r["f1"] for r in fold_res)),
                    "mcc": float(statistics.mean(r["mcc"] for r in fold_res)),
                    "collapsed_folds": sum(1 for r in fold_res if r["collapsed"]),
                    "elapsed_seconds": round(time.time() - t_seed, 2),
                    "per_fold": fold_res,
                }
                adict[s_str] = agg
                print(
                    f"  [promoters_shuf3 | s={seed} | {arm:<18}] "
                    f"AUROC={agg['auroc']:.4f} AUPRC={agg['auprc']:.4f} F1={agg['f1']:.4f} "
                    f"MCC={agg['mcc']:.4f} col={agg['collapsed_folds']}/{args.promoter_folds} ({agg['elapsed_seconds']}s)",
                    flush=True,
                )
                save()

    print(f"\nDone! Saved JSON -> {out_json}\nSaved Markdown -> {out_md}")


if __name__ == "__main__":
    main()
