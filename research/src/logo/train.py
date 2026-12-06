"""Pretraining (stage 1) and fine-tuning (stage 2) loops.

Checkpoint-and-resume is built in from the first version rather than added
later, because Colab sessions disconnect and the reference-scale run is long.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from .config import LogoConfig, PretrainConfig, FinetuneConfig
from .evaluate import ClassificationMetrics, compute_metrics, aggregate_folds
from .model import LogoForMaskedLM, LogoForSequenceClassification
from .tokenizer import KmerTokenizer


def resolve_device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(prefer)


def _amp_dtype(name: str) -> Optional[torch.dtype]:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "off": None}.get(name)


def set_seed(seed: int) -> None:
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, eps: float):
    """AdamW with no decay on bias and LayerNorm -- the BERT/ALBERT default."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (p.ndim == 1 or name.endswith(".bias")) else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, eps=eps,
    )


# ------------------------------------------------------------ stage 1 -----

def pretrain(
    model: LogoForMaskedLM,
    dataset: Dataset,
    collator,
    cfg: LogoConfig,
    run: PretrainConfig,
    out_dir: str | Path,
    device: Optional[torch.device] = None,
    eval_dataset: Optional[Dataset] = None,
    resume_from: Optional[str] = None,
    log_every: int = 50,
    verbose: bool = True,
) -> Dict:
    """Masked-language-model pretraining. Returns the run history."""
    device = device or resolve_device()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    model.to(device)
    optimizer = build_optimizer(model, cfg.learning_rate, cfg.weight_decay, cfg.adam_epsilon)
    amp = _amp_dtype(run.amp_dtype) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(amp is torch.float16))

    loader = DataLoader(
        dataset, batch_size=run.batch_size, shuffle=True,
        collate_fn=collator, num_workers=run.num_workers, drop_last=True,
        pin_memory=(device.type == "cuda"),
    )

    start_step = 0
    history: List[Dict] = []
    if resume_from and Path(resume_from).exists():
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_step = ck.get("step", 0)
        history = ck.get("history", [])
        if verbose:
            print(f"resumed from {resume_from} at step {start_step}")

    model.train()
    step = start_step
    t0 = time.time()
    running_loss, running_acc, seen = 0.0, 0.0, 0
    done = False

    while not done:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            ctx = (torch.autocast("cuda", dtype=amp) if amp is not None
                   else torch.autocast("cpu", enabled=False))
            with ctx:
                res = model(**batch)
                loss = res["loss"] / run.gradient_accumulation_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(res["loss"].detach())
            running_acc += float(res["accuracy"].detach())
            seen += 1

            if seen % run.gradient_accumulation_steps == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if verbose and step % log_every == 0:
                    n = max(1, seen)
                    print(
                        f"  step {step:>6}/{run.max_steps}  "
                        f"loss {running_loss / n:.4f}  "
                        f"mlm_acc {running_acc / n:.4f}  "
                        f"{(time.time() - t0) / max(1, step - start_step):.2f}s/step"
                    )

                if step % run.eval_every == 0:
                    rec = {
                        "step": step,
                        "train_loss": running_loss / max(1, seen),
                        "train_mlm_accuracy": running_acc / max(1, seen),
                        "elapsed_s": round(time.time() - t0, 1),
                    }
                    if eval_dataset is not None:
                        rec.update(
                            evaluate_mlm(model, eval_dataset, collator, device,
                                         batch_size=run.batch_size)
                        )
                        model.train()
                    history.append(rec)
                    running_loss, running_acc, seen = 0.0, 0.0, 0

                if step % run.save_every == 0 or step >= run.max_steps:
                    save_checkpoint(out / "checkpoint.pt", model, optimizer, step,
                                    cfg, run, history)

                if step >= run.max_steps:
                    done = True
                    break

    save_checkpoint(out / "checkpoint.pt", model, optimizer, step, cfg, run, history)
    with open(out / "history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    return {"steps": step, "history": history,
            "wall_clock_s": round(time.time() - t0, 1)}


@torch.no_grad()
def evaluate_mlm(
    model: LogoForMaskedLM,
    dataset: Dataset,
    collator,
    device: torch.device,
    batch_size: int = 32,
    max_batches: int = 20,
) -> Dict[str, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collator)
    tot_loss, tot_acc, n = 0.0, 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        res = model(**batch)
        tot_loss += float(res["loss"]); tot_acc += float(res["accuracy"]); n += 1
    return {
        "eval_loss": tot_loss / max(1, n),
        "eval_mlm_accuracy": tot_acc / max(1, n),
    }


def save_checkpoint(path, model, optimizer, step, cfg, run, history) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "config": asdict(cfg),
            "run_config": asdict(run),
            "history": history,
        },
        path,
    )


# ------------------------------------------------------------ stage 2 -----

def finetune_once(
    model: LogoForSequenceClassification,
    train_ds: Dataset,
    val_ds: Dataset,
    cfg: FinetuneConfig,
    device: Optional[torch.device] = None,
    collate_fn=None,
    amp_dtype: str = "bf16",
    verbose: bool = False,
) -> Tuple[ClassificationMetrics, Dict]:
    """One fine-tuning run with early stopping on validation F1."""
    device = device or resolve_device()
    model.to(device)
    opt = build_optimizer(model, cfg.learning_rate, 0.01, 1e-6)
    amp = _amp_dtype(amp_dtype) if device.type == "cuda" else None

    tl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                    collate_fn=collate_fn, drop_last=False)

    best: Optional[ClassificationMetrics] = None
    best_f1, bad_epochs = -1.0, 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    hist: List[Dict] = []

    for epoch in range(cfg.max_epochs):
        model.train()
        tot, nb = 0.0, 0
        for batch in tl:
            batch = {k: v.to(device) for k, v in batch.items()}
            ctx = (torch.autocast("cuda", dtype=amp) if amp is not None
                   else torch.autocast("cpu", enabled=False))
            with ctx:
                res = model(**batch)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(res["loss"].detach()); nb += 1

        m = predict_and_score(model, val_ds, device, cfg.batch_size, collate_fn)
        hist.append({"epoch": epoch, "train_loss": tot / max(1, nb),
                     "val_f1": m.f1, "val_auroc": m.auroc})
        if verbose:
            print(f"    epoch {epoch:>2}  loss {tot / max(1, nb):.4f}  {m}")

        if m.f1 > best_f1 + 1e-6:
            best_f1, best, bad_epochs = m.f1, m, 0
            # Keep the weights that earned the best score, not whatever the
            # last epoch left behind. Without this the returned model and the
            # returned metrics describe two different models.
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best, {"history": hist, "epochs_run": len(hist)}


@torch.no_grad()
def predict_and_score(
    model: LogoForSequenceClassification,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 128,
    collate_fn=None,
) -> ClassificationMetrics:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_fn)
    ys: List[int] = []
    ps: List[float] = []
    for batch in loader:
        labels = batch["labels"]
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"],
                       attention_mask=batch["attention_mask"])["logits"]
        probs = torch.sigmoid(logits.squeeze(-1)).float().cpu().numpy()
        ps.extend(probs.tolist())
        ys.extend(labels.cpu().numpy().tolist())
    return compute_metrics(ys, ps)


def stratified_folds(
    y: np.ndarray,
    n_folds: int,
    seed: int,
    groups: Optional[Sequence] = None,
) -> np.ndarray:
    """Fold index per example, balanced per class.

    Exposed so that a baseline which does not go through `cross_validate`
    (a scikit-learn composition model, say) can be scored on exactly the same
    folds as the neural arms. Two baselines on different folds are not a
    comparison.

    `groups` keeps related examples together
    ----------------------------------------
    When a negative is *derived* from a particular positive -- as the shuffled
    negatives are, each being a k-mer-preserving shuffle of one promoter --
    the two share everything the shuffle preserves. Splitting them across folds
    leaks: a model that memorises the training positive's composition is then
    actively *wrong* on its paired negative in the test fold.

    That is not hypothetical. On the k=3 shuffled set, composition-only
    logistic regression scored AUROC 0.2372 -- far below the 0.5 that "no
    signal" should give, because it was systematically ranking each negative
    like the positive it came from. Passing `groups` puts both members of a
    pair in the same fold and restores 0.5.

    Each group must have the same class composition for stratification to
    survive; the pairs used here are one positive and one negative, so it does.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=np.int64)

    if groups is None:
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            folds[idx] = np.arange(len(idx)) % n_folds
        return folds

    groups = np.asarray(groups, dtype=object)
    uniq = np.unique(groups)
    order = np.arange(len(uniq))
    rng.shuffle(order)
    assignment = {uniq[g]: i % n_folds for i, g in enumerate(order)}
    for i, g in enumerate(groups):
        folds[i] = assignment[g]
    return folds


def _stratified_split(
    idx: np.ndarray, y: np.ndarray, val_fraction: float, seed: int
) -> Tuple[List[int], List[int]]:
    """Split `idx` into (train, val), keeping each class's proportion.

    At least one example of every class lands in the validation side, so early
    stopping always has both classes to score against.
    """
    rng = np.random.default_rng(seed)
    tr: List[int] = []
    va: List[int] = []
    for cls in np.unique(y):
        pos = idx[y == cls].copy()
        rng.shuffle(pos)
        k = max(1, int(round(len(pos) * val_fraction)))
        k = min(k, max(1, len(pos) - 1))  # never take a whole class
        va.extend(pos[:k].tolist())
        tr.extend(pos[k:].tolist())
    return tr, va


def cross_validate(
    make_model,
    dataset: Dataset,
    labels: Sequence[int],
    cfg: FinetuneConfig,
    device: Optional[torch.device] = None,
    collate_fn=None,
    verbose: bool = True,
    groups: Optional[Sequence] = None,
) -> Dict:
    """Stratified k-fold cross-validation with nested epoch selection.

    `groups` is passed straight to `stratified_folds`; use it whenever a
    negative is derived from a particular positive, or the pair will be split
    across folds and the benchmark will leak.

    `make_model` is a zero-argument factory, called fresh for every fold so no
    information leaks between folds.

    Each outer fold is scored exactly once, by a model whose stopping epoch was
    chosen on an inner split taken out of that fold's *training* data. This
    matters more than it looks: training for up to `max_epochs` and keeping the
    best epoch as measured on the test fold is a max over dozens of noisy
    estimates, and it flatters the arm with the noisiest learning curve by the
    most. Measured on this project's promoter task it inflated a randomly
    initialised model by +0.14 F1 at n=100 against +0.05 for a pretrained one,
    which was enough to reverse the sign of the comparison.

    Set `cfg.inner_val_fraction = 0.0` to recover the old behaviour. Nothing
    reported as a generalisation estimate should use it.
    """
    device = device or resolve_device()
    y = np.asarray(labels)
    folds = stratified_folds(y, cfg.n_folds, cfg.seed, groups=groups)

    per_fold: List[ClassificationMetrics] = []
    chosen_lrs: List[float] = []
    for f in range(cfg.n_folds):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0].tolist()

        if cfg.inner_val_fraction > 0:
            inner_tr, inner_va = _stratified_split(
                tr, y[tr], cfg.inner_val_fraction, cfg.seed + 1000 + f
            )
        else:  # legacy: stop on the outer fold. Biased; kept only for comparison.
            inner_tr, inner_va = tr.tolist(), te

        # The inner split chooses the stopping epoch and, when a grid is given,
        # the learning rate too. Both choices are made without the outer fold.
        best_model, best_inner, chosen_lr = None, -1.0, cfg.learning_rate
        for lr in (cfg.lr_grid or [cfg.learning_rate]):
            trial_cfg = replace(cfg, learning_rate=lr)
            model = make_model()
            m_inner, _ = finetune_once(
                model, Subset(dataset, inner_tr), Subset(dataset, inner_va),
                trial_cfg, device=device, collate_fn=collate_fn, verbose=False,
            )
            # A degenerate model scores a respectable F1 by calling everything
            # positive, so rank candidates on MCC, which that trick cannot fool.
            # MCC is NaN for a single-class prediction, and NaN loses every
            # comparison -- without the `best_model is None` guard an all-
            # degenerate fold would select nothing at all.
            score = m_inner.mcc if m_inner is not None else float("nan")
            if score != score:  # NaN
                score = -1.0
            if best_model is None or score > best_inner:
                best_model, best_inner, chosen_lr = model, score, lr

        chosen_lrs.append(chosen_lr)
        # finetune_once leaves the best-scoring weights in `best_model`, so this
        # is one clean measurement of what the inner split selected.
        m = predict_and_score(best_model, Subset(dataset, te), device,
                              cfg.batch_size, collate_fn)
        per_fold.append(m)
        if verbose:
            print(f"  fold {f + 1}/{cfg.n_folds}: lr={chosen_lr:.0e} {m}")

    return {
        "per_fold": [m.to_dict() for m in per_fold],
        "aggregate": aggregate_folds(per_fold),
        "chosen_learning_rates": chosen_lrs,
    }
