"""The promoter classifier, pulled from Hugging Face and held in memory.

This follows the pattern the NeuroLens backend already uses in production: the
API answers immediately, the model loads on a background thread, and every
request that needs it waits on one lock rather than loading its own copy.
Hugging Face is the source of truth; a local checkpoint is the fallback, which
is what local development and the tests use.

Inference is CPU-only and deliberately so. The model is about 4 MB and scoring
one 300 bp window is milliseconds, so a GPU would buy nothing and would tie the
web tier to a GPU SKU.

The architecture itself is not duplicated here. ``logo`` is the training
project's own package: locally it is imported from ``research/src`` and in the
container the Dockerfile copies it to ``/app/logo``. One definition, no drift.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)

# Guarded by _lock; read freely once status is "ready".
_MODEL: Any = None
_TOKENIZER: Any = None
_META: dict[str, Any] = {}
_INFO: dict[str, Any] = {
    "status": "not loaded", "source": None, "revision": None,
    "loaded_at": None, "error": None,
}
_lock = threading.Lock()

VALID_BASES = set("ACGTN")


def info() -> dict[str, Any]:
    """A copy of the loader's state, for the status endpoint."""
    return dict(_INFO)


def _config_from_meta(config_cls, published: dict):
    """Build a LogoConfig from a published config, tolerating version drift.

    The image carries a copy of research/src/logo, so the container's
    LogoConfig can lag the one a model was exported with. A field added
    upstream -- conv_kernel_sizes was the first -- then made this a
    TypeError, and the model simply failed to load with a message that
    named the keyword but not the cause.

    Unknown fields are dropped and logged rather than raised on. A field
    this code does not know about is one it cannot act on anyway, so the
    model it builds is the one this version of the package can express.
    Fields that are genuinely required will surface as a state_dict
    mismatch at load_state_dict, which is a loud and accurate failure.
    """
    import dataclasses

    known = {f.name for f in dataclasses.fields(config_cls)}
    extra = sorted(set(published) - known)
    if extra:
        logger.warning(
            "published config has fields this build does not know: %s "
            "-- ignoring them; rebuild the image from the current "
            "research/src/logo if the model needs them", ", ".join(extra))
    return config_cls(**{k: v for k, v in published.items() if k in known})


def _ensure_logo_importable(settings: Settings) -> None:
    """Put the training project's package on the path if it is not already."""
    try:
        import logo  # noqa: F401
        return
    except ImportError:
        pass
    code_dir = Path(settings.model_code_dir)
    if code_dir.is_dir() and str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))


def _resolve_weights(settings: Settings) -> tuple[Path | None, str | None, str | None]:
    """The classifier file: Hugging Face first, the local checkpoint second."""
    if settings.hf_repo_id:
        try:
            from huggingface_hub import hf_hub_download, model_info

            logger.info("Downloading %s/%s from Hugging Face",
                        settings.hf_repo_id, settings.hf_classifier_filename)
            path = hf_hub_download(
                repo_id=settings.hf_repo_id,
                filename=settings.hf_classifier_filename,
                revision=settings.hf_revision or None,
                token=settings.hf_token or None,
            )
            # The weights are safetensors -- tensors and nothing else -- so the
            # label names, k and the validation figures live in a separate
            # file. Fetch it here rather than assuming it is already beside the
            # weights: hf_hub_download places one file per call into the
            # snapshot, so without this the snapshot holds the weights alone.
            hf_hub_download(
                repo_id=settings.hf_repo_id,
                filename=settings.hf_config_filename,
                revision=settings.hf_revision or None,
                token=settings.hf_token or None,
            )
            revision = settings.hf_revision
            if not revision:
                try:
                    revision = (model_info(settings.hf_repo_id,
                                           token=settings.hf_token or None).sha or "")[:7]
                except Exception:  # noqa: BLE001 - the sha is cosmetic
                    revision = None
            return Path(path), f"Hugging Face - {settings.hf_repo_id}", revision
        except Exception as exc:  # noqa: BLE001 - any failure falls back to local
            logger.warning("Hugging Face download failed (%s); trying %s",
                           exc, settings.local_model_path)

    local = Path(settings.local_model_path)
    if local.exists():
        return local, f"Local file - {local}", None
    return None, None, None


def load(settings: Settings):
    """Load the classifier once. Returns the model, or None if unavailable."""
    global _MODEL, _TOKENIZER, _META

    with _lock:
        if _MODEL is not None:
            return _MODEL
        if settings.skip_model_load:
            _INFO.update(status="disabled", error=None)
            return None

        _INFO.update(status="loading", error=None)
        path, source, revision = _resolve_weights(settings)
        if path is None:
            _INFO.update(status="error",
                         error="No classifier found on Hugging Face or on disk")
            logger.error(_INFO["error"])
            return None

        try:
            _ensure_logo_importable(settings)
            import torch
            from logo.config import LogoConfig
            from logo.model import LogoForSequenceClassification
            from logo.tokenizer import KmerTokenizer

            if path.suffix == ".safetensors":
                from safetensors.torch import load_file
                import json
                state = load_file(str(path))
                meta = json.loads((path.parent / settings.hf_config_filename).read_text("utf-8"))
            else:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                state = blob["model_state_dict"]
                meta = {k: v for k, v in blob.items() if k != "model_state_dict"}

            config = _config_from_meta(LogoConfig, meta["config"])
            tokenizer = KmerTokenizer(meta["kmer"])
            model = LogoForSequenceClassification(
                config, tokenizer.vocab_size,
                num_labels=meta.get("num_labels", 1), pad_id=tokenizer.pad_id)
            model.load_state_dict(state)
            model.eval()

            from logo.model import count_parameters
            _MODEL, _TOKENIZER, _META = model, tokenizer, meta
            _INFO.update(
                status="ready", source=source, revision=revision,
                loaded_at=datetime.now(timezone.utc).isoformat(),
                parameters=count_parameters(model),
                kmer=meta["kmer"],
                max_length=meta.get("max_length"),
                window_bp=config.sequence_bp,
                labels=meta.get("labels", ["negative", "positive"]),
                task=meta.get("task"),
                trained_from=meta.get("trained_from"),
                validation=meta.get("validation"),
            )
            logger.info("Classifier ready (%s, %s parameters)", source, f"{count_parameters(model):,}")
            return _MODEL
        except Exception as exc:  # noqa: BLE001 - surfaced through /api/model
            _INFO.update(status="error", error=f"Model failed to load: {exc}")
            logger.exception("Model failed to load")
            return None


def load_in_background(settings: Settings) -> None:
    threading.Thread(target=load, args=(settings,), daemon=True).start()


def clean_sequence(raw: str) -> str:
    """Strip FASTA headers and whitespace, upper-case, and validate the alphabet."""
    lines = [line.strip() for line in raw.splitlines() if not line.startswith(">")]
    seq = "".join(lines).replace(" ", "").upper()
    bad = sorted(set(seq) - VALID_BASES)
    if bad:
        raise ValueError(f"sequence contains characters that are not DNA bases: {', '.join(bad)}")
    return seq


def predict(settings: Settings, sequence: str) -> dict[str, Any]:
    """Score one sequence. Raises RuntimeError if the model is unavailable."""
    import torch

    model = load(settings)
    if model is None:
        raise RuntimeError(_INFO.get("error") or "Model not loaded")

    window = _META.get("config", {}).get("sequence_bp") or 300
    max_length = _META.get("max_length") or (window // _META["kmer"] + 2)

    started = time.perf_counter()
    # The model was trained on a fixed window. A longer sequence is scored in
    # consecutive windows so the caller sees where the signal is, rather than
    # the model silently reading only the first 300 bases.
    windows = [sequence[i:i + window] for i in range(0, max(1, len(sequence) - window + 1), window)]
    windows = [w for w in windows if len(w) == window] or [sequence[:window].ljust(window, "N")]

    # Encoded exactly as SequenceClassificationDataset does at training time:
    # frame 0, special tokens, padded to max_length. Anything else here and the
    # model would see a different input shape than it was trained on.
    encoded = [
        _TOKENIZER.encode(w, frame=0, add_special_tokens=True,
                          max_length=max_length, pad_to_max_length=True)
        for w in windows
    ]
    input_ids = torch.tensor(encoded, dtype=torch.long)
    attention_mask = (input_ids != _TOKENIZER.pad_id).long()

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
        probs = torch.sigmoid(logits.squeeze(-1)).tolist()
    if isinstance(probs, float):
        probs = [probs]

    from app.ml import composition_baseline

    labels = _META.get("labels", ["negative", "positive"])
    best = max(range(len(probs)), key=lambda i: probs[i])
    baseline = composition_baseline.score_windows(windows, labels)
    return {
        "probability": probs[best],
        "prediction": labels[1] if probs[best] >= 0.5 else labels[0],
        "labels": labels,
        "windows": [
            {"start": i * window, "end": i * window + window, "probability": p}
            for i, p in enumerate(probs)
        ],
        "window_bp": window,
        "sequence_bp": len(sequence),
        "inference_seconds": round(time.perf_counter() - started, 4),
        "baseline": baseline,
        "model": {
            "source": _INFO.get("source"),
            "revision": _INFO.get("revision"),
            "task": _META.get("task"),
        },
    }
