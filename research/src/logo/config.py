"""Model and training configuration.

Defaults reproduce the reference paper's LOGO-3-mer setting exactly
(Yang et al. 2022, NAR 50(14):e81, Supplementary Table S1).

Verification target from Table S1 -- parameter counts for the full
pretraining model (encoder + MLM head):

    LOGO-3-mer    939,786
    LOGO-4-mer  1,004,286
    LOGO-5-mer  1,326,786
    LOGO-6-mer  2,939,286

`LogoConfig.describe_parameter_budget()` prints our count against these.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, Sequence
import json


# Reference parameter counts, Supplementary Table S1.
REFERENCE_PARAMETER_COUNTS = {3: 939_786, 4: 1_004_286, 5: 1_326_786, 6: 2_939_286}

# Reference MLM accuracy plateau per k-mer setting, Supplementary Table S5.
REFERENCE_MLM_ACCURACY = {3: 0.894, 4: 0.889, 5: 0.885, 6: 0.888}

# Reference wall-clock hours per pretraining epoch on 4x V100 32GB, Table S1.
REFERENCE_HOURS_PER_EPOCH = {3: 11.4, 4: 22.3, 5: 30.3, 6: 70.8}


@dataclass
class LogoConfig:
    """ALBERT-style encoder configuration.

    The paper's values (Methods, and Supplementary Table S1):
        L = 2, E = 128, H = 256, A = 8, intermediate = 4H
        vocabulary = 5**k (A, C, G, T, N) plus special tokens
        Adam, lr = 1e-5, all other hyperparameters ALBERT defaults.
    """

    # --- tokenisation -------------------------------------------------
    kmer: int = 3
    stride: int = 1
    sequence_bp: int = 1000

    # --- architecture (paper values; do not change without recording why)
    num_hidden_layers: int = 2          # L
    embedding_size: int = 128           # E  (factorised: E < H)
    hidden_size: int = 256              # H
    num_attention_heads: int = 8        # A
    intermediate_size: Optional[int] = None   # defaults to 4 * H
    max_position_embeddings: int = 512  # BERT/ALBERT ceiling
    type_vocab_size: int = 2
    hidden_dropout_prob: float = 0.0
    attention_probs_dropout_prob: float = 0.0
    layer_norm_eps: float = 1e-12
    share_layer_weights: bool = True    # ALBERT cross-layer sharing

    # Multi-scale Conv1D module, inserted between the embeddings and the
    # transformer layers. Supplementary Text S2 and S7: "1-dimension
    # convolutional layer is added before feeding token embeddings into
    # Transformer. Different kernel sizes (2,3,5) of convolution layer with 1
    # stride are integrated to capture multi-scale features."
    #
    # None by default, and that is deliberate: the paper applies this module to
    # the DOWNSTREAM task models (LOGO-EPI, LOGO-919), not to the pretrained
    # masked-LM whose parameter counts Table S1 reports. Switching it on for
    # pretraining would break the Table S1 parity check in
    # describe_parameter_budget(). Set it to (2, 3, 5) for a downstream model.
    conv_kernel_sizes: Optional[Sequence[int]] = None
    # Downstream sequence pooling strategy (Rung C, docs/architecture/03-pooled-head.svg).
    # "cls" reproduces the paper's [CLS]-only head; "cls_mean_max" concatenates
    # [CLS], masked mean-pool, and masked max-pool (3H -> H -> GELU -> num_labels).
    pooling: str = "cls"
    # Classification head architecture: "auto" keeps backward compatibility
    # ("linear" for "cls", "mlp" for "cls_mean_max"); setting "linear" or "mlp"
    # explicitly isolates pooling from head capacity in control ablations.
    head_type: str = "auto"
    tie_mlm_decoder: bool = True        # MLM decoder tied to input embedding

    # --- MLM objective (BERT recipe, kept by LOGO) --------------------
    mlm_probability: float = 0.15
    mask_replace_prob: float = 0.80
    random_replace_prob: float = 0.10
    # remaining 0.10 left unchanged

    # --- optimisation --------------------------------------------------
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-6
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.0

    # --- runtime -------------------------------------------------------
    seed: int = 42

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} is not divisible by "
                f"num_attention_heads {self.num_attention_heads}"
            )
        if not 3 <= self.kmer <= 6:
            raise ValueError(
                f"kmer must be in 3..6 (Supplementary Table S1 justifies this "
                f"range); got {self.kmer}"
            )
        probs = self.mask_replace_prob + self.random_replace_prob
        if probs > 1.0 + 1e-9:
            raise ValueError("mask_replace_prob + random_replace_prob exceeds 1.0")
        if self.pooling not in ("cls", "cls_mean_max"):
            raise ValueError(
                f"pooling must be 'cls' or 'cls_mean_max'; got {self.pooling!r}"
            )
        if self.head_type not in ("auto", "linear", "mlp"):
            raise ValueError(
                f"head_type must be 'auto', 'linear', or 'mlp'; got {self.head_type!r}"
            )

    # --- derived ---------------------------------------------------------
    @property
    def tokens_per_sequence(self) -> int:
        """Token count for one `sequence_bp` window at this k-mer setting.

        The paper reports 333 / 250 / 200 / 166 tokens for k = 3 / 4 / 5 / 6
        encoding 1000 bp, i.e. floor(bp / k).
        """
        return self.sequence_bp // self.kmer

    @property
    def reference_parameter_count(self) -> int:
        return REFERENCE_PARAMETER_COUNTS[self.kmer]

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def from_json(cls, path) -> "LogoConfig":
        with open(path, encoding="utf-8") as fh:
            return cls(**json.load(fh))


@dataclass
class PretrainConfig:
    """Pretraining run configuration.

    Reference scale (Table S1, 3-mer): batch 2048 across 4x V100 32GB,
    17,016 MiB per GPU, 4000 steps/epoch, 11.4 h/epoch, plateau at 15 epochs.

    On a single 8 GB card none of that is reachable, so every reduction below
    is a documented scaling decision -- see `scaling_note`.
    """

    corpus_fraction: float = 1.0
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_steps: int = 1000
    eval_every: int = 200
    save_every: int = 500
    num_workers: int = 0
    amp_dtype: str = "bf16"       # "bf16" | "fp16" | "off"
    scaling_note: str = ""

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps


@dataclass
class FinetuneConfig:
    """Fine-tuning configuration.

    Paper values: batch 128, max 20 epochs, early stopping, ~45 s per epoch.
    """

    batch_size: int = 128
    max_epochs: int = 20
    learning_rate: float = 1e-5
    early_stopping_patience: int = 3
    n_folds: int = 10
    freeze_encoder: bool = False   # True reproduces feature-extraction ablation
    label_budget: Optional[int] = None  # subsample labelled set; None = all
    seed: int = 42
    # Fraction of each training fold held back to choose the stopping epoch.
    # This must be > 0 for a cross-validated score to mean anything: with 0 the
    # stopping epoch is chosen on the outer fold, which makes every reported
    # metric a max over epochs on the data it claims to generalise to.
    inner_val_fraction: float = 0.2
    # Candidate learning rates. When set, each fold picks one on its own inner
    # split instead of trusting a hand-chosen constant. A control that silently
    # fails to converge at a fixed rate looks exactly like a model that has
    # nothing to learn, which is how an untrained baseline turns into a result.
    lr_grid: Optional[Sequence[float]] = None
