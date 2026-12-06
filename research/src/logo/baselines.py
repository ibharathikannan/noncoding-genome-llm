"""Non-transformer baseline models for fair downstream comparison.

Prof Chua's scope emphasises comparing the LOGO transformer against relevant
baselines on identical data splits and metrics. Because earlier genomic
sequence models relied heavily on 1D convolutional motif scanners (e.g.
DeepBind / Kim-style multi-kernel CNNs), this module provides a clean PyTorch
multi-scale 1D CNN that matches ``LogoForSequenceClassification``'s exact
``forward(input_ids, attention_mask, labels) -> {"logits", "loss"}`` contract.

That way, ``finetune_once()`` and ``cross_validate()`` evaluate LOGO and the
1D CNN on the exact same stratified folds, batching, and metric harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CNN1DConfig:
    """Configuration for the multi-scale 1D CNN baseline.

    With 3-mer tokens, kernel sizes (3, 5, 7) span 9 bp, 15 bp, and 21 bp --
    matching the scale of canonical regulatory DNA motifs (e.g. TATA boxes and
    transcription factor binding sites).
    """

    embedding_size: int = 128
    num_filters: int = 128
    kernel_sizes: Tuple[int, ...] = (3, 5, 7)
    dropout_prob: float = 0.2


class CNN1DForSequenceClassification(nn.Module):
    """Multi-scale 1D CNN motif scanner over k-mer token sequences.

    Architecture:
        input_ids (B, T)
          -> Embedding(V, E)                        -> (B, T, E)
          -> transpose                              -> (B, E, T)
          -> parallel Conv1d(E -> F, k) + BN + GELU -> list of (B, F, T)
          -> masked global max-pool over T          -> list of (B, F)
          -> concat                                 -> (B, len(K) * F)
          -> Dropout -> Linear -> logits            -> (B, num_labels)
    """

    def __init__(
        self,
        vocab_size: int,
        num_labels: int = 1,
        pad_id: int = 0,
        config: Optional[CNN1DConfig] = None,
    ):
        super().__init__()
        self.config = config or CNN1DConfig()
        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.pad_id = pad_id

        self.embedding = nn.Embedding(
            vocab_size, self.config.embedding_size, padding_idx=pad_id
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.config.embedding_size,
                    out_channels=self.config.num_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in self.config.kernel_sizes
            ]
        )
        self.norms = nn.ModuleList(
            [nn.BatchNorm1d(self.config.num_filters) for _ in self.config.kernel_sizes]
        )
        self.dropout = nn.Dropout(self.config.dropout_prob)
        self.classifier = nn.Linear(
            self.config.num_filters * len(self.config.kernel_sizes), num_labels
        )
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        # (B, T) -> (B, T, E) -> (B, E, T) for Conv1d
        x = self.embedding(input_ids)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(x.dtype)
        x = x.transpose(1, 2)

        mask_3d = None
        if attention_mask is not None:
            mask_3d = attention_mask[:, None, :] == 0  # (B, 1, T), True where padded

        pooled_branches = []
        for conv, norm in zip(self.convs, self.norms):
            h = F.gelu(norm(conv(x)))  # (B, F, T)
            # Match original length in case an even kernel size adds 1 step
            h = h[:, :, : input_ids.size(1)]
            if mask_3d is not None:
                h = h.masked_fill(mask_3d, float("-inf"))
            pooled_branches.append(h.max(dim=-1).values)  # (B, F)

        pooled = self.dropout(torch.cat(pooled_branches, dim=-1))
        logits = self.classifier(pooled)
        out = {"logits": logits}
        if labels is not None:
            if self.num_labels == 1:
                out["loss"] = F.binary_cross_entropy_with_logits(
                    logits.squeeze(-1), labels.float()
                )
            else:
                out["loss"] = F.cross_entropy(logits, labels.long())
        return out
