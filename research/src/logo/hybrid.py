"""Rung D: Late-fusion parallel hybrid (Pretrained LOGO + 1D CNN motif scanner).

Implements ``docs/architecture/04-parallel-hybrid.svg`` with the readout lesson
learned from the Rung C 3-arm control:
  - Branch 1 (Pretrained LOGO): ``LogoEncoder`` -> ``[CLS] + masked mean + masked max``
    (768-d) -> ``LayerNorm``
  - Branch 2 (Motif scanner): ``CNN1DForSequenceClassification`` conv backbone
    (k=3,5,7, 128 filters, BatchNorm, GELU, masked global max-pool, 384-d) -> ``LayerNorm``
  - Late fusion: ``Concat(768 + 384 = 1152)`` -> ``Dropout`` -> ``Linear(1152 -> 1)``
    (or optional 2-layer MLP via ``fusion_head="mlp"``).

Supports mandatory branch-freezing ablations (``freeze_logo=True`` and
``freeze_cnn=True``) so we can verify whether both modalities genuinely
contribute when compared against a standalone 1D CNN and a width-matched 1D CNN.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import CNN1DConfig, CNN1DForSequenceClassification
from .config import LogoConfig
from .model import LogoEncoder


class LogoHybridForSequenceClassification(nn.Module):
    """Late-fusion parallel hybrid of Pretrained LOGO and multi-scale 1D CNN."""

    def __init__(
        self,
        logo_config: LogoConfig,
        vocab_size: int,
        num_labels: int = 1,
        pad_id: int = 0,
        cnn_config: Optional[CNN1DConfig] = None,
        fusion_head: str = "linear",
        dropout_prob: float = 0.2,
        freeze_logo: bool = False,
        freeze_cnn: bool = False,
    ):
        super().__init__()
        if fusion_head not in ("linear", "mlp"):
            raise ValueError(f"fusion_head must be 'linear' or 'mlp'; got {fusion_head!r}")

        self.logo_config = logo_config
        self.cnn_config = cnn_config or CNN1DConfig()
        self.num_labels = num_labels
        self.fusion_head = fusion_head
        self.freeze_logo = freeze_logo
        self.freeze_cnn = freeze_cnn

        # Branch 1: Pretrained LOGO encoder
        self.logo_encoder = LogoEncoder(logo_config, vocab_size, pad_id)
        logo_dim = logo_config.hidden_size * 3
        self.logo_norm = nn.LayerNorm(logo_dim)

        # Branch 2: Multi-scale 1D CNN motif scanner (reuse CNN1D backbone without its classifier)
        cnn_full = CNN1DForSequenceClassification(
            vocab_size=vocab_size, num_labels=num_labels, pad_id=pad_id, config=self.cnn_config
        )
        self.cnn_embedding = cnn_full.embedding
        self.cnn_convs = cnn_full.convs
        self.cnn_norms = cnn_full.norms
        cnn_dim = self.cnn_config.num_filters * len(self.cnn_config.kernel_sizes)
        self.cnn_norm = nn.LayerNorm(cnn_dim)

        # Late fusion head
        fused_dim = logo_dim + cnn_dim
        self.dropout = nn.Dropout(dropout_prob)
        if fusion_head == "mlp":
            self.fusion_proj = nn.Linear(fused_dim, logo_config.hidden_size)
            nn.init.normal_(self.fusion_proj.weight, std=0.02)
            nn.init.zeros_(self.fusion_proj.bias)
            self.classifier = nn.Linear(logo_config.hidden_size, num_labels)
        else:
            self.fusion_proj = None
            self.classifier = nn.Linear(fused_dim, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

        if freeze_logo:
            for p in self.logo_encoder.parameters():
                p.requires_grad = False
        if freeze_cnn:
            for m in (self.cnn_embedding, self.cnn_convs, self.cnn_norms):
                for p in m.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True) -> "LogoHybridForSequenceClassification":
        super().train(mode)
        # Keep any frozen branch strictly in eval mode so dropout / BatchNorm stats do not drift.
        if self.freeze_logo:
            self.logo_encoder.eval()
        if self.freeze_cnn:
            self.cnn_embedding.eval()
            self.cnn_convs.eval()
            self.cnn_norms.eval()
        return self

    @classmethod
    def from_pretrained_encoder(
        cls,
        checkpoint_path: str,
        logo_config: LogoConfig,
        vocab_size: int,
        num_labels: int = 1,
        pad_id: int = 0,
        cnn_config: Optional[CNN1DConfig] = None,
        fusion_head: str = "linear",
        dropout_prob: float = 0.2,
        freeze_logo: bool = False,
        freeze_cnn: bool = False,
        map_location: str = "cpu",
    ) -> "LogoHybridForSequenceClassification":
        """Load Stage-1 MLM encoder weights into the LOGO branch; CNN branch starts fresh."""
        model = cls(
            logo_config=logo_config,
            vocab_size=vocab_size,
            num_labels=num_labels,
            pad_id=pad_id,
            cnn_config=cnn_config,
            fusion_head=fusion_head,
            dropout_prob=dropout_prob,
            freeze_logo=freeze_logo,
            freeze_cnn=freeze_cnn,
        )
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        sd = state.get("model_state_dict", state)
        enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, _ = model.logo_encoder.load_state_dict(enc, strict=False)
        unloaded = [k for k in missing if not k.startswith("conv.")]
        if unloaded:
            raise RuntimeError(f"encoder weights missing from checkpoint: {unloaded}")
        return model

    def _pool_logo(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if self.freeze_logo:
            with torch.no_grad():
                h = self.logo_encoder(input_ids, attention_mask)
        else:
            h = self.logo_encoder(input_ids, attention_mask)
        cls_vec = h[:, 0]
        if attention_mask is not None:
            mask = attention_mask.to(dtype=h.dtype).unsqueeze(-1)
            mean_vec = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            max_vec = h.masked_fill(
                attention_mask.unsqueeze(-1) == 0, float("-inf")
            ).max(dim=1).values
        else:
            mean_vec = h.mean(dim=1)
            max_vec = h.max(dim=1).values
        return self.logo_norm(torch.cat([cls_vec, mean_vec, max_vec], dim=-1))

    def _pool_cnn(
        self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        ctx = torch.no_grad() if self.freeze_cnn else torch.enable_grad()
        with ctx:
            x = self.cnn_embedding(input_ids)
            if attention_mask is not None:
                x = x * attention_mask.unsqueeze(-1).to(x.dtype)
            x = x.transpose(1, 2)
            mask_3d = None if attention_mask is None else (attention_mask[:, None, :] == 0)
            pooled_branches = []
            for conv, norm in zip(self.cnn_convs, self.cnn_norms):
                h = F.gelu(norm(conv(x)))[:, :, : input_ids.size(1)]
                if mask_3d is not None:
                    h = h.masked_fill(mask_3d, float("-inf"))
                pooled_branches.append(h.max(dim=-1).values)
            feat = torch.cat(pooled_branches, dim=-1)
        return self.cnn_norm(feat)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        logo_feat = self._pool_logo(input_ids, attention_mask)
        cnn_feat = self._pool_cnn(input_ids, attention_mask)
        fused = self.dropout(torch.cat([logo_feat, cnn_feat], dim=-1))
        if self.fusion_proj is not None:
            fused = F.gelu(self.fusion_proj(fused))
        logits = self.classifier(fused)
        out = {"logits": logits}
        if labels is not None:
            if self.num_labels == 1:
                out["loss"] = F.binary_cross_entropy_with_logits(
                    logits.squeeze(-1), labels.float()
                )
            else:
                out["loss"] = F.cross_entropy(logits, labels.long())
        return out
