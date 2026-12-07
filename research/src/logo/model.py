"""ALBERT-style encoder for genomic sequence, reproducing LOGO.

Design points taken from the reference paper and kept deliberately:

  * Factorised embedding: tokens are embedded at size E=128 and projected to
    H=256. The paper's stated reason is that "hidden layers are meant to learn
    context-dependent representations", so H should exceed E, while the
    embedding table cost stays V x E rather than V x H.
  * Cross-layer parameter sharing (ALBERT). With L=2 the saving is small, but
    it is part of the architecture being reproduced.
  * No Next Sentence Prediction -- "discard Next Sentence Prediction (NSP)".
  * MLM decoder tied to the input embedding.

Parameter-count verification against Supplementary Table S1 is the cheapest
fidelity check available, and `LogoForMaskedLM.parameter_report()` runs it.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LogoConfig, REFERENCE_PARAMETER_COUNTS


class LogoEmbeddings(nn.Module):
    """Token + position + segment embeddings at size E, projected to H."""

    def __init__(self, config: LogoConfig, vocab_size: int, pad_id: int = 0):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            vocab_size, config.embedding_size, padding_idx=pad_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.embedding_size
        )
        self.token_type_embeddings = nn.Embedding(
            config.type_vocab_size, config.embedding_size
        )
        self.layer_norm = nn.LayerNorm(config.embedding_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        # ALBERT's E -> H projection
        self.projection = nn.Linear(config.embedding_size, config.hidden_size)
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).unsqueeze(0),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = input_ids.size(1)
        pos_ids = self.position_ids[:, :seq_len]
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        x = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(pos_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        x = self.dropout(self.layer_norm(x))
        return self.projection(x)


class LogoLayer(nn.Module):
    """One post-LayerNorm transformer encoder block (BERT/ALBERT style)."""

    def __init__(self, config: LogoConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.attn_dropout_p = config.attention_probs_dropout_prob

        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_out = nn.Linear(config.hidden_size, config.hidden_size)
        self.attn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.ffn = nn.Linear(config.hidden_size, config.intermediate_size)
        self.ffn_out = nn.Linear(config.intermediate_size, config.hidden_size)
        self.ffn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        b, t, h = x.shape
        q, k, v = self._shape(self.query(x)), self._shape(self.key(x)), self._shape(self.value(x))

        # attention_mask: (B, T) with 1 = keep, 0 = pad -> additive bias
        bias = None
        if attention_mask is not None:
            bias = torch.zeros(
                b, 1, 1, t, dtype=q.dtype, device=q.device
            ).masked_fill(attention_mask[:, None, None, :] == 0, float("-inf"))

        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
        )
        ctx = ctx.transpose(1, 2).contiguous().view(b, t, h)
        x = self.attn_norm(x + self.dropout(self.attn_out(ctx)))
        y = self.ffn_out(F.gelu(self.ffn(x)))
        return self.ffn_norm(x + self.dropout(y))


class LogoConvModule(nn.Module):
    """Multi-scale 1D convolution over token embeddings, before the Transformer.

    Supplementary Text S2 and S7: "1-dimension convolutional layer is added
    before feeding token embeddings into Transformer. Different kernel sizes
    (2,3,5) of convolution layer with 1 stride are integrated to capture
    multi-scale features." The paper's own ablation (Text S7, LOGO-Conv-1D vs
    LOGO-No-Conv-1D on the GWAS Catalog benchmark) puts it at roughly +3%
    median AUC, which is why it is worth having rather than an optional extra.

    Three design decisions the paper does not fix, recorded here because they
    change the numbers:

    * **Integration.** "Integrated" is read as concatenating the three branches
      and projecting back to H, rather than summing them. Summing would make
      the three kernel widths interchangeable; concatenation keeps them as
      distinct channels, which is what "adds three types of channel
      information, 2-mer, 3-mer, and 5-mer" describes.
    * **Residual, zero-initialised.** The module is inserted between a
      *pretrained* embedding table and a *pretrained* encoder. Dropped in
      cold, a randomly initialised convolution scrambles the representation
      the encoder was trained to read, and fine-tuning spends its budget
      recovering. The projection starts at zero, so at step 0 this module is
      exactly the identity and the arm begins where the no-conv arm begins.
      Every difference it then makes is something it learned, not noise it
      started with. There is deliberately no LayerNorm on the residual: it
      would return layer_norm(x) rather than x and break that property.
    * **Padding.** Length is preserved so the attention mask still lines up.
      An even kernel cannot pad symmetrically, so the extra position goes on
      the left. Padded positions are zeroed before convolution, otherwise a
      kernel straddling the boundary would mix padding into a real token.
    """

    def __init__(self, config: LogoConfig, kernel_sizes: Sequence[int]):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        if not self.kernel_sizes:
            raise ValueError("conv_kernel_sizes must contain at least one kernel size")
        h = config.hidden_size
        self.branches = nn.ModuleList(
            [nn.Conv1d(h, h, kernel_size=k, stride=1) for k in self.kernel_sizes]
        )
        self.projection = nn.Linear(h * len(self.kernel_sizes), h)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def zero_init_projection(self) -> None:
        """Make the module the identity at initialisation.

        Called after LogoEncoder._init_weights, which would otherwise give the
        projection the usual normal(0, 0.02) and defeat the point.
        """
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(
        self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Mask the convolution's input, not the residual: zeroing padded
        # positions in x itself would make this module non-identity at
        # initialisation, which is the one property worth protecting.
        y = x if attention_mask is None else x * attention_mask.unsqueeze(-1).to(x.dtype)

        y = y.transpose(1, 2)                      # (B, H, T) for Conv1d
        outs = []
        for k, conv in zip(self.kernel_sizes, self.branches):
            left = (k - 1) // 2
            outs.append(conv(F.pad(y, (left, k - 1 - left))))
        z = torch.cat(outs, dim=1).transpose(1, 2)  # (B, T, H * branches)
        # No LayerNorm here on purpose. With the projection zero-initialised
        # this returns x exactly; a LayerNorm would return layer_norm(x), and
        # the arm would no longer start where the no-conv arm starts. The
        # transformer block that follows applies its own post-LayerNorm.
        return x + self.dropout(self.projection(F.gelu(z)))


class LogoEncoder(nn.Module):
    """The pretrained body: embeddings + L (optionally shared) layers."""

    def __init__(self, config: LogoConfig, vocab_size: int, pad_id: int = 0):
        super().__init__()
        self.config = config
        self.embeddings = LogoEmbeddings(config, vocab_size, pad_id)
        self.conv = (
            LogoConvModule(config, config.conv_kernel_sizes)
            if config.conv_kernel_sizes
            else None
        )
        if config.share_layer_weights:
            # ALBERT: a single block applied L times.
            self.layer = LogoLayer(config)
            self.layers = None
        else:
            self.layer = None
            self.layers = nn.ModuleList(
                [LogoLayer(config) for _ in range(config.num_hidden_layers)]
            )
        self.apply(self._init_weights)
        if self.conv is not None:
            # After apply(), or the generic Linear init overwrites the zeros
            # that make the module start as the identity.
            self.conv.zero_init_projection()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.embeddings(input_ids, token_type_ids)
        if self.conv is not None:
            x = self.conv(x, attention_mask)
        if self.layers is None:
            for _ in range(self.config.num_hidden_layers):
                x = self.layer(x, attention_mask)
        else:
            for layer in self.layers:
                x = layer(x, attention_mask)
        return x


class LogoForMaskedLM(nn.Module):
    """Stage 1: encoder + masked-LM head. This is what pretraining trains."""

    def __init__(self, config: LogoConfig, vocab_size: int, pad_id: int = 0):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.encoder = LogoEncoder(config, vocab_size, pad_id)
        # Project H -> E before the (tied) decoder, as in BERT/ALBERT.
        self.transform = nn.Linear(config.hidden_size, config.embedding_size)
        self.transform_norm = nn.LayerNorm(
            config.embedding_size, eps=config.layer_norm_eps
        )
        self.decoder_bias = nn.Parameter(torch.zeros(vocab_size))
        if not config.tie_mlm_decoder:
            self.decoder = nn.Linear(config.embedding_size, vocab_size, bias=False)
        else:
            self.decoder = None

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        if self.decoder is None:
            w = self.encoder.embeddings.word_embeddings.weight
            return F.linear(h, w, self.decoder_bias)
        return self.decoder(h) + self.decoder_bias

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        h = self.encoder(input_ids, attention_mask)
        h = self.transform_norm(F.gelu(self.transform(h)))
        logits = self._decode(h)
        out = {"logits": logits}
        if labels is not None:
            # -100 marks unmasked positions, which contribute no loss.
            out["loss"] = F.cross_entropy(
                logits.view(-1, self.vocab_size), labels.view(-1),
                ignore_index=-100,
            )
            with torch.no_grad():
                sel = labels.view(-1) != -100
                if sel.any():
                    pred = logits.view(-1, self.vocab_size)[sel].argmax(-1)
                    out["accuracy"] = (pred == labels.view(-1)[sel]).float().mean()
                else:
                    out["accuracy"] = torch.zeros((), device=logits.device)
        return out

    # -- fidelity check --------------------------------------------------
    def parameter_report(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        ref = REFERENCE_PARAMETER_COUNTS.get(self.config.kmer)
        rep = {
            "kmer": self.config.kmer,
            "total_parameters": total,
            "reference_table_s1": ref,
        }
        if ref:
            rep["difference"] = total - ref
            rep["percent_difference"] = round(100.0 * (total - ref) / ref, 3)
        rep["breakdown"] = {
            "embeddings": sum(p.numel() for p in self.encoder.embeddings.parameters()),
            "encoder_layers": sum(
                p.numel()
                for m in ([self.encoder.layer] if self.encoder.layer is not None
                          else list(self.encoder.layers))
                for p in m.parameters()
            ),
            "mlm_head": (
                self.transform.weight.numel() + self.transform.bias.numel()
                + self.transform_norm.weight.numel() + self.transform_norm.bias.numel()
                + self.decoder_bias.numel()
                + (0 if self.decoder is None else self.decoder.weight.numel())
            ),
        }
        return rep


class LogoForSequenceClassification(nn.Module):
    """Stage 2: the same encoder, initialised from Stage 1, plus a head.

    `freeze_encoder=True` turns this into a frozen feature extractor, which is
    the ablation worth reporting alongside full fine-tuning -- the difference
    between the two is exactly whether gradients reach the encoder.
    """

    def __init__(
        self,
        config: LogoConfig,
        vocab_size: int,
        num_labels: int = 1,
        pad_id: int = 0,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.config = config
        self.num_labels = num_labels
        self.encoder = LogoEncoder(config, vocab_size, pad_id)
        self.dropout = nn.Dropout(max(config.hidden_dropout_prob, 0.1))
        self.pooling = config.pooling
        resolved_head = (
            ("mlp" if self.pooling == "cls_mean_max" else "linear")
            if config.head_type == "auto"
            else config.head_type
        )
        self.head_type = resolved_head
        in_dim = config.hidden_size * 3 if self.pooling == "cls_mean_max" else config.hidden_size
        if resolved_head == "mlp":
            # 2-layer GELU MLP head: in_dim -> H -> GELU -> num_labels
            self.pool_proj = nn.Linear(in_dim, config.hidden_size)
            nn.init.normal_(self.pool_proj.weight, std=0.02)
            nn.init.zeros_(self.pool_proj.bias)
            self.classifier = nn.Linear(config.hidden_size, num_labels)
        else:
            # 1-layer linear head: in_dim -> num_labels
            self.pool_proj = None
            self.classifier = nn.Linear(in_dim, num_labels)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    @classmethod
    def from_pretrained_encoder(
        cls,
        checkpoint_path: str,
        config: LogoConfig,
        vocab_size: int,
        num_labels: int = 1,
        pad_id: int = 0,
        freeze_encoder: bool = False,
        map_location: str = "cpu",
    ) -> "LogoForSequenceClassification":
        """Load Stage 1 weights into a fresh classification model."""
        model = cls(config, vocab_size, num_labels, pad_id, freeze_encoder)
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        sd = state.get("model_state_dict", state)
        enc = {
            k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")
        }
        missing, unexpected = model.encoder.load_state_dict(enc, strict=False)
        # The Conv1D module is a downstream addition (Supplementary Text S2),
        # so a Stage 1 checkpoint never contains it. Those keys are expected to
        # be missing and are freshly initialised -- to the identity, so the
        # pretrained representation reaches the encoder untouched. Every other
        # missing key is still a real error: a silently half-loaded encoder
        # would look like a weak pretraining result rather than a bug.
        unloaded = [k for k in missing if not k.startswith("conv.")]
        if unloaded:
            raise RuntimeError(f"encoder weights missing from checkpoint: {unloaded}")
        return model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        h = self.encoder(input_ids, attention_mask)
        if self.pooling == "cls_mean_max":
            cls_vec = h[:, 0]
            if attention_mask is not None:
                mask = attention_mask.to(dtype=h.dtype).unsqueeze(-1)  # (B, T, 1)
                mean_vec = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                max_vec = h.masked_fill(
                    attention_mask.unsqueeze(-1) == 0, float("-inf")
                ).max(dim=1).values
            else:
                mean_vec = h.mean(dim=1)
                max_vec = h.max(dim=1).values
            rep = torch.cat([cls_vec, mean_vec, max_vec], dim=-1)  # (B, 3H)
        else:
            # [CLS] pooling: "the final hidden vector of the [CLS] token as the
            # aggregated representation for classification tasks".
            rep = h[:, 0]  # (B, H)
        if self.pool_proj is not None:
            pooled = F.gelu(self.pool_proj(self.dropout(rep)))     # (B, H)
        else:
            pooled = self.dropout(rep)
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


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    ps = model.parameters()
    if trainable_only:
        ps = (p for p in ps if p.requires_grad)
    return sum(p.numel() for p in ps)
