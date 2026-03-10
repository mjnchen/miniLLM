import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config import MiniLLMConfig
from minillm.model.block import TransformerBlock


class MiniLLM(nn.Module):
    """
    GPT-style decoder-only transformer.

    Components:
        1. Token embedding table
        2. Learned positional embedding table
        3. Stack of N transformer blocks
        4. Final LayerNorm
        5. Linear head projecting to vocab logits
    """

    def __init__(self, config: MiniLLMConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share token embedding weights with the output head
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # Scaled init for residual projections (GPT-2 convention)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx:     (B, T) token indices
            targets: (B, T) target token indices (shifted by 1 externally)

        Returns:
            logits:  (B, T, vocab_size)
            loss:    scalar cross-entropy loss, or None if targets not provided
        """
        B, T = idx.shape
        assert T <= self.config.context_length, (
            f"Sequence length {T} exceeds context_length {self.config.context_length}"
        )

        positions = torch.arange(T, device=idx.device)  # (T,)
        x = self.drop(self.token_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
