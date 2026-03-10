import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config import MiniLLMConfig


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention with a causal mask.

    Instead of using nn.MultiheadAttention, we implement the full
    Q/K/V projection and scaled dot-product attention by hand so
    every operation is transparent.
    """

    def __init__(self, config: MiniLLMConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0

        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads

        # Combined QKV projection (more efficient than three separate ones)
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: upper-triangular = -inf so future tokens get zero attention
        mask = torch.triu(torch.ones(config.context_length, config.context_length), diagonal=1)
        self.register_buffer("causal_mask", mask.bool())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, seq_len, d_model

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, C)

        # Reshape into (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention:  softmax(Q K^T / sqrt(d_k)) V
        scale = math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, n_heads, T, T)

        # Apply causal mask (prevent attending to future positions)
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # Weighted sum of values
        out = attn @ v  # (B, n_heads, T, head_dim)

        # Concatenate heads and project back
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))
