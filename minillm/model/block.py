import torch
import torch.nn as nn

from minillm.config import MiniLLMConfig
from minillm.model.attention import MultiHeadSelfAttention
from minillm.model.feedforward import FeedForward


class TransformerBlock(nn.Module):
    """
    Pre-norm transformer block:
        x -> LayerNorm -> Attention -> + residual
          -> LayerNorm -> FFN        -> + residual
    """

    def __init__(self, config: MiniLLMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
