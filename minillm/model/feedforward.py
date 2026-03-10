import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config import MiniLLMConfig


class FeedForward(nn.Module):
    """Two-layer MLP with GELU activation (the "FFN" in each transformer block)."""

    def __init__(self, config: MiniLLMConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))
