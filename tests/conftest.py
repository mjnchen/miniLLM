import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minillm.config import MiniLLMConfig


@pytest.fixture
def config():
    """A small config for fast tests."""
    return MiniLLMConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        context_length=32,
        dropout=0.0,
        batch_size=2,
    )


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
