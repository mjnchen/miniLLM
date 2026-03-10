"""
Quick sanity check that verifies the full stack works without downloading any data.
Run this after setup to catch import errors, shape mismatches, or device issues
before committing to a multi-hour training run.

Usage:
    python scripts/smoke_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from minillm.config import MiniLLMConfig
from minillm.model import MiniLLM
from minillm.tokenizer import Tokenizer
from minillm.generate import generate
from minillm.utils import get_lr


def main():
    print("=" * 60)
    print("miniLLM smoke test")
    print("=" * 60)

    # 1. Config
    config = MiniLLMConfig()
    device = config.resolve_device()
    print(f"\n[1/6] Config loaded. Device: {device}")

    # 2. Tokenizer
    tok = Tokenizer(config.vocab_size)
    text = "Once upon a time, there was a little cat."
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert len(ids) > 0, "Tokenizer produced empty output"
    print(f"[2/6] Tokenizer OK. '{text}' -> {len(ids)} tokens")

    # 3. Model construction
    model = MiniLLM(config).to(device)
    n_params = model.count_parameters()
    print(f"[3/6] Model built. {n_params / 1e6:.2f}M parameters")

    # 4. Forward pass with dummy data
    batch_size = 4
    seq_len = config.context_length
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    logits, loss = model(x, y)
    assert logits.shape == (batch_size, seq_len, config.vocab_size), (
        f"Unexpected logits shape: {logits.shape}"
    )
    assert loss is not None and loss.item() > 0, "Loss should be positive"
    print(f"[4/6] Forward pass OK. Logits: {logits.shape}, Loss: {loss.item():.4f}")

    # 5. Backward pass
    loss.backward()
    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0, "No gradients computed"
    print(f"[5/6] Backward pass OK. {len(grad_norms)} parameter tensors have gradients")

    # 6. Generation (short, just to verify the loop works)
    model.zero_grad()
    output = generate(model, tok, "Once upon a", max_new_tokens=10, temperature=1.0)
    assert len(output) > len("Once upon a"), "Generation produced no new tokens"
    print(f"[6/6] Generation OK. Output: '{output}'")

    # LR schedule spot check
    assert get_lr(0, config) == 0.0, "LR at step 0 should be 0 (warmup)"
    assert abs(get_lr(config.warmup_steps, config) - config.learning_rate) < 1e-7
    assert abs(get_lr(config.max_steps, config) - config.min_lr) < 1e-7

    print("\n" + "=" * 60)
    print("All checks passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
