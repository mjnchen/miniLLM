import math
import os
from pathlib import Path

import torch

from minillm.config import MiniLLMConfig
from minillm.model import MiniLLM


def get_lr(step: int, config: MiniLLMConfig) -> float:
    """Cosine decay learning rate with linear warmup."""
    if step < config.warmup_steps:
        return config.learning_rate * (step / config.warmup_steps)

    if step >= config.max_steps:
        return config.min_lr

    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


def save_checkpoint(
    model: MiniLLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
    config: MiniLLMConfig,
    best_val_loss: float = float("inf"),
):
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(config.checkpoint_dir, f"step_{step:06d}.pt")
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "best_val_loss": best_val_loss,
            "config": config,
        },
        path,
    )
    print(f"Checkpoint saved: {path}")


def load_checkpoint(
    path: str,
    model: MiniLLM,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    print(f"Loaded checkpoint from step {checkpoint['step']} (loss={checkpoint['loss']:.4f})")
    return checkpoint["step"]


@torch.no_grad()
def estimate_loss(
    model: MiniLLM,
    val_loader,
    config: MiniLLMConfig,
) -> float:
    """Average loss over a fixed number of validation batches."""
    model.eval()
    device = config.resolve_device()
    total_loss = 0.0
    count = 0

    for i, (x, y) in enumerate(val_loader):
        if i >= config.eval_steps:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        count += 1

    model.train()
    return total_loss / max(count, 1)


def compute_perplexity(avg_loss: float) -> float:
    return math.exp(avg_loss)
