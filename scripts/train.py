import sys
from pathlib import Path

# Allow running as `python scripts/train.py` from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from tqdm import tqdm

from minillm.config import MiniLLMConfig
from minillm.dataset import create_dataloaders
from minillm.generate import generate
from minillm.model import MiniLLM
from minillm.tokenizer import Tokenizer
from minillm.utils import (
    compute_perplexity,
    estimate_loss,
    get_lr,
    save_checkpoint,
)


def train(config: MiniLLMConfig | None = None):
    if config is None:
        config = MiniLLMConfig()

    device = config.resolve_device()
    print(f"Device: {device}")

    tokenizer = Tokenizer(config.vocab_size)
    model = MiniLLM(config).to(device)
    print(f"Model: {model.count_parameters() / 1e6:.2f}M parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    train_loader, val_loader = create_dataloaders(config, tokenizer)
    train_iter = iter(train_loader)

    model.train()
    best_val_loss = float("inf")

    pbar = tqdm(range(1, config.max_steps + 1), desc="Training")
    for step in pbar:
        # Get next batch (cycle through data)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # Update learning rate
        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Forward + backward
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        # Logging
        if step % config.log_interval == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        # Evaluation
        if step % config.eval_interval == 0:
            val_loss = estimate_loss(model, val_loader, config)
            ppl = compute_perplexity(val_loss)
            print(f"\n[Step {step}] val_loss={val_loss:.4f}  perplexity={ppl:.2f}")

            # Generate a sample
            sample = generate(
                model, tokenizer, "Once upon a time",
                max_new_tokens=100, temperature=0.8,
            )
            print(f"Sample: {sample}\n")
            model.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, step, val_loss, config)

        # Periodic checkpoint
        if step % config.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, step, loss.item(), config)

    # Final checkpoint
    save_checkpoint(model, optimizer, config.max_steps, loss.item(), config)
    print("Training complete!")


if __name__ == "__main__":
    train()
