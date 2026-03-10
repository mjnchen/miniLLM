"""
Training script for miniLLM.

Supports incremental training with checkpoint resumption:
    python scripts/train.py                                     # train from scratch (full run)
    python scripts/train.py --max-steps 500                     # train 500 steps then stop
    python scripts/train.py --resume checkpoints/step_000500.pt # resume from step 500
    python scripts/train.py --resume checkpoints/step_000500.pt --max-steps 2000  # resume, train to step 2000
"""

import argparse
import sys
from pathlib import Path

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


def train(config: MiniLLMConfig, resume_path: str | None = None, max_steps: int | None = None):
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

    start_step = 0
    best_val_loss = float("inf")

    if resume_path is not None:
        print(f"\nResuming from {resume_path}...")
        checkpoint = torch.load(resume_path, weights_only=False, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = checkpoint["step"]
        best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("loss", float("inf")))
        print(f"Resumed at step {start_step} (loss={checkpoint['loss']:.4f})")

    total_steps = max_steps if max_steps is not None else config.max_steps
    if start_step >= total_steps:
        print(f"Already at step {start_step} >= max_steps {total_steps}. Nothing to do.")
        return

    print(f"\nTraining from step {start_step + 1} to {total_steps}")
    print(f"  Eval every {config.eval_interval} steps")
    print(f"  Checkpoint every {config.checkpoint_interval} steps")
    print()

    train_loader, val_loader = create_dataloaders(config)
    train_iter = iter(train_loader)

    model.train()
    steps_to_run = total_steps - start_step

    pbar = tqdm(range(start_step + 1, total_steps + 1), desc="Training", total=steps_to_run)
    for step in pbar:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        lr = get_lr(step, config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        if step % config.log_interval == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

        if step % config.eval_interval == 0:
            val_loss = estimate_loss(model, val_loader, config)
            ppl = compute_perplexity(val_loss)
            print(f"\n[Step {step}] val_loss={val_loss:.4f}  perplexity={ppl:.2f}")

            sample = generate(
                model, tokenizer, "Once upon a time",
                max_new_tokens=100, temperature=0.8,
            )
            print(f"Sample: {sample}\n")
            model.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, step, val_loss, config,
                                best_val_loss=best_val_loss)

        if step % config.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, step, loss.item(), config,
                            best_val_loss=best_val_loss)

    save_checkpoint(model, optimizer, total_steps, loss.item(), config,
                    best_val_loss=best_val_loss)
    print(f"\nTraining complete! Trained steps {start_step + 1} to {total_steps}.")
    print(f"Best validation loss: {best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train miniLLM")
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Stop training at this step (default: config.max_steps = 10000)",
    )
    args = parser.parse_args()

    config = MiniLLMConfig()
    train(config, resume_path=args.resume, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
