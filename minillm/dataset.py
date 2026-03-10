from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from minillm.config import MiniLLMConfig

TOKENIZED_DIR = Path("data/tokenized")


class TokenizedDataset(Dataset):
    """
    Loads pre-tokenized data from a .pt file and serves sliding-window
    (context_length)-sized chunks.

    Input:  tokens[i : i + context_length]
    Target: tokens[i + 1 : i + context_length + 1]   (shifted by 1)
    """

    def __init__(self, split: str, config: MiniLLMConfig):
        super().__init__()
        self.context_length = config.context_length

        path = TOKENIZED_DIR / f"{split}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run 'python scripts/prepare_data.py' first."
            )

        print(f"Loading pre-tokenized {split} data from {path}...")
        self.data = torch.load(path, weights_only=True)
        print(f"  {len(self.data):,} tokens loaded")

    def __len__(self) -> int:
        return len(self.data) - self.context_length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.context_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def create_dataloaders(config: MiniLLMConfig) -> tuple[DataLoader, DataLoader]:
    train_ds = TokenizedDataset("train", config)
    val_ds = TokenizedDataset("validation", config)

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return train_loader, val_loader
