import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

from minillm.config import MiniLLMConfig
from minillm.tokenizer import Tokenizer


class TinyStoriesDataset(Dataset):
    """
    Loads TinyStories, tokenizes the full split, concatenates all tokens into
    one flat tensor, then serves random (context_length)-sized windows.

    Input:  tokens[i : i + context_length]
    Target: tokens[i + 1 : i + context_length + 1]   (shifted by 1)
    """

    def __init__(self, split: str, config: MiniLLMConfig, tokenizer: Tokenizer):
        super().__init__()
        self.context_length = config.context_length

        print(f"Loading {split} split of {config.dataset_name}...")
        ds = load_dataset(config.dataset_name, split=split)

        print(f"Tokenizing {len(ds)} examples...")
        all_tokens: list[int] = []
        for example in ds:
            all_tokens.extend(tokenizer.encode(example["text"]))

        self.data = torch.tensor(all_tokens, dtype=torch.long)
        print(f"Total tokens ({split}): {len(self.data):,}")

    def __len__(self) -> int:
        return len(self.data) - self.context_length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.context_length + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def create_dataloaders(
    config: MiniLLMConfig,
    tokenizer: Tokenizer,
) -> tuple[DataLoader, DataLoader]:
    train_ds = TinyStoriesDataset("train", config, tokenizer)
    val_ds = TinyStoriesDataset("validation", config, tokenizer)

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
