"""
Data preparation pipeline -- run this before training.

Step 1 (--download):  Download TinyStories to data/raw/ as JSONL files
Step 2 (--tokenize):  Tokenize raw data and save to data/tokenized/ as .pt files
Step 3 (no flags):    Run both steps

Usage:
    python scripts/prepare_data.py              # full pipeline
    python scripts/prepare_data.py --download   # download only
    python scripts/prepare_data.py --tokenize   # tokenize only (requires download first)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from datasets import load_dataset

from minillm.config import MiniLLMConfig
from minillm.tokenizer import Tokenizer

RAW_DIR = Path("data/raw")
TOKENIZED_DIR = Path("data/tokenized")


def download(config: MiniLLMConfig):
    """Download TinyStories and save as human-readable JSONL files."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation"):
        out_path = RAW_DIR / f"{split}.jsonl"
        if out_path.exists():
            n_lines = sum(1 for _ in open(out_path))
            print(f"[download] {out_path} already exists ({n_lines:,} examples), skipping")
            continue

        print(f"[download] Downloading {split} split of {config.dataset_name}...")
        ds = load_dataset(config.dataset_name, split=split)

        print(f"[download] Saving {len(ds):,} examples to {out_path}...")
        with open(out_path, "w") as f:
            for example in ds:
                f.write(json.dumps(example) + "\n")

        print(f"[download] Done: {out_path} ({len(ds):,} examples)")

    print()
    print("Raw data saved to data/raw/. You can inspect the stories with:")
    print("  head -5 data/raw/train.jsonl | python -m json.tool")
    print()


def tokenize(config: MiniLLMConfig):
    """Tokenize raw JSONL files and save as .pt tensors."""
    TOKENIZED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(config.vocab_size)

    for split in ("train", "validation"):
        raw_path = RAW_DIR / f"{split}.jsonl"
        out_path = TOKENIZED_DIR / f"{split}.pt"

        if out_path.exists():
            data = torch.load(out_path, weights_only=True)
            print(f"[tokenize] {out_path} already exists ({len(data):,} tokens), skipping")
            continue

        if not raw_path.exists():
            print(f"[tokenize] ERROR: {raw_path} not found. Run with --download first.")
            sys.exit(1)

        print(f"[tokenize] Tokenizing {raw_path}...")
        all_tokens: list[int] = []
        n_examples = 0

        with open(raw_path) as f:
            for line in f:
                example = json.loads(line)
                all_tokens.extend(tokenizer.encode(example["text"]))
                n_examples += 1
                if n_examples % 200_000 == 0:
                    print(f"  ...processed {n_examples:,} examples ({len(all_tokens):,} tokens)")

        data = torch.tensor(all_tokens, dtype=torch.long)
        torch.save(data, out_path)
        print(f"[tokenize] Done: {out_path} ({len(data):,} tokens from {n_examples:,} examples)")

    # Print token stats
    print()
    print("Tokenized data saved to data/tokenized/. Stats:")
    for split in ("train", "validation"):
        path = TOKENIZED_DIR / f"{split}.pt"
        if path.exists():
            data = torch.load(path, weights_only=True)
            print(f"  {split}: {len(data):,} tokens ({path.stat().st_size / 1e6:.1f} MB on disk)")

    print()
    print("You can inspect the tokenized data in Python:")
    print("  import torch")
    print("  from minillm.tokenizer import Tokenizer")
    print("  data = torch.load('data/tokenized/train.pt', weights_only=True)")
    print("  tok = Tokenizer(10_000)")
    print("  print(tok.decode(data[:100].tolist()))  # first 100 tokens")
    print()


def main():
    parser = argparse.ArgumentParser(description="Prepare data for miniLLM training")
    parser.add_argument("--download", action="store_true", help="Download raw data only")
    parser.add_argument("--tokenize", action="store_true", help="Tokenize raw data only")
    args = parser.parse_args()

    config = MiniLLMConfig()

    run_both = not args.download and not args.tokenize

    if args.download or run_both:
        download(config)
    if args.tokenize or run_both:
        tokenize(config)


if __name__ == "__main__":
    main()
