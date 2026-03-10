import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/generate.py` from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from minillm.config import MiniLLMConfig
from minillm.generate import generate
from minillm.model import MiniLLM
from minillm.tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with miniLLM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Starting prompt")
    parser.add_argument("--max-tokens", type=int, default=200, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p (nucleus) sampling")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    config = MiniLLMConfig()
    device = config.resolve_device()
    print(f"Using device: {device}")

    tokenizer = Tokenizer(config.vocab_size)
    model = MiniLLM(config).to(device)

    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from step {checkpoint['step']}")

    if args.interactive:
        print("\nInteractive mode. Type a prompt and press Enter. Ctrl+C to exit.\n")
        while True:
            try:
                prompt = input(">>> ")
                if not prompt.strip():
                    continue
                text = generate(
                    model, tokenizer, prompt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                print(text)
                print()
            except KeyboardInterrupt:
                print("\nBye!")
                break
    else:
        text = generate(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(text)


if __name__ == "__main__":
    main()
