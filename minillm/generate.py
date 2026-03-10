import torch
import torch.nn.functional as F

from minillm.model import MiniLLM
from minillm.tokenizer import Tokenizer


@torch.no_grad()
def generate(
    model: MiniLLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
) -> str:
    """
    Autoregressive text generation with temperature, top-k, and top-p (nucleus) sampling.

    Algorithm:
        1. Encode prompt to token ids
        2. For each new token:
           a. Forward pass to get logits for the last position
           b. Apply temperature scaling
           c. Apply top-k filtering (zero out everything outside top-k)
           d. Apply top-p / nucleus filtering (keep smallest set summing to >= p)
           e. Sample from the resulting distribution
           f. Append to sequence
        3. Decode token ids back to text
    """
    model.eval()
    device = next(model.parameters()).device
    context_length = model.config.context_length

    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        # Crop to context window if sequence too long
        idx_cond = idx[:, -context_length:]

        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # last position only: (1, vocab_size)

        # Temperature scaling
        logits = logits / temperature

        # Top-k: keep only the top-k logits, set rest to -inf
        if top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            threshold = torch.topk(logits, top_k_val).values[:, -1:]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        # Top-p (nucleus): keep smallest set of tokens whose cumulative prob >= top_p
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(probs, dim=-1)

            # Remove tokens with cumulative probability above top_p
            remove_mask = cumulative_probs - probs > top_p
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))

            # Scatter back to original ordering
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
        idx = torch.cat([idx, next_token], dim=1)

    return tokenizer.decode(idx[0].tolist())
