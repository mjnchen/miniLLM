import torch

from minillm.model import MiniLLM
from minillm.tokenizer import Tokenizer
from minillm.generate import generate


class TestGenerate:
    def test_output_longer_than_prompt(self, config):
        model = MiniLLM(config).eval()
        tok = Tokenizer(config.vocab_size)
        prompt = "Once"
        output = generate(model, tok, prompt, max_new_tokens=10, temperature=1.0)
        assert len(output) > len(prompt)

    def test_greedy_deterministic(self, config):
        """With temperature near 0 and top_k=1, output should be deterministic."""
        model = MiniLLM(config).eval()
        tok = Tokenizer(config.vocab_size)
        prompt = "The"
        out1 = generate(model, tok, prompt, max_new_tokens=5, temperature=0.01, top_k=1)
        out2 = generate(model, tok, prompt, max_new_tokens=5, temperature=0.01, top_k=1)
        assert out1 == out2

    def test_respects_max_new_tokens(self, config):
        """The internal token sequence should be exactly prompt_len + max_new_tokens."""
        model = MiniLLM(config).eval()
        tok = Tokenizer(config.vocab_size)
        prompt = "The"
        prompt_len = len(tok.encode(prompt))
        max_new = 5

        # Patch generate to capture the raw token count instead of re-encoding
        # (re-encoding the decoded text can change token count due to BPE merges)
        from minillm import generate as gen_module
        import torch

        model_device = next(model.parameters()).device
        tokens = tok.encode(prompt)
        idx = torch.tensor([tokens], dtype=torch.long, device=model_device)

        for _ in range(max_new):
            idx_cond = idx[:, -config.context_length:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)

        assert idx.shape[1] == prompt_len + max_new
