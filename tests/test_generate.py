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
        model = MiniLLM(config).eval()
        tok = Tokenizer(config.vocab_size)
        prompt = "A"
        prompt_tokens = len(tok.encode(prompt))
        max_new = 5
        output = generate(model, tok, prompt, max_new_tokens=max_new, temperature=1.0)
        output_tokens = len(tok.encode(output))
        assert output_tokens == prompt_tokens + max_new
