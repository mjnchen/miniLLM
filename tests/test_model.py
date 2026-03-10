import torch

from minillm.model import MiniLLM


class TestMiniLLM:
    def test_forward_logits_shape(self, config, device):
        model = MiniLLM(config).to(device)
        x = torch.randint(0, config.vocab_size, (2, config.context_length), device=device)
        logits, loss = model(x)
        assert logits.shape == (2, config.context_length, config.vocab_size)
        assert loss is None

    def test_forward_with_targets(self, config, device):
        model = MiniLLM(config).to(device)
        x = torch.randint(0, config.vocab_size, (2, config.context_length), device=device)
        y = torch.randint(0, config.vocab_size, (2, config.context_length), device=device)
        logits, loss = model(x, y)
        assert loss is not None
        assert loss.item() > 0

    def test_initial_loss_near_expected(self, config, device):
        """At random init, loss should be close to -ln(1/vocab_size) = ln(vocab_size)."""
        import math
        model = MiniLLM(config).to(device)
        x = torch.randint(0, config.vocab_size, (8, config.context_length), device=device)
        _, loss = model(x, x)
        expected = math.log(config.vocab_size)
        assert abs(loss.item() - expected) < 1.5, (
            f"Initial loss {loss.item():.2f} too far from expected {expected:.2f}"
        )

    def test_backward_pass(self, config, device):
        model = MiniLLM(config).to(device)
        x = torch.randint(0, config.vocab_size, (2, config.context_length), device=device)
        _, loss = model(x, x)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_shorter_sequence(self, config, device):
        model = MiniLLM(config).to(device)
        short_len = config.context_length // 2
        x = torch.randint(0, config.vocab_size, (2, short_len), device=device)
        logits, _ = model(x)
        assert logits.shape == (2, short_len, config.vocab_size)

    def test_count_parameters(self, config):
        model = MiniLLM(config)
        count = model.count_parameters()
        assert count > 0
        assert isinstance(count, int)

    def test_weight_tying(self, config):
        """Token embedding and LM head should share the same weight tensor."""
        model = MiniLLM(config)
        assert model.token_emb.weight is model.lm_head.weight
