import torch

from minillm.model.feedforward import FeedForward


class TestFeedForward:
    def test_output_shape(self, config, device):
        ffn = FeedForward(config).to(device)
        x = torch.randn(2, config.context_length, config.d_model, device=device)
        out = ffn(x)
        assert out.shape == x.shape

    def test_deterministic_in_eval(self, config):
        ffn = FeedForward(config).eval()
        x = torch.randn(1, 8, config.d_model)
        out1 = ffn(x)
        out2 = ffn(x)
        torch.testing.assert_close(out1, out2)
