import torch

from minillm.model.attention import MultiHeadSelfAttention


class TestMultiHeadSelfAttention:
    def test_output_shape(self, config, device):
        attn = MultiHeadSelfAttention(config).to(device)
        x = torch.randn(2, config.context_length, config.d_model, device=device)
        out = attn(x)
        assert out.shape == x.shape

    def test_causal_masking(self, config):
        """First token's output should not change when later tokens change."""
        config.dropout = 0.0
        attn = MultiHeadSelfAttention(config).eval()

        x1 = torch.randn(1, config.context_length, config.d_model)
        x2 = x1.clone()
        x2[:, 1:, :] = torch.randn_like(x2[:, 1:, :])

        out1 = attn(x1)
        out2 = attn(x2)

        torch.testing.assert_close(out1[:, 0, :], out2[:, 0, :])

    def test_shorter_sequence(self, config, device):
        """Should handle sequences shorter than context_length."""
        attn = MultiHeadSelfAttention(config).to(device)
        short_len = config.context_length // 2
        x = torch.randn(2, short_len, config.d_model, device=device)
        out = attn(x)
        assert out.shape == (2, short_len, config.d_model)
