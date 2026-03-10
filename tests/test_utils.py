import math

from minillm.config import MiniLLMConfig
from minillm.utils import get_lr, compute_perplexity


class TestLRSchedule:
    def test_starts_at_zero(self):
        config = MiniLLMConfig()
        assert get_lr(0, config) == 0.0

    def test_reaches_peak_at_warmup(self):
        config = MiniLLMConfig()
        lr = get_lr(config.warmup_steps, config)
        assert abs(lr - config.learning_rate) < 1e-7

    def test_decays_to_min_lr(self):
        config = MiniLLMConfig()
        lr = get_lr(config.max_steps, config)
        assert abs(lr - config.min_lr) < 1e-7

    def test_monotonic_during_warmup(self):
        config = MiniLLMConfig()
        lrs = [get_lr(s, config) for s in range(0, config.warmup_steps + 1)]
        for i in range(1, len(lrs)):
            assert lrs[i] >= lrs[i - 1]

    def test_monotonic_during_decay(self):
        config = MiniLLMConfig()
        lrs = [get_lr(s, config) for s in range(config.warmup_steps, config.max_steps + 1)]
        for i in range(1, len(lrs)):
            assert lrs[i] <= lrs[i - 1]


class TestPerplexity:
    def test_perplexity_of_zero_loss(self):
        assert compute_perplexity(0.0) == 1.0

    def test_perplexity_increases_with_loss(self):
        assert compute_perplexity(2.0) > compute_perplexity(1.0)

    def test_known_value(self):
        assert abs(compute_perplexity(1.0) - math.e) < 1e-6
