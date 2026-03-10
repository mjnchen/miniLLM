from dataclasses import dataclass


@dataclass
class MiniLLMConfig:
    # Model architecture
    vocab_size: int = 10_000
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1536  # 4 * d_model
    context_length: int = 256
    dropout: float = 0.1

    # Training
    batch_size: int = 64
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    max_steps: int = 10_000
    warmup_steps: int = 500
    grad_clip: float = 1.0

    # Logging & checkpoints
    eval_interval: int = 500
    eval_steps: int = 50
    log_interval: int = 10
    checkpoint_interval: int = 2000
    checkpoint_dir: str = "checkpoints"

    # Data
    dataset_name: str = "roneneldan/TinyStories"
    num_workers: int = 4

    # Device
    device: str = "auto"  # "auto", "cuda", "mps", "cpu"

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
