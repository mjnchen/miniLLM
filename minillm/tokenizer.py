import tiktoken


class Tokenizer:
    """Thin wrapper around tiktoken's BPE tokenizer, restricted to a smaller vocab."""

    def __init__(self, max_vocab_size: int = 10_000):
        self._base = tiktoken.get_encoding("gpt2")
        self.max_vocab_size = max_vocab_size

    @property
    def vocab_size(self) -> int:
        return self.max_vocab_size

    def encode(self, text: str) -> list[int]:
        tokens = self._base.encode(text, allowed_special=set())
        return [t % self.max_vocab_size for t in tokens]

    def decode(self, tokens: list[int]) -> str:
        return self._base.decode(tokens)


if __name__ == "__main__":
    tok = Tokenizer()
    sample = "Once upon a time, there was a little cat."
    ids = tok.encode(sample)
    print(f"Text:   {sample}")
    print(f"Tokens: {ids}")
    print(f"Decoded: {tok.decode(ids)}")
    print(f"Vocab size: {tok.vocab_size}")
