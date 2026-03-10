from minillm.tokenizer import Tokenizer


class TestTokenizer:
    def test_encode_returns_list_of_ints(self):
        tok = Tokenizer(max_vocab_size=1000)
        ids = tok.encode("Hello world")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)

    def test_ids_within_vocab_range(self):
        tok = Tokenizer(max_vocab_size=500)
        ids = tok.encode("The quick brown fox jumps over the lazy dog.")
        assert all(0 <= i < 500 for i in ids)

    def test_vocab_size_property(self):
        tok = Tokenizer(max_vocab_size=8000)
        assert tok.vocab_size == 8000

    def test_empty_string(self):
        tok = Tokenizer()
        ids = tok.encode("")
        assert ids == []

    def test_decode_produces_string(self):
        tok = Tokenizer()
        ids = tok.encode("Once upon a time")
        text = tok.decode(ids)
        assert isinstance(text, str)
        assert len(text) > 0
