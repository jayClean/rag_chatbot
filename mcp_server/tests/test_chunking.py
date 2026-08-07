from mcp_server.chunking import split_text


class FakeTokenizer:
    """Whitespace-based fake tokenizer so chunking tests don't need to load a real model."""

    def encode(self, text: str) -> list[int]:
        return text.split()

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def _words(n: int) -> str:
    return " ".join(f"word{i}" for i in range(n))


def test_short_text_returns_single_chunk():
    tok = FakeTokenizer()
    chunks = split_text(_words(10), tokenizer=tok)
    assert len(chunks) == 1


def test_long_text_splits_into_multiple_chunks():
    tok = FakeTokenizer()
    chunks = split_text(_words(1000), tokenizer=tok)
    assert len(chunks) > 1


def test_chunks_are_non_empty_and_stripped():
    tok = FakeTokenizer()
    chunks = split_text(_words(500), tokenizer=tok)
    assert all(c == c.strip() and len(c) > 0 for c in chunks)


def test_empty_text_returns_no_chunks():
    tok = FakeTokenizer()
    assert split_text("", tokenizer=tok) == []
