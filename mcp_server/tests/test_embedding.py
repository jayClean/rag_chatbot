from mcp_server.embedding import get_embedder
from mcp_server.config import settings


def test_embed_returns_vector_of_configured_dimension():
    embedder = get_embedder()
    vector = embedder.embed("hello world")
    assert len(vector) == settings.embedding_dim
    assert all(isinstance(x, float) for x in vector)


def test_embed_is_deterministic():
    embedder = get_embedder()
    v1 = embedder.embed("the quick brown fox")
    v2 = embedder.embed("the quick brown fox")
    assert v1 == v2


def test_embed_batch_matches_individual_embeds():
    embedder = get_embedder()
    texts = ["first chunk", "second chunk"]
    batch = embedder.embed_batch(texts)
    assert len(batch) == 2
    assert batch[0] == embedder.embed("first chunk")


def test_tokenizer_is_exposed():
    embedder = get_embedder()
    ids = embedder.tokenizer.encode("hello world")
    assert isinstance(ids, list)
    assert len(ids) > 0
