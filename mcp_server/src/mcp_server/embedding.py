from sentence_transformers import SentenceTransformer

from .config import settings


class Embedder:
    def __init__(self, model_name: str | None = None):
        self._model = SentenceTransformer(model_name or settings.embedding_model_name)

    @property
    def tokenizer(self):
        return self._model.tokenizer

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder
