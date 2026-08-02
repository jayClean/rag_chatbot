from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings
from .embedding import get_embedder


def split_text(text: str, tokenizer=None) -> list[str]:
    if not text or not text.strip():
        return []
    tok = tokenizer if tokenizer is not None else get_embedder().tokenizer

    # Create a length function that uses the tokenizer
    def length_function(s: str) -> int:
        try:
            # Try to exclude special tokens for real HuggingFace tokenizers
            tokens = tok.encode(s, add_special_tokens=False)
        except TypeError:
            # Fall back for test doubles that don't support add_special_tokens kwarg
            tokens = tok.encode(s)
        return len(tokens)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        length_function=length_function,
    )
    chunks = splitter.split_text(text)
    return [c.strip() for c in chunks if c.strip()]
