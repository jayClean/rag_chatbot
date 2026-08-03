import base64
import logging
import uuid

from .chunking import split_text
from .config import settings
from .embedding import get_embedder
from .pdf_loader import extract_pdf_pages
from .qdrant_store import QdrantStore
from .web_loader import fetch_page_text

logger = logging.getLogger(__name__)

_store: QdrantStore | None = None


def get_store() -> QdrantStore:
    global _store
    if _store is None:
        _store = QdrantStore()
        _store.ensure_collection(get_embedder().dimension)
    return _store


def search_docs_impl(
    query: str,
    top_k: int = 5,
    source_type: str | None = None,
    source: str | None = None,
) -> dict:
    """Search ingested documents for chunks relevant to a query."""
    logger.info(
        "search_docs started",
        extra={"tool": "search_docs", "top_k": top_k, "query_length": len(query or "")},
    )
    logger.debug("search_docs query", extra={"tool": "search_docs", "query": query})
    try:
        if not query or len(query) > 2000:
            raise ValueError("query must be 1-2000 characters")
        top_k = max(1, min(top_k, 20))
        vector = get_embedder().embed(query)
        results = get_store().search(vector, top_k=top_k, source_type=source_type, source=source)
    except Exception:
        logger.exception("search_docs failed", extra={"tool": "search_docs"})
        raise
    logger.info(
        "search_docs completed",
        extra={"tool": "search_docs", "result_count": len(results)},
    )
    return {"results": results}


def ingest_pdf_impl(filename: str, file_content_base64: str) -> dict:
    """Ingest a PDF document (base64-encoded file content) into the vector store."""
    try:
        raw = base64.b64decode(file_content_base64)
        logger.info(
            "ingest_pdf started",
            extra={"tool": "ingest_pdf", "pdf_filename": filename, "size_bytes": len(raw)},
        )
        max_bytes = settings.max_pdf_size_mb * 1024 * 1024
        if len(raw) > max_bytes:
            raise ValueError(f"PDF exceeds max size of {settings.max_pdf_size_mb}MB")

        pages = extract_pdf_pages(raw)
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, filename))

        all_chunks: list[str] = []
        page_numbers: list[int | None] = []
        for page_num, page_text in enumerate(pages, start=1):
            for chunk in split_text(page_text):
                all_chunks.append(chunk)
                page_numbers.append(page_num)

        if not all_chunks:
            logger.info(
                "ingest_pdf completed",
                extra={"tool": "ingest_pdf", "doc_id": doc_id, "chunks_ingested": 0},
            )
            return {"doc_id": doc_id, "chunks_ingested": 0, "status": "ok"}

        embeddings = get_embedder().embed_batch(all_chunks)
        count = get_store().upsert_chunks(doc_id, filename, "pdf", all_chunks, embeddings, page_numbers)
    except Exception:
        logger.exception("ingest_pdf failed", extra={"tool": "ingest_pdf", "pdf_filename": filename})
        raise
    logger.info(
        "ingest_pdf completed",
        extra={"tool": "ingest_pdf", "doc_id": doc_id, "chunks_ingested": count},
    )
    return {"doc_id": doc_id, "chunks_ingested": count, "status": "ok"}


def ingest_website_impl(url: str) -> dict:
    """Ingest a webpage's visible text content into the vector store."""
    logger.info("ingest_website started", extra={"tool": "ingest_website", "url": url})
    try:
        text = fetch_page_text(url)
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, url))
        chunks = split_text(text)

        if not chunks:
            logger.info(
                "ingest_website completed",
                extra={"tool": "ingest_website", "doc_id": doc_id, "chunks_ingested": 0},
            )
            return {"doc_id": doc_id, "chunks_ingested": 0, "status": "ok"}

        embeddings = get_embedder().embed_batch(chunks)
        count = get_store().upsert_chunks(doc_id, url, "website", chunks, embeddings)
    except Exception:
        logger.exception("ingest_website failed", extra={"tool": "ingest_website", "url": url})
        raise
    logger.info(
        "ingest_website completed",
        extra={"tool": "ingest_website", "doc_id": doc_id, "chunks_ingested": count},
    )
    return {"doc_id": doc_id, "chunks_ingested": count, "status": "ok"}


def delete_document_impl(doc_id: str) -> dict:
    """Delete all chunks belonging to a previously ingested document."""
    logger.info("delete_document started", extra={"tool": "delete_document", "doc_id": doc_id})
    try:
        deleted = get_store().delete_document(doc_id)
    except Exception:
        logger.exception("delete_document failed", extra={"tool": "delete_document", "doc_id": doc_id})
        raise
    logger.info(
        "delete_document completed",
        extra={"tool": "delete_document", "doc_id": doc_id, "deleted_chunks": deleted},
    )
    return {"deleted_chunks": deleted, "status": "ok"}


def get_status_impl() -> dict:
    """Report vector store status: chunk count, collection name, embedding model."""
    logger.info("get_status started", extra={"tool": "get_status"})
    try:
        status = get_store().status()
        status["embedding_model"] = settings.embedding_model_name
    except Exception:
        logger.exception("get_status failed", extra={"tool": "get_status"})
        raise
    logger.info(
        "get_status completed",
        extra={"tool": "get_status", "vector_count": status.get("vector_count")},
    )
    return status
