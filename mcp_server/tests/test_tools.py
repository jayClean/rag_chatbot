import base64

import pytest
from qdrant_client import QdrantClient

from mcp_server import tools
from mcp_server.qdrant_store import QdrantStore


@pytest.fixture(autouse=True)
def in_memory_store(monkeypatch):
    """Force every test to use a fresh in-memory Qdrant store instead of a real server."""
    client = QdrantClient(location=":memory:")
    store = QdrantStore(client=client)
    monkeypatch.setattr(tools, "_store", None)
    monkeypatch.setattr(tools, "get_store", lambda: _fixed_store(store))
    return store


def _fixed_store(store):
    if store.client.get_collections().collections == []:
        store.ensure_collection(384)
    return store


def _make_pdf_bytes(text: str) -> bytes:
    from io import BytesIO

    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 700, text)
    c.save()
    return buf.getvalue()


def test_ingest_pdf_then_search_docs_finds_it():
    pdf_b64 = base64.b64encode(_make_pdf_bytes("The quarterly revenue grew by twelve percent.")).decode()
    ingest_result = tools.ingest_pdf_impl(filename="q1-report.pdf", file_content_base64=pdf_b64)
    assert ingest_result["status"] == "ok"
    assert ingest_result["chunks_ingested"] >= 1

    search_result = tools.search_docs_impl(query="quarterly revenue growth", top_k=3)
    assert len(search_result["results"]) >= 1
    assert any("revenue" in r["text"].lower() for r in search_result["results"])
    assert search_result["results"][0]["source"] == "q1-report.pdf"
    assert search_result["results"][0]["source_type"] == "pdf"


def test_ingest_pdf_rejects_oversized_file(monkeypatch):
    from mcp_server.config import settings

    monkeypatch.setattr(settings, "max_pdf_size_mb", 0)
    pdf_b64 = base64.b64encode(_make_pdf_bytes("x")).decode()
    with pytest.raises(ValueError):
        tools.ingest_pdf_impl(filename="big.pdf", file_content_base64=pdf_b64)


def test_ingest_website_then_delete_document(monkeypatch):
    monkeypatch.setattr(
        "mcp_server.tools.fetch_page_text",
        lambda url, timeout=15: "This page discusses renewable energy policy in detail.",
    )
    ingest_result = tools.ingest_website_impl(url="https://example.com/energy")
    assert ingest_result["chunks_ingested"] >= 1

    delete_result = tools.delete_document_impl(doc_id=ingest_result["doc_id"])
    assert delete_result["deleted_chunks"] == ingest_result["chunks_ingested"]

    search_result = tools.search_docs_impl(query="renewable energy policy")
    assert search_result["results"] == []


def test_search_docs_rejects_empty_query():
    with pytest.raises(ValueError):
        tools.search_docs_impl(query="")


def test_get_status_reports_collection_name():
    status = tools.get_status_impl()
    assert status["collection_name"] == "documents"
    assert "embedding_model" in status
