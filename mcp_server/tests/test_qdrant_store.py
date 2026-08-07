import pytest
from qdrant_client import QdrantClient

from mcp_server.qdrant_store import QdrantStore

VECTOR_SIZE = 8


def _vector(seed: float) -> list[float]:
    return [seed] * VECTOR_SIZE


@pytest.fixture
def store():
    client = QdrantClient(location=":memory:")
    s = QdrantStore(client=client)
    s.ensure_collection(VECTOR_SIZE)
    return s


def test_upsert_then_search_returns_chunk(store):
    count = store.upsert_chunks(
        doc_id="doc-1",
        source="report.pdf",
        source_type="pdf",
        chunks=["hello world"],
        embeddings=[_vector(0.9)],
        page_numbers=[1],
    )
    assert count == 1

    results = store.search(_vector(0.9), top_k=3)
    assert len(results) == 1
    assert results[0]["text"] == "hello world"
    assert results[0]["source"] == "report.pdf"
    assert results[0]["source_type"] == "pdf"
    assert results[0]["page"] == 1
    assert isinstance(results[0]["score"], float)


def test_upsert_is_idempotent_for_same_doc_id(store):
    store.upsert_chunks("doc-1", "a.pdf", "pdf", ["v1 text"], [_vector(0.1)])
    store.upsert_chunks("doc-1", "a.pdf", "pdf", ["v2 text"], [_vector(0.1)])
    status = store.status()
    assert status["vector_count"] == 1


def test_search_filters_by_source_type(store):
    store.upsert_chunks("doc-pdf", "a.pdf", "pdf", ["pdf content"], [_vector(0.5)])
    store.upsert_chunks("doc-web", "http://example.com", "website", ["web content"], [_vector(0.5)])

    results = store.search(_vector(0.5), top_k=10, source_type="website")
    assert len(results) == 1
    assert results[0]["source_type"] == "website"


def test_delete_document_removes_its_chunks(store):
    store.upsert_chunks("doc-1", "a.pdf", "pdf", ["chunk a", "chunk b"], [_vector(0.2), _vector(0.3)])
    deleted = store.delete_document("doc-1")
    assert deleted == 2
    assert store.status()["vector_count"] == 0


def test_status_reports_collection_name(store):
    status = store.status()
    assert status["collection_name"] == "documents"


import httpx


class _FlakyClientWrapper:
    """Wraps a real QdrantClient so a chosen method fails with a transient
    httpx error a fixed number of times before delegating to the real
    implementation — used to exercise the retry decorator without a real
    flaky network."""

    def __init__(self, real_client, method_name: str, fail_times: int):
        self._real_client = real_client
        self._method_name = method_name
        self._fail_times = fail_times
        self.calls = 0

    def __getattr__(self, name):
        real_attr = getattr(self._real_client, name)
        if name != self._method_name:
            return real_attr

        def wrapped(*args, **kwargs):
            self.calls += 1
            if self.calls <= self._fail_times:
                raise httpx.ConnectError("simulated transient network failure")
            return real_attr(*args, **kwargs)

        return wrapped


def test_status_retries_on_transient_connection_error_then_succeeds(store):
    flaky = _FlakyClientWrapper(store.client, "get_collection", fail_times=2)
    store.client = flaky

    status = store.status()

    assert status["collection_name"] == "documents"
    assert flaky.calls == 3


def test_status_gives_up_after_max_attempts_and_reraises(store):
    flaky = _FlakyClientWrapper(store.client, "get_collection", fail_times=5)
    store.client = flaky

    with pytest.raises(httpx.ConnectError):
        store.status()

    assert flaky.calls == 3


from qdrant_client.http.exceptions import ResponseHandlingException


def test_status_retries_on_wrapped_response_handling_exception_then_succeeds(store):
    class _FlakyResponseHandlingWrapper:
        """Like _FlakyClientWrapper, but raises the real ResponseHandlingException
        shape that qdrant-client actually wraps connection failures in --
        proves the retry decorator's predicate is actually wired to the
        decorator, not just correct in isolation. Reverting the decorator's
        retry filter to `retry_if_exception_type(httpx.TransportError)` only
        must make this test fail (calls == 1, not 3)."""

        def __init__(self, real_client, method_name: str, fail_times: int):
            self._real_client = real_client
            self._method_name = method_name
            self._fail_times = fail_times
            self.calls = 0

        def __getattr__(self, name):
            real_attr = getattr(self._real_client, name)
            if name != self._method_name:
                return real_attr

            def wrapped(*args, **kwargs):
                self.calls += 1
                if self.calls <= self._fail_times:
                    raise ResponseHandlingException(httpx.ConnectError("simulated transient failure"))
                return real_attr(*args, **kwargs)

            return wrapped

    flaky = _FlakyResponseHandlingWrapper(store.client, "get_collection", fail_times=2)
    store.client = flaky

    status = store.status()

    assert status["collection_name"] == "documents"
    assert flaky.calls == 3


def test_status_does_not_retry_non_transient_response_handling_exception(store):
    class _AlwaysNonTransientWrapper:
        def __init__(self, real_client, method_name: str):
            self._real_client = real_client
            self._method_name = method_name
            self.calls = 0

        def __getattr__(self, name):
            real_attr = getattr(self._real_client, name)
            if name != self._method_name:
                return real_attr

            def wrapped(*args, **kwargs):
                self.calls += 1
                raise ResponseHandlingException(ValueError("not a transport error"))

            return wrapped

    non_transient = _AlwaysNonTransientWrapper(store.client, "get_collection")
    store.client = non_transient

    with pytest.raises(ResponseHandlingException):
        store.status()

    assert non_transient.calls == 1


def test_real_qdrant_client_wraps_connection_failure_as_transient():
    """Anchors the mocked retry-loop tests above to reality: qdrant-client's
    REST transport wraps every underlying transport exception (including
    httpx.ConnectError) in ResponseHandlingException before it reaches our
    code, so a bare `retry_if_exception_type(httpx.TransportError)` never
    actually matches a real connection failure. `_is_transient_qdrant_error`
    must correctly unwrap and classify it as transient.
    """
    from qdrant_client import QdrantClient

    from mcp_server.qdrant_store import _is_transient_qdrant_error

    client = QdrantClient(url="http://localhost:1", timeout=2)
    try:
        client.get_collections()
        pytest.fail("expected an exception connecting to an unreachable host")
    except Exception as e:
        assert _is_transient_qdrant_error(e), f"expected a transient-classified exception, got {type(e)!r}"
