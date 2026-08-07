import logging
import uuid
from datetime import datetime, timezone

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .config import settings

logger = logging.getLogger(__name__)

NAMESPACE = uuid.UUID("f4d5e6a7-1234-5678-9abc-def012345678")


def _is_transient_qdrant_error(exc: BaseException) -> bool:
    """Identify transient (retry-worthy) Qdrant connection failures.

    `qdrant-client`'s REST transport wraps every underlying transport
    exception -- including `httpx.ConnectError` -- in
    `qdrant_client.http.exceptions.ResponseHandlingException` before it
    reaches this code, so a plain `retry_if_exception_type(httpx.TransportError)`
    never actually matches a real connection failure (confirmed against the
    installed `qdrant-client` package: the wrapped httpx exception is
    reachable via the `.source` attribute). Genuine non-transient errors
    (e.g. bad requests) are not wrapped this way and correctly fail fast.
    """
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, ResponseHandlingException):
        source = getattr(exc, "source", None)
        return isinstance(source, httpx.TransportError)
    return False


_qdrant_retry = retry(
    retry=retry_if_exception(_is_transient_qdrant_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)


class QdrantStore:
    def __init__(self, client: QdrantClient | None = None):
        self.client = client or QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        self.collection_name = settings.qdrant_collection_name

    @_qdrant_retry
    def ensure_collection(self, vector_size: int) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            logger.info(
                "reused existing qdrant collection",
                extra={"collection_name": self.collection_name},
            )
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        for field in ("source_type", "source", "doc_id"):
            self.client.create_payload_index(self.collection_name, field, PayloadSchemaType.KEYWORD)
        logger.info(
            "created new qdrant collection",
            extra={"collection_name": self.collection_name, "vector_size": vector_size},
        )

    def _point_id(self, doc_id: str, chunk_index: int) -> str:
        return str(uuid.uuid5(NAMESPACE, f"{doc_id}:{chunk_index}"))

    @_qdrant_retry
    def upsert_chunks(
        self,
        doc_id: str,
        source: str,
        source_type: str,
        chunks: list[str],
        embeddings: list[list[float]],
        page_numbers: list[int | None] | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        points = []
        for i, (text, vector) in enumerate(zip(chunks, embeddings)):
            page = page_numbers[i] if page_numbers else None
            points.append(
                PointStruct(
                    id=self._point_id(doc_id, i),
                    vector=vector,
                    payload={
                        "text": text,
                        "source": source,
                        "source_type": source_type,
                        "doc_id": doc_id,
                        "chunk_index": i,
                        "page": page,
                        "ingested_at": now,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    @_qdrant_retry
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        source_type: str | None = None,
        source: str | None = None,
    ) -> list[dict]:
        must = []
        if source_type:
            must.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))
        if source:
            must.append(FieldCondition(key="source", match=MatchValue(value=source)))
        query_filter = Filter(must=must) if must else None

        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
        )
        return [
            {
                "text": p.payload["text"],
                "score": p.score,
                "source": p.payload["source"],
                "source_type": p.payload["source_type"],
                "page": p.payload.get("page"),
                "chunk_id": str(p.id),
            }
            for p in result.points
        ]

    @_qdrant_retry
    def _count_for_doc(self, doc_filter: Filter) -> int:
        return self.client.count(collection_name=self.collection_name, count_filter=doc_filter).count

    @_qdrant_retry
    def _delete_by_filter(self, doc_filter: Filter) -> None:
        self.client.delete(collection_name=self.collection_name, points_selector=doc_filter)

    def delete_document(self, doc_id: str) -> int:
        # NOTE: deliberately NOT a single @_qdrant_retry-wrapped method. If the
        # whole read-then-delete sequence were retried as one unit, a retry
        # triggered by a transient failure that happened AFTER the delete had
        # already succeeded server-side would re-run count_before against an
        # already-empty result set and report "deleted 0" for a document that
        # really was deleted. Retrying each client call individually means a
        # transient failure on either call is still retried on its own, but a
        # retry of the delete never re-reads (and thus never staleness-clobbers)
        # the earlier count. This does not fully solve "delete succeeded but the
        # response was lost" (delete isn't naturally idempotent the way upsert's
        # uuid5 point IDs make upsert idempotent) -- that's a harder distributed
        # systems problem -- but it removes the specific stale-read bug where a
        # method-level retry re-counts after a real delete already happened.
        doc_filter = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        count_before = self._count_for_doc(doc_filter)
        self._delete_by_filter(doc_filter)
        return count_before

    @_qdrant_retry
    def status(self) -> dict:
        info = self.client.get_collection(self.collection_name)
        return {"vector_count": info.points_count, "collection_name": self.collection_name}
