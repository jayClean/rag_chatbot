"""Retrieval-quality eval harness.

Ingests a small fixed corpus (eval/corpus/*.txt) into an in-memory Qdrant
collection using the real mcp_server embedding + chunking pipeline, then
measures recall@k against the golden question set in eval/golden_qa.jsonl:
for each question, does the expected source document appear anywhere in the
top-k search results?

This is retrieval-only -- it does not run a chat turn or judge answer
quality, so it needs no live Docker services and no LLM call.

Prerequisite: mcp_server must be installed, e.g.:
    cd mcp_server && pip install -e ".[dev]"

Run:
    python3.11 eval/eval_retrieval.py
"""

import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from mcp_server.chunking import split_text
from mcp_server.embedding import get_embedder
from mcp_server.qdrant_store import QdrantStore

CORPUS_DIR = Path(__file__).parent / "corpus"
GOLDEN_QA_PATH = Path(__file__).parent / "golden_qa.jsonl"
RECALL_THRESHOLD = 0.8


def ingest_corpus(store: QdrantStore) -> None:
    embedder = get_embedder()
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        text = path.read_text()
        chunks = split_text(text)
        if not chunks:
            continue
        embeddings = embedder.embed_batch(chunks)
        store.upsert_chunks(
            doc_id=path.name,
            source=path.name,
            source_type="eval_corpus",
            chunks=chunks,
            embeddings=embeddings,
        )


def load_golden_qa() -> list[dict]:
    with GOLDEN_QA_PATH.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run_eval() -> dict:
    client = QdrantClient(location=":memory:")
    store = QdrantStore(client=client)
    embedder = get_embedder()
    store.ensure_collection(embedder.dimension)
    ingest_corpus(store)

    golden = load_golden_qa()
    hits = 0
    results = []
    for item in golden:
        vector = embedder.embed(item["question"])
        top_k = item.get("top_k", 5)
        search_results = store.search(vector, top_k=top_k)
        found_sources = {r["source"] for r in search_results}
        hit = item["expected_source"] in found_sources
        hits += int(hit)
        results.append(
            {"question": item["question"], "expected_source": item["expected_source"], "hit": hit}
        )

    recall_at_k = hits / len(golden) if golden else 0.0
    return {"recall_at_k": recall_at_k, "total": len(golden), "hits": hits, "results": results}


def main() -> None:
    report = run_eval()
    print(json.dumps(report, indent=2))
    if report["recall_at_k"] < RECALL_THRESHOLD:
        print(
            f"FAIL: recall@k {report['recall_at_k']:.2f} below {RECALL_THRESHOLD} threshold",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"PASS: recall@k {report['recall_at_k']:.2f}")


if __name__ == "__main__":
    main()
