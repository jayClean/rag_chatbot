# loaders/web_scraper.py
from __future__ import annotations

import os
from pathlib import Path

# Store crawl4ai SQLite/cache under the project dir (default is ~/.crawl4ai).
os.environ.setdefault(
    "CRAWL4_AI_BASE_DIRECTORY",
    str(Path(__file__).resolve().parent.parent),
)

from typing import Any, Dict, List

from crawl4ai import AsyncWebCrawler

from loaders.markdown_chunking import chunk_markdown


async def extract_website_chunks(url: str) -> List[Dict[str, Any]]:
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(url)

    if not result.success:
        err = getattr(result, "error_message", None) or getattr(
            result, "error", None
        ) or "unknown error"
        raise RuntimeError(f"Crawl failed for {url}: {err}")

    markdown = str(result.markdown or "").strip()
    if not markdown:
        raise RuntimeError(f"No markdown extracted from {url}")

    return chunk_markdown(markdown, {"source": url})
