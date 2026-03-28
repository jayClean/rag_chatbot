# loaders/pdf_loader.py
from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from loaders.markdown_chunking import chunk_markdown

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)

_converter: Optional["DocumentConverter"] = None


def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter

        _converter = DocumentConverter()
    return _converter


def extract_pdf_chunks(filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    ext = os.path.splitext(filename or "")[1] or ".pdf"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        converter = _get_converter()
        result = converter.convert(tmp_path)
        markdown = result.document.export_to_markdown()
        return chunk_markdown(markdown, {"source": filename or tmp_path})
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as e:
                logger.warning("Could not remove temp PDF %s: %s", tmp_path, e)
