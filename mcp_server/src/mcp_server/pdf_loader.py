from io import BytesIO

from pypdf import PdfReader


def extract_pdf_pages(file_bytes: bytes) -> list[str]:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    return pages
