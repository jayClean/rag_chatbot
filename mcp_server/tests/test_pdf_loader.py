from io import BytesIO

from mcp_server.pdf_loader import extract_pdf_pages


def _make_pdf_bytes(text: str) -> bytes:
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 700, text)
    c.save()
    return buf.getvalue()


def test_extract_pdf_pages_returns_page_text():
    pdf_bytes = _make_pdf_bytes("Hello World")
    pages = extract_pdf_pages(pdf_bytes)
    assert len(pages) == 1
    assert "Hello World" in pages[0]


def test_extract_pdf_pages_skips_blank_pages():
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 700, "Page with text")
    c.showPage()  # blank second page
    c.save()
    pages = extract_pdf_pages(buf.getvalue())
    assert len(pages) == 1
    assert "Page with text" in pages[0]
