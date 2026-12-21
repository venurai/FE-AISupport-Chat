import io
from pypdf import PdfReader


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict]:

    if not pdf_bytes:
        raise ValueError("PDF content is empty")

    reader = PdfReader(io.BytesIO(pdf_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page_number": page_number,
                "content": text
            })

    if not pages:
        raise ValueError("No readable text found in PDF")

    print(f"Successfully extracted {len(pages)} pages")

    return pages