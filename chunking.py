
import uuid
import tiktoken

# Initialize tokenizer once and reuse it
encoding = tiktoken.get_encoding("cl100k_base")


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[str]:

    # Validate inputs
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and less than chunk_size"
        )

    if not text.strip():
        return []

    # Convert text into tokens
    tokens = encoding.encode(text)

    # Calculate how far to move for each new chunk
    step = chunk_size - overlap

    chunks = []

    for start in range(0, len(tokens), step):

        end = start + chunk_size

        token_chunk = tokens[start:end]

        # Convert tokens back into text
        chunk = encoding.decode(token_chunk)

        if chunk.strip():
            chunks.append(chunk)

        # Stop when we reach the end of the document
        if end >= len(tokens):
            break

    return chunks


def create_document_chunks(
    pages: list[dict],
    document_id: str,
    company_id: str = "public",
    chunk_size: int = 500,
    overlap: int = 50
) -> list[dict]:

    document_chunks = []

    for page in pages:

        page_number = page["page_number"]
        page_content = page["content"]

        chunks = chunk_text(
            text=page_content,
            chunk_size=chunk_size,
            overlap=overlap
        )

        print(f"Page {page_number}: {len(chunks)} chunks")

        for chunk in chunks:

            chunk_data = {
                "chunk_id": str(uuid.uuid4()),
                "document_id": document_id,
                "company_id": company_id,
                "page_number": page_number,
                "content": chunk
            }

            document_chunks.append(chunk_data)

    return document_chunks
