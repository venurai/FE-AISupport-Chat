import os
import io

from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient
from pypdf import PdfReader

from chunking import create_document_chunks
from embedding_service import generate_embeddings
from search_service import upload_chunks, get_document_count


# ==================================================
# 1. Load environment configuration
# ==================================================

load_dotenv()

connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
container_name = os.getenv("AZURE_STORAGE_CONTAINER_NAME")

if not connection_string or not container_name:
    raise ValueError("Missing Blob Storage configuration")


# ==================================================
# 2. Document information
# ==================================================

blob_name = "fieldengineer_public_website_knowledge_base.pdf"

document_id = "fieldengineer-knowledge-base"

company_id = "public"

batch_size = 50


# ==================================================
# 3. Connect to Azure Blob Storage
# ==================================================

blob_service_client = BlobServiceClient.from_connection_string(
    connection_string
)

container_client = blob_service_client.get_container_client(
    container_name
)

blob_client = container_client.get_blob_client(blob_name)

print("Connected to Azure Blob Storage")


# ==================================================
# 4. Download PDF
# ==================================================

pdf_bytes = blob_client.download_blob().readall()

if not pdf_bytes:
    raise ValueError("Downloaded PDF is empty")

print("PDF downloaded successfully")


# ==================================================
# 5. Extract PDF text page by page
# ==================================================

reader = PdfReader(io.BytesIO(pdf_bytes))

pages = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    if text.strip():
        pages.append({
            "page_number": page_number,
            "content": text
        })

print(f"Total pages extracted: {len(pages)}")


# ==================================================
# 6. Generate text chunks
# ==================================================

chunks = create_document_chunks(
    pages=pages,
    document_id=document_id,
    company_id=company_id,
    chunk_size=500,
    overlap=50
)

# Add source document metadata required by the index.
for chunk in chunks:
    chunk["source_file"] = blob_name

print(f"Total chunks created: {len(chunks)}")


# ==================================================
# 7. Generate embeddings and upload to Azure Search
# ==================================================

for start in range(0, len(chunks), batch_size):

    batch = chunks[start:start + batch_size]

    print(
        f"\nProcessing batch "
        f"{start // batch_size + 1}"
    )

    # Extract text from the current batch.
    texts = [
        chunk["content"] for chunk in batch
    ]

    # Generate one embedding for each text chunk.
    embeddings = generate_embeddings(texts)

    if len(embeddings) != len(batch):
        raise RuntimeError(
            "Embedding count does not match chunk count"
        )

    # Attach each vector to its matching chunk.
    for chunk, embedding in zip(batch, embeddings):
        chunk["content_vector"] = embedding

    print(f"Generated {len(embeddings)} embeddings")

    # Upload text, vectors, and metadata.
    upload_chunks(batch)


# ==================================================
# 8. Verify Azure AI Search
# ==================================================

document_count = get_document_count()

print("\n===================================")
print("DOCUMENT INGESTION COMPLETED")
print("===================================")

print(f"Chunks generated: {len(chunks)}")
print(f"Documents in Search index: {document_count}")