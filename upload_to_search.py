
import os
from dotenv import load_dotenv

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient

from embedding_service import generate_embeddings

load_dotenv()

# Azure AI Search configuration
endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
admin_key = os.getenv("AZURE_SEARCH_ADMIN_KEY")
index_name = os.getenv("AZURE_SEARCH_INDEX_NAME")

if not endpoint or not admin_key or not index_name:
    raise ValueError("Missing Azure AI Search configuration")

# Initialize Azure AI Search client
search_client = SearchClient(
    endpoint=endpoint,
    index_name=index_name,
    credential=AzureKeyCredential(admin_key)
)


def upload_chunks(chunks: list[dict]):

    if not chunks:
        print("No chunks available for upload.")
        return

    batch_size = 100
    total_uploaded = 0
    total_failed = 0

    # Process chunks in batches
    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        # Extract text from each chunk
        texts = [chunk["content"] for chunk in batch]

        print(
            f"Generating embeddings for "
            f"{len(batch)} chunks..."
        )

        # Generate embeddings in one API request
        embeddings = generate_embeddings(texts)

        if len(embeddings) != len(batch):
            raise ValueError("Embedding count does not match chunk count")

        documents = []

        # Combine text, embeddings and metadata
        for chunk, embedding in zip(batch, embeddings):

            if len(embedding) != 1536:
                raise ValueError(
                    f"Expected 1536 dimensions, got {len(embedding)}"
                )

            document = {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "company_id": chunk["company_id"],
                "content": chunk["content"],
                "content_vector": embedding,
                "source_file": chunk["source_file"],
                "page_number": chunk["page_number"]
            }

            documents.append(document)

        # Upload documents to Azure AI Search
        results = search_client.upload_documents(
            documents=documents
        )

        # Check individual upload results
        for result in results:

            if result.succeeded:
                total_uploaded += 1
            else:
                total_failed += 1

                print(
                    f"Upload failed for {result.key}: "
                    f"{result.error_message}"
                )

        print(
            f"Batch completed: "
            f"{len(batch)} documents processed"
        )

    print("\n========== UPLOAD SUMMARY ==========")
    print(f"Successfully uploaded: {total_uploaded}")
    print(f"Failed uploads: {total_failed}")
    print("====================================")


if __name__ == "__main__":

    print("Import upload_chunks and call it with your document chunks.")
