import os

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient


load_dotenv()

endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
admin_key = os.getenv("AZURE_SEARCH_ADMIN_KEY")
index_name = os.getenv("AZURE_SEARCH_INDEX_NAME")

if not endpoint or not admin_key or not index_name:
    raise ValueError("Missing Azure AI Search configuration")


search_client = SearchClient(
    endpoint=endpoint,
    index_name=index_name,
    credential=AzureKeyCredential(admin_key)
)


def upload_chunks(chunks: list[dict]) -> None:

    if not chunks:
        print("No chunks available to upload")
        return

    results = search_client.upload_documents(
        documents=chunks
    )

    successful = 0
    failed = 0

    for result in results:

        if result.succeeded:
            successful += 1
        else:
            failed += 1
            print(
                f"Upload failed: {result.key} - "
                f"{result.error_message}"
            )

    print(f"Successfully uploaded: {successful}")
    print(f"Failed uploads: {failed}")

    if failed:
        raise RuntimeError(
            f"{failed} documents failed to upload"
        )


def get_document_count() -> int:

    return search_client.get_document_count()