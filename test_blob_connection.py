
import os
from dotenv import load_dotenv
from azure.storage.blob import BlobServiceClient

load_dotenv()

connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
container_name = os.getenv("AZURE_STORAGE_CONTAINER_NAME")

if not connection_string or not container_name:
    raise ValueError("Missing Blob Storage configuration")

blob_service_client = BlobServiceClient.from_connection_string(
    connection_string
)

container_client = blob_service_client.get_container_client(
    container_name
)

print("Connected to Azure Blob Storage!")

print("Files available in container:")


for blob in container_client.list_blobs():
    print(blob.name)
