import os

from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceNotFoundError

from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    SearchableField,
    SimpleField,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
)

load_dotenv()

endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
admin_key = os.getenv("AZURE_SEARCH_ADMIN_KEY")
index_name = os.getenv("AZURE_SEARCH_INDEX_NAME")

if not endpoint or not admin_key or not index_name:
    raise ValueError("Missing Azure Search configuration in .env")

credential = AzureKeyCredential(admin_key)

index_client = SearchIndexClient(
    endpoint=endpoint,
    credential=credential
)

vector_search = VectorSearch(
    algorithms=[
        HnswAlgorithmConfiguration(
            name="hnsw-config"
        )
    ],
    profiles=[
        VectorSearchProfile(
            name="vector-profile",
            algorithm_configuration_name="hnsw-config"
        )
    ]
)

fields = [
    SimpleField(
        name="chunk_id",
        type=SearchFieldDataType.String,
        key=True,
        filterable=True
    ),

    SimpleField(
        name="document_id",
        type=SearchFieldDataType.String,
        filterable=True
    ),

    SimpleField(
        name="company_id",
        type=SearchFieldDataType.String,
        filterable=True
    ),

    SearchableField(
        name="content",
        type=SearchFieldDataType.String
    ),

    SearchField(
        name="content_vector",
        type=SearchFieldDataType.Collection(
            SearchFieldDataType.Single
        ),
        searchable=True,
        vector_search_dimensions=1536,
        vector_search_profile_name="vector-profile"
    ),

    SimpleField(
        name="source_file",
        type=SearchFieldDataType.String,
        filterable=True
    ),

    SimpleField(
        name="page_number",
        type=SearchFieldDataType.Int32,
        filterable=True
    )
]

try:
    existing_index = index_client.get_index(index_name)

    print(f"Index already exists: {existing_index.name}")

except ResourceNotFoundError:
    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search
    )

    result = index_client.create_index(index)

    print(f"Successfully created index: {result.name}")