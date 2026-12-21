from embedding_service import generate_embeddings
from search_service import search_client

from azure.search.documents.models import VectorizedQuery


def retrieve_chunks(
    question: str,
    top_k: int = 3,
    company_id: str = "public"
) -> list[dict]:

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # -----------------------------------------
    # 1. Generate embedding for user question
    # -----------------------------------------

    question_embedding = generate_embeddings([question])[0]

    print("Question embedding generated")
    print("Vector dimensions:", len(question_embedding))

    # -----------------------------------------
    # 2. Create Azure vector query
    # -----------------------------------------

    vector_query = VectorizedQuery(
        vector=question_embedding,
        k_nearest_neighbors=top_k,
        fields="content_vector"
    )

    # -----------------------------------------
    # 3. Search Azure AI Search
    # -----------------------------------------

    results = search_client.search(
        search_text=None,
        vector_queries=[vector_query],
        filter=f"company_id eq '{company_id}'",
        select=[
            "chunk_id",
            "document_id",
            "company_id",
            "content",
            "source_file",
            "page_number"
        ],
        top=top_k
    )

    # -----------------------------------------
    # 4. Collect retrieved documents
    # -----------------------------------------

    retrieved_chunks = []

    for result in results:

        retrieved_chunks.append({
            "chunk_id": result["chunk_id"],
            "content": result["content"],
            "source_file": result["source_file"],
            "page_number": result["page_number"],
            "score": result["@search.score"]
        })

    return retrieved_chunks


# -----------------------------------------
# 5. Test retrieval independently
# -----------------------------------------

if __name__ == "__main__":

    question = "How can an engineer find and apply for jobs?"

    chunks = retrieve_chunks(
        question=question,
        top_k=3
    )

    print("\n========== RETRIEVED CHUNKS ==========")

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nResult {index}")
        print("Score:", chunk["score"])
        print("Page:", chunk["page_number"])
        print("Source:", chunk["source_file"])
        print("Content:")
        print(chunk["content"])

    print("\nTotal retrieved chunks:", len(chunks))