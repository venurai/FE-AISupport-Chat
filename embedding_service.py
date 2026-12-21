import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY is missing from .env")

client = OpenAI(api_key=api_key)

EMBEDDING_MODEL = "text-embedding-3-small"


def generate_embeddings(texts: list[str]) -> list[list[float]]:

    if not texts:
        return []

    if any(not text or not text.strip() for text in texts):
        raise ValueError("Input contains empty text")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    # Ensure vectors are returned in the same order as input.
    sorted_data = sorted(
        response.data,
        key=lambda item: item.index
    )

    embeddings = [
        item.embedding for item in sorted_data
    ]

    # Verify the expected vector dimensions.
    for embedding in embeddings:
        if len(embedding) != 1536:
            raise ValueError(
                f"Expected 1536 dimensions, got {len(embedding)}"
            )

    return embeddings