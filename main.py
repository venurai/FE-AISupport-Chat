
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_service import generate_answer


app = FastAPI(
    title="FieldEngineer AI Support API",
    description="RAG-powered FieldEngineer support assistant",
    version="1.0.0"
)

@app.get("/")
def root():
    return {
        "message": "Welcome to FieldEngineer AI Support API",
        "status": "running",
        "documentation": "/docs"
    }


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceReference(BaseModel):
    source_file: str
    page_number: int


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReference]


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FieldEngineer AI Support API"
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        result = generate_answer(
            question=request.question,
            top_k=3,
            company_id="public"
        )

        return ChatResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"]
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question."
        )
