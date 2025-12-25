from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import settings
from .rag import RAGService

app = FastAPI(title="Simple RAG API", version="0.1.0")
app.mount("/app", StaticFiles(directory="web", html=True), name="app")


class QueryRequest(BaseModel):
    question: str
    include_sources: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] | None = None


@app.on_event("startup")
def bootstrap_rag() -> None:
    if not settings.vector_dir.exists():
        msg = f"Vector store missing at {settings.vector_dir}. Run python -m app.ingest first."
        raise RuntimeError(msg)
    app.state.rag = RAGService(settings)


@app.get("/")
def healthcheck() -> dict[str, str]:
    return {"status": "ok", "ui": "/app"}


@app.post("/query", response_model=QueryResponse)
async def query(payload: QueryRequest) -> QueryResponse:
    rag: RAGService = app.state.rag
    if not rag:
        raise HTTPException(status_code=500, detail="RAG pipeline not ready")

    result = await run_in_threadpool(rag.ask, payload.question)
    answer: str = result.get("answer", "")
    sources = None
    if payload.include_sources:
        sources = [doc.metadata.get("source", "unknown") for doc in result.get("context", [])]
    return QueryResponse(answer=answer, sources=sources)

