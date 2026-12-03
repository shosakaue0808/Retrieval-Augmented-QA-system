"""FastAPI endpoints and browser interface for retrieval-augmented QA."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import CHUNKS, EMBEDDINGS
from .pipeline import RAGSystem


app = FastAPI(title="Retrieval-Augmented QA System", version="1.0.0")
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_system: RAGSystem | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "dense"
    answer_mode: Literal["extract", "generate"] = "generate"
    top_k: int = Field(default=5, ge=1, le=10)


def system() -> RAGSystem:
    global _system
    if _system is None:
        try:
            _system = RAGSystem.from_disk()
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return _system


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {"ready": CHUNKS.exists() and EMBEDDINGS.exists()}


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    result = system().ask(
        request.question,
        top_k=request.top_k,
        retrieval_mode=request.retrieval_mode,
        answer_mode=request.answer_mode,
    )
    return {
        "question": result.question,
        "answer": result.answer,
        "answer_mode": result.answer_mode,
        "sources": [
            {
                "rank": rank,
                "score": round(item.score, 4),
                "title": item.chunk.title,
                "url": item.chunk.url,
                "excerpt": item.chunk.text[:500],
            }
            for rank, item in enumerate(result.retrieved, start=1)
        ],
    }

