from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", ROOT / "data"))
RAW_DOCUMENTS = DATA_DIR / "raw_documents.jsonl"
CHUNKS = DATA_DIR / "chunks.jsonl"
EMBEDDINGS = DATA_DIR / "embeddings.npy"
INDEX_META = DATA_DIR / "index_meta.json"

EMBEDDING_MODEL = os.environ.get(
    "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
READER_MODEL = os.environ.get(
    "RAG_READER_MODEL", "distilbert/distilbert-base-cased-distilled-squad"
)
GENERATOR_MODEL = os.environ.get(
    "RAG_GENERATOR_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
)

