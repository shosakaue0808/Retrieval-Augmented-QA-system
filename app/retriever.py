"""Retrieval modes that deliberately call the BM25 and MIPS code in rag_core."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag_core import bm25_search, build_inverted_index, dense_search, simple_tokenize

from .config import CHUNKS, EMBEDDINGS, EMBEDDING_MODEL, INDEX_META
from .corpus import Chunk, read_chunks


RetrievalMode = Literal["dense", "bm25", "hybrid"]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedding_model: str):
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding.")
        self.chunks = chunks
        self.passage_vectors = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
        self.embedding_model = embedding_model
        self._encoder: SentenceTransformer | None = None
        self.doc_tokens = [simple_tokenize(chunk.text) for chunk in chunks]
        self.inverted_index = build_inverted_index(self.doc_tokens)
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]

    @classmethod
    def from_disk(
        cls,
        chunks_path: Path = CHUNKS,
        embeddings_path: Path = EMBEDDINGS,
        meta_path: Path = INDEX_META,
    ) -> "Retriever":
        if not chunks_path.exists() or not embeddings_path.exists():
            raise FileNotFoundError("Index is missing. Run `python -m app.ingest` and `python -m app.build_index`.")
        model_name = EMBEDDING_MODEL
        if meta_path.exists():
            model_name = json.loads(meta_path.read_text()).get("embedding_model", model_name)
        return cls(read_chunks(chunks_path), np.load(embeddings_path), model_name)

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.embedding_model)
        return self._encoder

    def search_dense(self, question: str, top_k: int) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        query_vector = self.encoder.encode(
            [question], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        k = min(top_k, len(self.chunks))
        scores, ids = dense_search(torch.from_numpy(query_vector), self.passage_vectors, top_k=k)
        return [
            RetrievedChunk(self.chunks[int(chunk_id)], float(score))
            for score, chunk_id in zip(scores[0].tolist(), ids[0].tolist())
        ]

    def search_bm25(self, question: str, top_k: int) -> list[RetrievedChunk]:
        pairs = bm25_search(simple_tokenize(question), self.inverted_index, self.doc_lengths, top_k=top_k)
        return [RetrievedChunk(self.chunks[chunk_id], float(score)) for chunk_id, score in pairs]

    def search(self, question: str, top_k: int = 5, mode: RetrievalMode = "dense") -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if mode == "dense":
            return self.search_dense(question, top_k)
        if mode == "bm25":
            return self.search_bm25(question, top_k)
        if mode != "hybrid":
            raise ValueError("mode must be dense, bm25, or hybrid")

        # Rank fusion makes the dense and sparse scores comparable without
        # pretending cosine similarities and BM25 scores share a scale.
        dense = self.search_dense(question, top_k * 3)
        sparse = self.search_bm25(question, top_k * 3)
        fused: dict[int, float] = {}
        for results in (dense, sparse):
            for rank, result in enumerate(results, start=1):
                fused[result.chunk.chunk_id] = fused.get(result.chunk.chunk_id, 0.0) + 1.0 / (60 + rank)
        return [
            RetrievedChunk(self.chunks[chunk_id], score)
            for chunk_id, score in sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        ]

