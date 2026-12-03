"""Split collected pages into overlapping passages and index their embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_core import chunk_words

from .config import CHUNKS, EMBEDDINGS, EMBEDDING_MODEL, INDEX_META, RAW_DOCUMENTS
from .corpus import Chunk, read_documents, write_jsonl


def make_chunks(input_path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in read_documents(input_path):
        for text in chunk_words(document.text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(Chunk(len(chunks), document.url, document.title, text))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk the corpus and embed the chunks once.")
    parser.add_argument("--input", type=Path, default=RAW_DOCUMENTS)
    parser.add_argument("--chunks", type=Path, default=CHUNKS)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS)
    parser.add_argument("--meta", type=Path, default=INDEX_META)
    parser.add_argument("--model", default=EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Corpus is missing: {args.input}. Run `python -m app.ingest` first.")
    chunks = make_chunks(args.input, args.chunk_size, args.overlap)
    if not chunks:
        parser.error("No chunks were produced; inspect the cleaned corpus.")

    print(f"Embedding {len(chunks)} chunks with {args.model} ...")
    encoder = SentenceTransformer(args.model)
    embeddings = encoder.encode(
        [chunk.text for chunk in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=args.batch_size,
        show_progress_bar=True,
    ).astype(np.float32)

    write_jsonl(chunks, args.chunks)
    args.embeddings.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.embeddings, embeddings)
    args.meta.write_text(json.dumps({
        "embedding_model": args.model,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "num_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]),
    }, indent=2) + "\n")
    print(f"wrote {len(chunks)} chunks and {embeddings.shape[1]}-D embeddings")


if __name__ == "__main__":
    main()

