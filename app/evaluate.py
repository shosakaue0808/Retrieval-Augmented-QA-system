"""Measure retrieval quality and answer accuracy against annotated questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_core import exact_match, mrr, normalize_answer, recall_at_k, token_f1

from .pipeline import RAGSystem


def load_qa(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError("QA file must be a JSON list")
    required = {"question", "answers", "source_url"}
    if any(not required <= set(item) for item in data):
        raise ValueError("Each QA example needs question, answers, and source_url.")
    return data


def relevant_chunk_id(system: RAGSystem, example: dict) -> int | None:
    """Use an answer-containing chunk from the annotated source page as gold."""
    answers = [normalize_answer(answer) for answer in example["answers"]]
    for chunk in system.retriever.chunks:
        text = normalize_answer(chunk.text)
        if chunk.url == example["source_url"] and any(answer in text for answer in answers):
            return chunk.chunk_id
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers against annotated QA data.")
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--retrieval-mode", choices=["dense", "bm25", "hybrid"], default="dense")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--answer-mode", choices=["skip", "extract", "generate"], default="skip")
    args = parser.parse_args()

    system = RAGSystem.from_disk()
    examples = load_qa(args.qa)
    rankings: list[list[int]] = []
    gold_ids: list[int] = []
    predictions: list[tuple[str, list[str]]] = []

    for example in examples:
        gold_id = relevant_chunk_id(system, example)
        if gold_id is None:
            print(f"skip (no answer-containing chunk): {example['question']}")
            continue
        retrieved = system.retriever.search(example["question"], args.top_k, args.retrieval_mode)
        rankings.append([item.chunk.chunk_id for item in retrieved])
        gold_ids.append(gold_id)
        if args.answer_mode != "skip":
            result = system.ask(
                example["question"],
                args.top_k,
                args.retrieval_mode,
                args.answer_mode,
            )
            predictions.append((result.answer, example["answers"]))

    if not gold_ids:
        raise SystemExit("No valid annotated examples were evaluated.")
    print(f"evaluated {len(gold_ids)} questions")
    print(f"MRR:      {mrr(rankings, gold_ids):.3f}")
    print(f"Recall@{args.top_k}: {recall_at_k(rankings, gold_ids, args.top_k):.3f}")
    if predictions:
        em = [max(exact_match(prediction, gold) for gold in answers) for prediction, answers in predictions]
        f1 = [max(token_f1(prediction, gold) for gold in answers) for prediction, answers in predictions]
        print(f"Exact Match: {sum(em) / len(em):.3f}")
        print(f"Token F1:    {sum(f1) / len(f1):.3f}")


if __name__ == "__main__":
    main()

