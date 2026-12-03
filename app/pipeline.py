"""One visible orchestration layer: retrieve, then read or generate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .generator import LocalGenerator
from .reader import ExtractiveReader
from .retriever import RetrievedChunk, RetrievalMode, Retriever


AnswerMode = Literal["extract", "generate"]


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    answer_mode: AnswerMode
    retrieved: list[RetrievedChunk]


class RAGSystem:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self._reader: ExtractiveReader | None = None
        self._generator: LocalGenerator | None = None

    @classmethod
    def from_disk(cls) -> "RAGSystem":
        return cls(Retriever.from_disk())

    @property
    def reader(self) -> ExtractiveReader:
        if self._reader is None:
            self._reader = ExtractiveReader()
        return self._reader

    @property
    def generator(self) -> LocalGenerator:
        if self._generator is None:
            self._generator = LocalGenerator()
        return self._generator

    def ask(
        self,
        question: str,
        top_k: int = 5,
        retrieval_mode: RetrievalMode = "dense",
        answer_mode: AnswerMode = "generate",
    ) -> Answer:
        retrieved = self.retriever.search(question, top_k=top_k, mode=retrieval_mode)
        if answer_mode == "extract":
            candidates = [(self.reader.answer(question, result.chunk.text), result) for result in retrieved]
            best, _ = max(candidates, key=lambda pair: pair[0].score, default=(None, None))
            text = best.text if best else "I could not find an answer in the retrieved passages."
        elif answer_mode == "generate":
            text = self.generator.answer(question, [result.chunk.text for result in retrieved])
        else:
            raise ValueError("answer_mode must be extract or generate")
        return Answer(question=question, answer=text, answer_mode=answer_mode, retrieved=retrieved)

