"""Extract answer spans from passages with DistilBERT and rag_core.best_span."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from rag_core import best_span

from .config import READER_MODEL


@dataclass(frozen=True)
class ExtractedAnswer:
    text: str
    score: float


class ExtractiveReader:
    def __init__(self, model_name: str = READER_MODEL):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(self.device).eval()

    @torch.inference_mode()
    def answer(self, question: str, passage: str) -> ExtractedAnswer:
        encoded = self.tokenizer(
            question,
            passage,
            return_tensors="pt",
            truncation="only_second",
            max_length=384,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        context_positions = [index for index, sequence_id in enumerate(encoded.sequence_ids(0)) if sequence_id == 1]
        if not context_positions:
            return ExtractedAnswer("", float("-inf"))
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        hidden = self.model.distilbert(**encoded).last_hidden_state[0]
        start_vector, end_vector = self.model.qa_outputs.weight[0], self.model.qa_outputs.weight[1]
        passage_hidden = hidden[context_positions]
        start, end = best_span(passage_hidden, start_vector, end_vector)
        score = float((passage_hidden[start] @ start_vector + passage_hidden[end] @ end_vector).item())
        start_offset = offsets[context_positions[start]][0]
        end_offset = offsets[context_positions[end]][1]
        return ExtractedAnswer(passage[start_offset:end_offset].strip(), score)

