"""Open-weight retrieve-and-generate path using rag_core.build_prompt."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_core import build_prompt

from .config import GENERATOR_MODEL


class LocalGenerator:
    def __init__(self, model_name: str = GENERATOR_MODEL):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()

    @torch.inference_mode()
    def answer(self, question: str, passages: list[str]) -> str:
        prompt = build_prompt(question, passages)
        messages = [{"role": "user", "content": prompt}]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=30, do_sample=False)
        start = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(output[0, start:], skip_special_tokens=True).strip()

