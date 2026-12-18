"""Small narrative-provider abstraction. Providers explain deterministic evidence only."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

from src.schemas import AnalysisReport


class NarrativeProvider(Protocol):
    def explain(self, report: AnalysisReport) -> str: ...


class EvidenceOnlyProvider:
    """Fast default that adds no model-generated claims."""

    def explain(self, report: AnalysisReport) -> str:
        return (
            f"{report.best_run.run_id} ranks first on {report.primary_metric.name}. "
            "Review the evidence-linked findings and validate the result with a repeat run."
        )


@dataclass
class OpenAICompatibleProvider:
    endpoint: str
    model: str
    api_key_env: str = "LLM_API_KEY"
    timeout_seconds: float = 30.0

    def explain(self, report: AnalysisReport) -> str:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install the 'remote' optional dependency") from exc
        evidence = report.model_dump(mode="json", exclude={"recommendations"})
        response = httpx.post(
            self.endpoint.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv(self.api_key_env, '')}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Explain only the supplied deterministic evidence. Do not calculate, "
                            "change, or invent any number. Label causal interpretations as hypotheses."  # noqa: E501
                        ),
                    },
                    {"role": "user", "content": json.dumps(evidence)},
                ],
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])


class HuggingFaceProvider:
    """Lazy, load-once local provider using the tokenizer's native chat template."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        device: str = "auto",
        max_new_tokens: int = 500,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install the 'model' optional dependency") from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=False,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=False,
            device_map=self.device,
            torch_dtype="auto",
        )

    def explain(self, report: AnalysisReport) -> str:
        self._load()
        import torch

        assert self._model is not None and self._tokenizer is not None
        messages = [
            {
                "role": "system",
                "content": (
                    "Explain only the supplied deterministic evidence. Never invent or recalculate "
                    "numbers. Treat parameter effects as hypotheses."
                ),
            },
            {
                "role": "user",
                "content": report.model_dump_json(exclude={"recommendations"}),
            },
        ]
        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated = output[0][inputs["input_ids"].shape[1] :]
        return str(self._tokenizer.decode(generated, skip_special_tokens=True)).strip()
