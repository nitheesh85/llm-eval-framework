"""Where outputs come from: a Python function, recorded responses, or the Anthropic API."""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Callable, Protocol

import requests


class Provider(Protocol):
    def complete(self, prompt: str, case_id: str | None = None) -> str: ...


class CallableProvider:
    """Wraps any function(prompt) -> str: your own agent, a chain, a local model."""

    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def complete(self, prompt: str, case_id: str | None = None) -> str:
        return self.fn(prompt)


class ReplayProvider:
    """Replays recorded outputs from JSON: {"case-id": "text"} or {"case-id": ["run1", "run2"]}.
    Makes CI deterministic and free: record once with a real model, then re-check forever."""

    def __init__(self, path: str | Path):
        self.data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.calls: dict[str, int] = {}

    def complete(self, prompt: str, case_id: str | None = None) -> str:
        if case_id not in self.data:
            raise KeyError(f"no recorded output for case {case_id!r}")
        value = self.data[case_id]
        if isinstance(value, str):
            return value
        i = self.calls.get(case_id, 0)
        self.calls[case_id] = i + 1
        return value[i % len(value)]


class AnthropicProvider:
    """Calls the Anthropic Messages API. Needs ANTHROPIC_API_KEY. Model: LLMEVAL_MODEL."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, system_prompt: str | None = None, model: str | None = None, temperature: float = 0.0):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model = model or os.getenv("LLMEVAL_MODEL", "claude-sonnet-5-5")
        self.system_prompt, self.temperature = system_prompt, temperature

    def complete(self, prompt: str, case_id: str | None = None) -> str:
        body = {
            "model": self.model,
            "max_tokens": 600,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.system_prompt:
            body["system"] = self.system_prompt
        response = requests.post(
            self.URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
            timeout=60,
        )
        response.raise_for_status()
        return "".join(b.get("text", "") for b in response.json()["content"] if b.get("type") == "text")


def build_provider(spec: str, system_prompt: str | None = None) -> Provider:
    """spec is 'anthropic', 'replay:path.json' or 'callable:package.module:function'."""
    if spec == "anthropic":
        return AnthropicProvider(system_prompt=system_prompt)
    if spec.startswith("replay:"):
        return ReplayProvider(spec.split(":", 1)[1])
    if spec.startswith("callable:"):
        module_name, func_name = spec.split(":", 1)[1].rsplit(":", 1)
        sys.path.insert(0, os.getcwd())
        return CallableProvider(getattr(importlib.import_module(module_name), func_name))
    raise ValueError(f"unknown provider {spec!r}")
