"""One small client for local model servers.

Two backends cover the usual ways to run open models on your own GPU:
- "ollama": Ollama's native /api/chat (Windows, macOS, Linux). Structured output via `format`.
- "openai": any OpenAI-compatible server such as vLLM or SGLang. Structured output via
  `response_format` with a JSON schema.

Both take the same call: messages, optional images (PNG bytes), optional JSON schema.
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass

import httpx


@dataclass
class LLMResult:
    text: str
    seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None

    def json(self) -> dict:
        return json.loads(self.text)


class LLMClient:
    def __init__(self, model: str | None = None, backend: str | None = None,
                 base_url: str | None = None, timeout: float = 300.0):
        self.backend = backend or os.getenv("COPILOT_BACKEND", "ollama")
        self.model = model or os.getenv("COPILOT_MODEL", "qwen3-vl:8b-instruct-q4_K_M")
        default = "http://localhost:11434" if self.backend == "ollama" else "http://localhost:8000/v1"
        self.base_url = (base_url or os.getenv("COPILOT_BASE_URL", default)).rstrip("/")
        self.http = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], images: list[bytes] | None = None,
             schema: dict | None = None, temperature: float = 0.0, max_tokens: int = 700) -> LLMResult:
        t0 = time.perf_counter()
        if self.backend == "ollama":
            msgs = [dict(m) for m in messages]
            if images:
                msgs[-1]["images"] = [base64.b64encode(b).decode() for b in images]
            body = {"model": self.model, "messages": msgs, "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens}}
            if schema:
                body["format"] = schema
            r = self.http.post(f"{self.base_url}/api/chat", json=body)
            r.raise_for_status()
            d = r.json()
            return LLMResult(d["message"]["content"], time.perf_counter() - t0,
                             d.get("prompt_eval_count"), d.get("eval_count"))
        msgs = [dict(m) for m in messages]
        if images:
            content = [{"type": "text", "text": msgs[-1]["content"]}]
            for b in images:
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(b).decode()}})
            msgs[-1]["content"] = content
        body = {"model": self.model, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": schema, "strict": True}}
        r = self.http.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        d = r.json()
        u = d.get("usage") or {}
        return LLMResult(d["choices"][0]["message"]["content"], time.perf_counter() - t0,
                         u.get("prompt_tokens"), u.get("completion_tokens"))

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        if self.backend == "ollama":
            r = self.http.post(f"{self.base_url}/api/embed", json={"model": model, "input": texts})
            r.raise_for_status()
            return r.json()["embeddings"]
        r = self.http.post(f"{self.base_url}/embeddings", json={"model": model, "input": texts})
        r.raise_for_status()
        return [x["embedding"] for x in r.json()["data"]]


class ScriptedLLM:
    """Test double: returns queued responses (str or dict) in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.model = "scripted"

    def chat(self, messages, images=None, schema=None, temperature=0.0, max_tokens=700):
        self.calls.append({"messages": messages, "images": images, "schema": schema})
        r = self.responses.pop(0)
        return LLMResult(json.dumps(r) if isinstance(r, dict) else r, 0.0)
