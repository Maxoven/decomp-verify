"""Thin client for any OpenAI-compatible chat endpoint (hosted API, vLLM on Roihu, ...), with call logging.

Every call is appended to a JSONL log with token counts and wall time, which is where the cost and latency
numbers of RQ2 come from.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    model: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 8000
    seed: int | None = None
    json_mode: bool = True  # send response_format={"type": "json_object"}; turn off for endpoints without it
    extra_body: dict[str, Any] = field(default_factory=dict)


class ChatLLM:
    def __init__(self, cfg: LLMConfig, role: str, log_path: Path | None = None,
                 cache_dir: Path | None = None):
        # ``cache_dir``: replies are stored by (model, temperature, seed, system, user) and reused. All
        # pipeline modes then start from the same proposal for a given application and seed, so they differ
        # only in what the validator does. A different seed gives a fresh sample.
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_hits = 0
        from openai import OpenAI

        self.cfg, self.role, self.log_path = cfg, role, log_path
        key = os.environ.get(cfg.api_key_env)
        if not key:
            if not cfg.base_url:
                raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")
            key = "not-needed"  # local servers ignore the key
        self.client = OpenAI(api_key=key, base_url=cfg.base_url or None, max_retries=5, timeout=600)
        self._lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0

    def chat(self, system: str, user: str, tag: str = "") -> str:
        kwargs: dict[str, Any] = dict(
            model=self.cfg.model, temperature=self.cfg.temperature, max_tokens=self.cfg.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        if self.cfg.seed is not None:
            kwargs["seed"] = self.cfg.seed
        if self.cfg.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body

        cache_file = None
        if self.cache_dir is not None:
            key = hashlib.sha256(json.dumps([self.cfg.model, self.cfg.temperature, self.cfg.seed, system, user],
                                            ensure_ascii=False).encode("utf-8")).hexdigest()
            cache_file = self.cache_dir / f"{key}.json"
        if cache_file is not None and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            text, p_tok, c_tok, elapsed = (cached["response"], cached["prompt_tokens"],
                                           cached["completion_tokens"], cached["seconds"])
            with self._lock:
                self.cache_hits += 1
        else:
            start = time.perf_counter()
            response = self.client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - start
            text = response.choices[0].message.content or ""
            usage = response.usage
            p_tok = getattr(usage, "prompt_tokens", 0) or 0
            c_tok = getattr(usage, "completion_tokens", 0) or 0
            if cache_file is not None and text:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps({"tag": tag, "model": self.cfg.model, "seed": self.cfg.seed,
                                                  "response": text, "prompt_tokens": p_tok,
                                                  "completion_tokens": c_tok, "seconds": elapsed},
                                                 indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        with self._lock:
            self.calls += 1
            self.prompt_tokens += p_tok
            self.completion_tokens += c_tok
            self.seconds += elapsed
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"role": self.role, "tag": tag, "model": self.cfg.model, "seconds": elapsed,
                                        "prompt_tokens": p_tok, "completion_tokens": c_tok, "system": system,
                                        "user": user, "response": text}, ensure_ascii=False) + "\n")
        return text

    def usage(self) -> dict[str, float]:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": self.seconds}


def parse_json(text: str) -> Any:
    """Parse a JSON object from a model reply, tolerating code fences and surrounding prose."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise
