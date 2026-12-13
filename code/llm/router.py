"""OpenAI-compatible provider router with bounded retry and fallback."""
from __future__ import annotations

import time
import threading
from time import monotonic
from typing import Any

from openai import OpenAI

from config import MODEL_CONFIG


class ModelRouter:
    def __init__(self, tracker=None, max_retries: int = 2):
        self.tracker = tracker
        self.max_retries = max_retries
        self.clients: dict[str, OpenAI] = {}
        self.min_interval = {"gemini": 5.0, "groq": 2.0}
        self.last_call_at: dict[str, float] = {}
        self._schedule_locks = {name: threading.Lock() for name in MODEL_CONFIG}
        self._round_robin_lock = threading.Lock()
        self._round_robin_index = 0
        for name, cfg in MODEL_CONFIG.items():
            if cfg["api_key"]:
                self.clients[name] = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=45.0, max_retries=0)

    @property
    def available(self) -> bool:
        return bool(self.clients)

    def chat(self, messages: list[dict[str, Any]], tools=None, tool_choice="auto", case_id=None, purpose="text"):
        if not self.clients:
            raise RuntimeError("No API key configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in code/.env.")
        preference = [p for p in ("gemini", "groq") if p in self.clients]
        with self._round_robin_lock:
            primary = preference[self._round_robin_index % len(preference)]
            self._round_robin_index += 1
        providers = [primary] + [p for p in preference if p != primary]
        failures = []
        for provider in providers:
            cfg = MODEL_CONFIG[provider]
            model = cfg["vision_model"] if purpose == "vision" else cfg["text_model"]
            for attempt in range(self.max_retries + 1):
                try:
                    with self._schedule_locks[provider]:
                        elapsed = monotonic() - self.last_call_at.get(provider, 0.0)
                        delay = self.min_interval.get(provider, 0.0) - elapsed
                        if delay > 0:
                            time.sleep(delay)
                        self.last_call_at[provider] = monotonic()
                    payload = {"model": model, "messages": messages, "temperature": 0.1}
                    if tools is not None:
                        payload["tools"] = tools
                        payload["tool_choice"] = tool_choice
                    response = self.clients[provider].chat.completions.create(**payload)
                    if self.tracker and response.usage:
                        self.tracker.record(provider, model, response.usage, case_id)
                    return response
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    failures.append(f"{provider}:{model} ({type(exc).__name__}{' HTTP ' + str(status) if status else ''})")
                    retryable = status is None or status in {408, 409, 429} or (status is not None and status >= 500)
                    if attempt < self.max_retries and retryable:
                        headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                        retry_after = headers.get("retry-after")
                        try:
                            wait = float(retry_after) if retry_after else min(2 ** (attempt + 1), 12)
                        except (TypeError, ValueError):
                            wait = min(2 ** (attempt + 1), 12)
                        time.sleep(wait)
                    elif not retryable:
                        break
        raise RuntimeError("All configured model routes failed: " + "; ".join(failures))
