"""Append model usage records and render the final aggregate usage report."""
from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class UsageTracker:
    def __init__(self, path: Path, pricing: dict[str, dict[str, float]]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pricing = pricing
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    def record(self, provider: str, model: str, usage: Any, case_id: str | None = None) -> None:
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        cfg = self.pricing.get(provider, {})
        cost = (prompt * cfg.get("input_usd_per_million", 0) + completion * cfg.get("output_usd_per_million", 0)) / 1_000_000
        item = {
            "timestamp": datetime.now(timezone.utc).isoformat(), "case_id": case_id,
            "provider": provider, "model": model, "input_tokens": prompt,
            "output_tokens": completion, "estimated_cost_usd": cost,
        }
        with self._lock:
            self.records.append(item)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def render(self, request_count: int, output_path: Path) -> None:
        agg: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0, "cost": 0.0})
        for rec in self.records:
            a = agg[(rec["provider"], rec["model"])]
            a["calls"] += 1
            a["input"] += rec.get("input_tokens", 0)
            a["output"] += rec.get("output_tokens", 0)
            a["cost"] += rec.get("estimated_cost_usd", 0.0)
        calls = sum(x["calls"] for x in agg.values())
        inp = sum(x["input"] for x in agg.values())
        out = sum(x["output"] for x in agg.values())
        cost = sum(x["cost"] for x in agg.values())
        lines = ["# Model Usage Report", "", f"Requests in generated run: {request_count}", f"Model calls recorded: {calls}", f"Input tokens: {inp}", f"Output tokens: {out}", f"Total tokens: {inp + out}", f"Average tokens per request: {(inp + out) / request_count if request_count else 0:.2f}", f"Estimated total cost (USD): {cost:.6f}", f"Estimated cost per request (USD): {cost / request_count if request_count else 0:.8f}", "", "## Provider breakdown", "", "| Provider | Model | Calls | Input tokens | Output tokens | Estimated cost (USD) |", "|---|---|---:|---:|---:|---:|"]
        for (provider, model), x in sorted(agg.items()):
            lines.append(f"| {provider} | {model} | {int(x['calls'])} | {int(x['input'])} | {int(x['output'])} | {x['cost']:.6f} |")
        if not agg:
            lines.append("| None | No model-backed run recorded | 0 | 0 | 0 | 0.000000 |")
        Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
