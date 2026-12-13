"""Run sample/full campaign batches with per-case checkpoints and CSV output."""
from __future__ import annotations

import argparse
import csv
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from agent.orchestrator import CampaignAgent
from agent.schemas import Plan
from config import EVALUATION_DIR, MODEL_CONFIG, OUTPUT_COLUMNS, OUTPUT_FILE, REQUESTS_FILE, SAMPLE_OUTPUT_FILE, SAMPLE_REQUESTS_FILE
from llm.router import ModelRouter
from telemetry.usage_tracker import UsageTracker


def read_requests(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, plans: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            row = dict(plan)
            for key in OUTPUT_COLUMNS:
                if key.endswith("_json"):
                    row[key] = json.dumps(row.get(key, []), ensure_ascii=False, separators=(",", ":"))
            writer.writerow(row)
    os.replace(temp, path)


def run(mode: str, limit: int | None = None, resume: bool = True, workers: int = 5) -> Path:
    if mode not in {"sample", "full"}:
        raise ValueError("mode must be sample or full")
    requests_path = SAMPLE_REQUESTS_FILE if mode == "sample" else REQUESTS_FILE
    requests = read_requests(requests_path)
    if limit is not None:
        requests = requests[:limit]
    if not requests:
        raise RuntimeError(f"No requests found in {requests_path}")
    usage_path = EVALUATION_DIR / f"usage_{mode}.jsonl"
    if not resume and usage_path.exists():
        usage_path.unlink()
    tracker = UsageTracker(usage_path, MODEL_CONFIG)
    router = ModelRouter(tracker=tracker)
    if not router.available:
        raise RuntimeError("No model API keys configured. Add GEMINI_API_KEY and/or GROQ_API_KEY to code/.env before running a batch.")
    agent = CampaignAgent(router)
    checkpoint_dir = EVALUATION_DIR / "checkpoints" / mode
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_path = EVALUATION_DIR / "sample_predictions.csv" if mode == "sample" else (OUTPUT_FILE if limit is None else EVALUATION_DIR / "diagnostic_predictions.csv")
    output_lock = threading.Lock()
    plans_by_case: dict[str, dict[str, Any]] = {}
    pending = []
    for index, request in enumerate(requests, start=1):
        case_id = request["case_id"]
        checkpoint = checkpoint_dir / f"{case_id}.json"
        if resume and checkpoint.exists():
            plan = Plan.model_validate(json.loads(checkpoint.read_text(encoding="utf-8"))).model_dump()
            plan = agent.normalize_plan(plan, case_id, request)
            checkpoint.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
            plans_by_case[case_id] = plan
        else:
            pending.append((index, request, checkpoint))
    with output_lock:
        _write_csv(out_path, [plans_by_case[r["case_id"]] for r in requests if r["case_id"] in plans_by_case])

    def process(item):
        index, request, checkpoint = item
        case_id = request["case_id"]
        for attempt in range(1, 4):
            try:
                print(f"[{index}/{len(requests)}] starting {case_id} (attempt {attempt})", flush=True)
                plan = agent.run_case(case_id, request)
                plan = agent.normalize_plan(plan, case_id, request)
                tmp = checkpoint.with_suffix(f".{threading.get_ident()}.tmp")
                tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
                os.replace(tmp, checkpoint)
                return case_id, plan
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt * 5)

    failures = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(process, item): item for item in pending}
        for future in as_completed(futures):
            index, request, _ = futures[future]
            try:
                case_id, plan = future.result()
                plans_by_case[case_id] = plan
                with output_lock:
                    _write_csv(out_path, [plans_by_case[r["case_id"]] for r in requests if r["case_id"] in plans_by_case])
                print(f"[{index}/{len(requests)}] {case_id} -> checkpointed", flush=True)
            except Exception as exc:
                failures.append((request["case_id"], exc))
                print(f"[{index}/{len(requests)}] {request['case_id']} -> failed: {type(exc).__name__}: {exc}", flush=True)
    if failures:
        raise RuntimeError("Cases failed; resume to retry: " + ", ".join(cid for cid, _ in failures))
    _write_csv(out_path, [plans_by_case[r["case_id"]] for r in requests])
    if mode == "sample":
        from eval.evaluator import evaluate_sample
        evaluate_sample(out_path, SAMPLE_OUTPUT_FILE, EVALUATION_DIR / "sample_evaluation.md")
    elif limit is None:
        from eval.evaluator import evaluate_full
        evaluate_full(out_path, requests_path, EVALUATION_DIR / "traces", EVALUATION_DIR / "evaluation.md")
        tracker.render(len(requests), EVALUATION_DIR / "usage_report.md")
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sample", "full"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    output = run(args.mode, args.limit, resume=not args.no_resume, workers=args.workers)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
