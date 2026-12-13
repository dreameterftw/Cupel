"""Shared paths, model configuration, and runtime defaults for Cupel."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
EVALUATION_DIR = CODE_DIR / "evaluation"
CACHE_DIR = CODE_DIR / "cache"
load_dotenv(CODE_DIR / ".env")


def _model_env(name: str, default: str, retired: dict[str, str]) -> str:
    configured = os.getenv(name, default)
    return retired.get(configured, configured)

OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd",
    "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json", "rationale",
]

MODEL_CONFIG = {
    "gemini": {
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "text_model": _model_env("GEMINI_TEXT_MODEL", "gemini-3.5-flash-lite", {"gemini-2.5-flash": "gemini-3.5-flash-lite"}),
        "vision_model": _model_env("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite", {"gemini-2.5-flash-lite": "gemini-3.5-flash-lite"}),
        # Current standard-tier list prices for equivalent model usage; free-tier account calls may cost less.
        "input_usd_per_million": 0.30,
        "output_usd_per_million": 2.50,
    },
    "groq": {
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "base_url": "https://api.groq.com/openai/v1",
        "text_model": _model_env("GROQ_MODEL", "openai/gpt-oss-120b", {"llama-3.3-70b-versatile": "openai/gpt-oss-120b"}),
        "vision_model": _model_env("GROQ_MODEL", "openai/gpt-oss-120b", {"llama-3.3-70b-versatile": "openai/gpt-oss-120b"}),
        "input_usd_per_million": 0.15,
        "output_usd_per_million": 0.60,
    },
}

REQUESTS_FILE = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_FILE = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_FILE = DATASET_DIR / "sample_output.csv"
OUTPUT_FILE = REPO_ROOT / "output.csv"
