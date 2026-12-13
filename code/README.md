# Cupel campaign allocation agent

Cupel builds one campaign allocation per request using the supplied briefs, scopes, delivery reports, outcome snapshots, secondary metrics, ad limits, A/B tests, and creative records. SQLite access is read-only and all report retrieval is cutoff-aware (`reported_on <= as_of`). The ReAct agent can retrieve evidence, request creative inspection, use the deterministic allocator, and check explicit test prices before producing the CSV contract.

## Setup

From the repository root, install dependencies and copy the environment template:

```powershell
python -m pip install -r code/requirements.txt
Copy-Item code/.env.example code/.env
```

Set `GEMINI_API_KEY` for Gemini text and multimodal review. `GROQ_API_KEY` is an optional text/tool-calling fallback. Keep `code/.env` private. The Google AI Studio endpoint is OpenAI-compatible. Video review extracts timestamped frames with OpenCV; analysis is cached under `code/cache/`. Model defaults track currently available provider model IDs and can be overridden through the model variables in `.env`.

## Run

```powershell
python code/main.py --mode sample
python code/main.py --mode full
```

Sample predictions are written to `code/evaluation/sample_predictions.csv` and compared with the 37 provided worked plans. A full run writes `output.csv`, one case checkpoint and scored trace per request, `code/evaluation/evaluation.md`, and `code/evaluation/usage_report.md`. Checkpoints let a rerun resume completed cases; pass `--no-resume` to regenerate them. Use `--limit N` for a small diagnostic run.

## Evidence, comparisons, and review

The agent matches deliveries to their own outcomes, scopes, ad variants, and reports; it selects the latest snapshot available by the request cutoff and marks future-settling evidence pending. Completed A/B arms are returned with the delivery data and their changed/held-fixed design text. Creative claims should cite exact source IDs and timestamp windows. Peer campaigns are returned as context but must be used only when the goal, audience, and measurement window are comparable.

The deterministic allocator excludes ineligible scopes, placements without a measured primary metric, failed or unknown secondary guardrails, and zero-cap placements. It fills ranked placements up to recorded scope/ad caps and leaves the remainder unallocated. Net-contribution requests require positive observed contribution. The offline evaluator checks output schema, case coverage, budget reconciliation, scope eligibility/caps, and evidence-trace retrieval. Read its per-case verdicts and inspect the source records for causal and metric claims; a structural pass does not certify the quality of every narrative judgment.

## Reproducibility and cost

Provider selection, model names, retry count, and estimated price assumptions are in `config.py`. Model output can vary across runs; cached per-case results are reused by default. `usage_report.md` aggregates tokens returned by providers and estimates cost using the configured per-million token rates; update those rates if provider pricing changes. The actual recorded run and trace files are the source of truth for submission claims.

## Package

After generating the full-run reports and traces, run:

```powershell
python code/package_submission.py
```

This creates `code.zip` with code files at the archive root. It excludes secrets, caches, installed environments, dataset files, and build artifacts. Review the archive listing before upload.
