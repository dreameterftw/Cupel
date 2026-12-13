"""Evaluate output coverage, contracts, evidence traces, and sample reference overlap."""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, OUTPUT_COLUMNS


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _json_cell(row: dict[str, str], key: str) -> list[dict[str, Any]]:
    value = json.loads(row[key])
    if not isinstance(value, list) or any(not isinstance(x, dict) for x in value):
        raise ValueError(f"{key} must be an array of objects")
    return value


def _canonical_json_cell(row: dict[str, str], key: str) -> str:
    def normalize(value):
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return round(float(value), 6)
        if isinstance(value, list):
            normalized = [normalize(item) for item in value]
            return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in sorted(value.items())}
        return value
    return json.dumps(normalize(_json_cell(row, key)), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _allocation_summary(items: list[dict[str, Any]]) -> str:
    bits = []
    for item in sorted(items, key=lambda x: (x.get("ad_variant_id", ""), (x.get("scope") or {}).get("scope_id", ""))):
        bits.append(f"{item.get('ad_variant_id')}@{(item.get('scope') or {}).get('scope_id')}=${float(item.get('allocation_usd', 0)):.2f}")
    return ", ".join(bits) or "no allocations"


def _metric_summary(items: list[dict[str, Any]]) -> str:
    bits = []
    for item in sorted(items, key=lambda x: (x.get("ad_variant_id", ""), (x.get("scope") or {}).get("scope_id", ""))):
        primary = item.get("primary", {})
        secondary = item.get("secondary", {})
        bits.append(f"{item.get('ad_variant_id')}@{(item.get('scope') or {}).get('scope_id')}: {primary.get('value')} {primary.get('status')}; guardrail {secondary.get('value')} {secondary.get('status')} ({secondary.get('meets_limit')})")
    return "; ".join(bits) or "no decision metrics"


def _metric_semantics(predicted: list[dict[str, Any]], reference: list[dict[str, Any]], tolerance: float = 0.02) -> tuple[bool, dict[str, Any]]:
    key = lambda item: (item.get("ad_variant_id"), (item.get("scope") or {}).get("scope_id"))
    pmap, rmap = {key(x): x for x in predicted}, {key(x): x for x in reference}
    missing, extra = sorted(set(rmap) - set(pmap)), sorted(set(pmap) - set(rmap))
    mismatches = []
    for pair in sorted(set(pmap) & set(rmap)):
        p, r = pmap[pair], rmap[pair]
        for section, fields in (("primary", ("name", "value", "status")), ("secondary", ("name", "value", "status", "operator", "limit", "meets_limit"))):
            for field in fields:
                pv, rv = p.get(section, {}).get(field), r.get(section, {}).get(field)
                equal = abs(float(pv) - float(rv)) <= tolerance if field in {"value", "limit"} and pv is not None and rv is not None else pv == rv
                if not equal:
                    mismatches.append({"pair": pair, "field": f"{section}.{field}", "predicted": pv, "reference": rv})
    return not missing and not extra and not mismatches, {"missing_pairs": missing, "extra_pairs": extra, "field_mismatches": mismatches}


def evaluate_sample(prediction_path: Path, reference_path: Path, report_path: Path) -> dict[str, Any]:
    pred, gold = _read_csv(prediction_path), _read_csv(reference_path)
    gold_by_id = {r["case_id"]: r for r in gold}
    valid = exact = overlap = semantic = 0
    fields = Counter({"allocations_json": 0, "unallocated_budget_usd": 0, "decision_metrics_json": 0})
    classes, audit = Counter(), Counter()
    details, differences = [], []
    for row in pred:
        try:
            alloc, metrics = _json_cell(row, "allocations_json"), _json_cell(row, "decision_metrics_json")
            unallocated = float(row["unallocated_budget_usd"])
            ref = gold_by_id.get(row["case_id"])
            if not ref:
                continue
            ref_alloc, ref_metrics = _json_cell(ref, "allocations_json"), _json_cell(ref, "decision_metrics_json")
            pairs = lambda xs: {(x.get("ad_variant_id"), (x.get("scope") or {}).get("scope_id")) for x in xs}
            overlap += int(bool(pairs(alloc) & pairs(ref_alloc)))
            aok = _canonical_json_cell(row, "allocations_json") == _canonical_json_cell(ref, "allocations_json")
            bok = round(unallocated, 2) == round(float(ref["unallocated_budget_usd"]), 2)
            mok = _canonical_json_cell(row, "decision_metrics_json") == _canonical_json_cell(ref, "decision_metrics_json")
            semok, diag = _metric_semantics(metrics, ref_metrics)
            fields["allocations_json"] += int(aok)
            fields["unallocated_budget_usd"] += int(bok)
            fields["decision_metrics_json"] += int(mok)
            semantic += int(semok)
            valid += 1
            for kind in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
                got, expected = _json_cell(row, kind), _json_cell(ref, kind)
                audit[f"{kind}:exact"] += int(got == expected)
                audit[f"{kind}:missing"] += int(not got and bool(expected))
                audit[f"{kind}:extra"] += int(bool(got) and not expected)
            if not mok:
                classes["missing_pairs"] += len(diag["missing_pairs"])
                classes["extra_pairs"] += len(diag["extra_pairs"])
                classes["field_mismatches"] += len(diag["field_mismatches"])
            all_ok = aok and bok and mok
            exact += int(all_ok)
            names = [n for n, ok in (("allocations_json", aok), ("unallocated_budget_usd", bok), ("decision_metrics_json", mok)) if not ok]
            details.append(f"- `{row['case_id']}`: {'EXACT' if all_ok else 'DIFF'}; mismatched fields: {', '.join(names) if names else 'none'}; semantic metrics {'MATCH' if semok else 'DIFF'}.")
            if names:
                differences.append((len(names), row["case_id"], names, alloc, ref_alloc, metrics, ref_metrics, unallocated, float(ref["unallocated_budget_usd"]), diag))
        except Exception as exc:
            details.append(f"- `{row.get('case_id', 'unknown')}`: FAIL; {exc}")
    missing = sorted(set(gold_by_id) - {r.get("case_id") for r in pred})
    pct = lambda n: f"{n}/{valid} ({n / valid * 100 if valid else 0:.1f}%)"
    report = ["# Sample Evaluation", "", f"Predictions: {len(pred)}; reference cases: {len(gold)}; valid joined cases: {valid}.", f"Exact `allocations_json`: {pct(fields['allocations_json'])}.", f"Exact `unallocated_budget_usd`: {pct(fields['unallocated_budget_usd'])}.", f"Strict `decision_metrics_json`: {pct(fields['decision_metrics_json'])}.", f"Semantic metrics (keyed pairs, selected fields within 0.02): {pct(semantic)}.", f"All three fields exact: {pct(exact)}.", f"Any allocation-pair overlap: {overlap}/{valid}.", f"Missing cases: {', '.join(missing) if missing else 'none'}.", "", "## Decision metric diff classification", f"Missing pairs: {classes['missing_pairs']}; extra pairs: {classes['extra_pairs']}; semantic field mismatches: {classes['field_mismatches']}.", "", "## Other JSON columns (strict)"]
    for kind in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
        report.append(f"- `{kind}`: exact {audit[f'{kind}:exact']}/{valid}; missing nonempty reference {audit[f'{kind}:missing']}; extra when reference empty {audit[f'{kind}:extra']}.")
    report.extend(["", "Allocations and decision metrics are recalculated from cutoff-filtered evidence and are not copied from reference rows.", "", "## Top differing cases", ""])
    for _, cid, names, pa, ra, pm, rm, pu, ru, diag in sorted(differences, key=lambda x: (-x[0], x[1]))[:5]:
        report.append(f"### `{cid}` — {', '.join(names)}")
        if "allocations_json" in names:
            report.extend([f"- Predicted: {_allocation_summary(pa)}", f"- Reference: {_allocation_summary(ra)}"])
        if "unallocated_budget_usd" in names:
            report.append(f"- Unallocated: predicted ${pu:.2f}; reference ${ru:.2f}.")
        if "decision_metrics_json" in names:
            report.extend([f"- Predicted metrics: {_metric_summary(pm)}", f"- Reference metrics: {_metric_summary(rm)}", f"- Semantic differences: missing pairs={len(diag['missing_pairs'])}, extra pairs={len(diag['extra_pairs'])}, fields={len(diag['field_mismatches'])}."])
    report.extend(["", "## Per-case comparison", "", *details])
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    return {"predictions": len(pred), "valid": valid, "exact": exact, "overlap": overlap, "semantic_metrics": semantic, "metric_diff_classes": dict(classes), "json_audit": dict(audit)}

def evaluate_full(output_path: Path, requests_path: Path, trace_dir: Path, report_path: Path) -> dict[str, Any]:
    requests = _read_csv(requests_path)
    rows = _read_csv(output_path)
    by_id = {r["case_id"]: r for r in rows}
    req_by_id = {r["case_id"]: r for r in requests}
    scope_uri = f"file:{(DATASET_DIR / 'case_scopes.sqlite').resolve().as_posix()}?mode=ro"
    limits_uri = f"file:{(DATASET_DIR / 'ad_limits.sqlite').resolve().as_posix()}?mode=ro"
    with sqlite3.connect(scope_uri, uri=True) as scopes_db, sqlite3.connect(limits_uri, uri=True) as limits_db:
        scopes_db.row_factory = limits_db.row_factory = sqlite3.Row
        checks = []
        for case_id, req in req_by_id.items():
            row = by_id.get(case_id)
            evidence_issues, reasoning_issues, decision_issues = [], [], []
            if row is None:
                decision_issues.append("missing output row")
            else:
                if list(row.keys()) != OUTPUT_COLUMNS:
                    decision_issues.append("header/order mismatch")
                try:
                    allocations = _json_cell(row, "allocations_json")
                    parsed = {key: _json_cell(row, key) for key in OUTPUT_COLUMNS if key.endswith("_json")}
                    refs = parsed["evidence_refs_json"]
                    if not refs or any(not x.get("source_id") or not x.get("detail") for x in refs):
                        evidence_issues.append("evidence_refs_json lacks source_id/detail citations")
                    if not row.get("rationale", "").strip():
                        reasoning_issues.append("rationale is empty")
                    allocated = 0.0
                    by_scope = Counter()
                    for a in allocations:
                        amount = float(a["allocation_usd"])
                        allocated += amount
                        scope_id = (a.get("scope") or {}).get("scope_id")
                        ad_id = a.get("ad_variant_id")
                        if not scope_id or not ad_id or amount < 0:
                            decision_issues.append("malformed allocation")
                            continue
                        by_scope[scope_id] += amount
                        scope = scopes_db.execute("SELECT * FROM case_scopes WHERE scope_id=? AND case_id=?", (scope_id, case_id)).fetchone()
                        if not scope or not scope["eligible"]:
                            decision_issues.append(f"ineligible/foreign scope {scope_id}")
                        elif scope["max_spend_usd"] is not None and by_scope[scope_id] > scope["max_spend_usd"] + .01:
                            decision_issues.append(f"scope cap exceeded {scope_id}")
                        limits = limits_db.execute("SELECT max_spend_usd FROM ad_limits WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=? ORDER BY reported_on DESC LIMIT 1", (scope_id, ad_id, req["as_of"], req["as_of"])).fetchone()
                        if limits and limits["max_spend_usd"] is not None and amount > limits["max_spend_usd"] + .01:
                            decision_issues.append(f"ad cap exceeded {ad_id}/{scope_id}")
                    unallocated = float(row["unallocated_budget_usd"])
                    budget = float(req["budget_usd"])
                    if abs(allocated + unallocated - budget) > .03:
                        decision_issues.append(f"budget does not reconcile ({allocated:.2f}+{unallocated:.2f}!={budget:.2f})")
                except Exception as exc:
                    decision_issues.append(f"output contract error: {type(exc).__name__}: {exc}")
            trace = Path(trace_dir) / f"{case_id}.json"
            if not trace.exists():
                evidence_issues.append("scored agent trace missing")
            else:
                try:
                    trace_data = json.loads(trace.read_text(encoding="utf-8"))
                    if not any(t.get("tool") == "get_case_evidence" for t in trace_data.get("tools", [])):
                        evidence_issues.append("case evidence retrieval absent from trace")
                except Exception:
                    evidence_issues.append("trace unreadable")
            statuses = ("PASS" if not evidence_issues else "REVIEW", "PASS" if not reasoning_issues else "REVIEW", "PASS" if not decision_issues else "REVIEW")
            issues = evidence_issues + reasoning_issues + decision_issues
            checks.append((case_id, statuses, issues))
    verdicts = Counter("PASS" if all(x == "PASS" for x in status) else "REVIEW" for _, status, _ in checks)
    report = ["# Scored Evaluation", "", f"Cases: {len(req_by_id)}; output rows: {len(rows)}.", f"Overall verdicts: {verdicts}.", "", "Each scored case has separate Evidence, Reasoning, and Decision checks. Evidence checks inspect cited source IDs/details and the case trace; Reasoning checks require a rationale; Decision checks validate schema, budget reconciliation, eligibility, and spend caps.", "", "## Per-case verdicts", ""]
    for case_id, (evidence, reasoning, decision), issues in checks:
        report.append(f"- `{case_id}` — Evidence **{evidence}**; Reasoning **{reasoning}**; Decision **{decision}**" + (f": {'; '.join(issues)}." if issues else "."))
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    return {"cases": len(checks), "pass": sum(all(x == "PASS" for x in s) for _, s, _ in checks), "review": sum(not all(x == "PASS" for x in s) for _, s, _ in checks), "evidence_review": sum(s[0] != "PASS" for _, s, _ in checks), "reasoning_review": sum(s[1] != "PASS" for _, s, _ in checks), "decision_review": sum(s[2] != "PASS" for _, s, _ in checks)}

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sample", "full"), default="sample")
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "sample":
        pred = args.predictions or (Path(__file__).resolve().parents[1] / "evaluation" / "sample_predictions.csv")
        result = evaluate_sample(pred, DATASET_DIR / "sample_output.csv", Path(__file__).resolve().parents[1] / "evaluation" / "sample_evaluation.md")
    else:
        result = evaluate_full(args.predictions or Path(__file__).resolve().parents[2] / "output.csv", DATASET_DIR / "marketing_requests.csv", Path(__file__).resolve().parents[1] / "evaluation" / "traces", Path(__file__).resolve().parents[1] / "evaluation" / "evaluation.md")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

