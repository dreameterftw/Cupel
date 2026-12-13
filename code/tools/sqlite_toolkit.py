"""Read-only, cutoff-aware access to the challenge databases and briefs."""
from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from config import DATASET_DIR


DATABASES = {
    "ab_tests": "ab_tests.sqlite", "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite", "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite", "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite", "video_segment_metrics": "video_segment_metrics.sqlite",
}


class SQLiteToolkit:
    def __init__(self, dataset_dir: Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)

    def _rows(self, name: str, sql: str, params=()) -> list[dict[str, Any]]:
        path = self.dataset_dir / DATABASES[name]
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(sql, params)]

    def get_request(self, case_id: str, request_file: Path | None = None) -> dict[str, str] | None:
        path = request_file or self.dataset_dir / "marketing_requests.csv"
        with path.open(newline="", encoding="utf-8-sig") as f:
            return next((dict(row) for row in csv.DictReader(f) if row["case_id"] == case_id), None)

    def get_brief(self, campaign_id: str) -> dict[str, str]:
        pattern = re.compile(r"Campaign ID\*\*\s+`([^`]+)`", re.I)
        for path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = pattern.search(text)
            if match and match.group(1) == campaign_id:
                return {"path": path.relative_to(self.dataset_dir).as_posix(), "text": text}
        return {"path": "", "text": ""}

    @staticmethod
    def _latest_by(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple, dict[str, Any]]:
        out = {}
        for row in rows:
            key = tuple(row.get(k) for k in keys)
            if key not in out or row.get("reported_on", "") > out[key].get("reported_on", ""):
                out[key] = row
        return out

    def get_case_bundle(self, case_id: str, request: dict[str, str] | None = None) -> dict[str, Any]:
        request = request or self.get_request(case_id)
        if not request:
            raise KeyError(f"Unknown case_id: {case_id}")
        cutoff = request["as_of"]
        campaign_id = request["campaign_id"]
        scopes = self._rows("case_scopes", "SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id", (case_id,))
        scope_ids = [s["scope_id"] for s in scopes]
        if not scope_ids:
            return {"request": request, "brief": self.get_brief(campaign_id), "scopes": [], "deliveries": [], "comparisons": [], "segments": []}
        marks = ",".join("?" for _ in scope_ids)
        deliveries_all = self._rows("delivery_report", f"SELECT * FROM delivery_report WHERE scope_id IN ({marks}) AND delivery_date<=? ORDER BY delivery_date,delivery_id", (*scope_ids, cutoff))
        d_ids = [d["delivery_id"] for d in deliveries_all]
        delivery_marks = ",".join("?" for _ in d_ids) or "NULL"
        ads = self._rows("ads", "SELECT * FROM ads")
        ads_by_id = {a["ad_id"]: a for a in ads}
        outcomes_all = self._rows("outcome_reports", f"SELECT * FROM outcome_reports WHERE delivery_id IN ({delivery_marks}) AND reported_on<=?", (*d_ids, cutoff))
        secondaries_all = self._rows("secondary_reports", f"SELECT * FROM secondary_reports WHERE delivery_id IN ({delivery_marks}) AND reported_on<=?", (*d_ids, cutoff))
        outcomes = self._latest_by(outcomes_all, ("delivery_id", "event", "stage"))
        secondaries = self._latest_by(secondaries_all, ("delivery_id", "metric"))
        limits = self._rows("ad_limits", f"SELECT * FROM ad_limits WHERE scope_id IN ({marks}) AND effective_on<=? AND reported_on<=? ORDER BY reported_on", (*scope_ids, cutoff, cutoff))
        limit_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for limit in limits:
            pair = (limit["scope_id"], limit["ad_id"])
            if pair not in limit_by_pair or limit["reported_on"] > limit_by_pair[pair]["reported_on"]:
                limit_by_pair[pair] = limit
        tests_all = self._rows("ab_tests", f"SELECT * FROM ab_tests WHERE delivery_id IN ({delivery_marks}) AND reported_on<=? ORDER BY comparison_id,arm_id", (*d_ids, cutoff))
        segments_all = self._rows("video_segment_metrics", f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({delivery_marks}) AND reported_on<=? ORDER BY delivery_id,segment_start_ms", (*d_ids, cutoff))

        scope_by_id = {s["scope_id"]: s for s in scopes}
        enriched = []
        for delivery in deliveries_all:
            ad = ads_by_id.get(delivery["ad_id"], {})
            scoped = scope_by_id[delivery["scope_id"]]
            outcome_rows = [v for (did, _, _), v in outcomes.items() if did == delivery["delivery_id"]]
            secondary_rows = [v for (did, _), v in secondaries.items() if did == delivery["delivery_id"]]
            for row in outcome_rows:
                row["status"] = "pending" if row.get("settles_on") and row["settles_on"] > cutoff else ("confirmed" if row.get("count") is not None else "unavailable")
            for row in secondary_rows:
                row["status"] = "pending" if row.get("settles_on") and row["settles_on"] > cutoff else ("confirmed" if row.get("denominator") and row.get("numerator") is not None else "unavailable")
            enriched.append({
                **delivery, "scope": scoped, "ad": ad,
                "outcomes": outcome_rows, "secondary_reports": secondary_rows,
                "ad_limit": limit_by_pair.get((delivery["scope_id"], delivery["ad_id"])),
                "eligible": bool(scoped.get("eligible")),
                "source_id": delivery["delivery_id"],
            })
        test_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in tests_all:
            item["delivery"] = next((d for d in enriched if d["delivery_id"] == item["delivery_id"]), None)
            test_groups[item["comparison_id"]].append(item)
        return {
            "request": request, "brief": self.get_brief(campaign_id), "scopes": scopes,
            "deliveries": enriched, "comparisons": list(test_groups.values()),
            "segments": segments_all, "cutoff": cutoff,
        }

    def summarize_case(self, case_id: str, request: dict[str, str] | None = None) -> dict[str, Any]:
        bundle = self.get_case_bundle(case_id, request)
        req = bundle["request"]
        event = req.get("success_event", "")
        secondary_metric = req.get("secondary_metric", "")
        for delivery in bundle["deliveries"]:
            delivery["primary_report"] = next((o for o in delivery["outcomes"] if o["event"] == event and o["stage"] == "outcome"), None)
            delivery["secondary_report"] = next((s for s in delivery["secondary_reports"] if s["metric"] == secondary_metric), None)
        return bundle
