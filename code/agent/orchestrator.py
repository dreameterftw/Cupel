"""Evidence-first ReAct agent with tool calls, output validation, and trace capture."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agent.schemas import Plan
from config import DATASET_DIR, EVALUATION_DIR
from tools.math_solver import allocate_budget, evaluate_test_feasibility, guardrail_passes, placement_cap
from tools.media_indexer import MediaIndexer
from tools.sqlite_toolkit import SQLiteToolkit


TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "inspect_creative", "description": "Inspect a selected ad creative and linked video segments. Returns visual observations and exact segment timestamps when VLM credentials are configured.", "parameters": {"type": "object", "properties": {"ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"}}, "required": ["ad_variant_id"]}}},
    {"type": "function", "function": {"name": "solve_allocation", "description": "Apply deterministic caps and guardrails to candidate placements. Candidates must cite observed evidence from get_case_evidence.", "parameters": {"type": "object", "properties": {"candidates": {"type": "array", "items": {"type": "object", "properties": {"ad_variant_id": {"type": "string"}, "scope_id": {"type": "string"}, "primary_value": {"type": "number"}, "guardrail": {"type": "boolean"}, "max_spend_usd": {"type": "number"}}, "required": ["ad_variant_id", "scope_id", "primary_value", "guardrail", "max_spend_usd"]}}}, "required": ["candidates"]}}},
    {"type": "function", "function": {"name": "check_test_feasibility", "description": "Estimate an explicitly priced proposed A/B test and check budget/deadline feasibility.", "parameters": {"type": "object", "properties": {"remaining_budget_usd": {"type": "number"}}, "required": ["remaining_budget_usd"]}}},
]


def _primary_and_secondary(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    req = bundle["request"]
    event, sec_name = req.get("success_event"), req.get("secondary_metric")
    result = []
    for d in bundle["deliveries"]:
        if d["ad"].get("campaign_id") != req["campaign_id"]:
            continue
        out = next((x for x in d["outcomes"] if x["event"] == event and x["stage"] == "outcome"), None)
        sec = next((x for x in d["secondary_reports"] if x["metric"] == sec_name), None)
        cutoff = req["as_of"]
        out_status = "unavailable"
        count = None
        if out:
            count = out.get("count")
            out_status = "pending" if out.get("settles_on") and out["settles_on"] > cutoff else ("confirmed" if count is not None else "unavailable")
        sec_value, sec_status = None, "unavailable"
        if sec:
            sec_status = "pending" if sec.get("settles_on") and sec["settles_on"] > cutoff else ("confirmed" if sec.get("denominator") and sec.get("numerator") is not None else "unavailable")
            if sec.get("denominator") and sec.get("numerator") is not None:
                sec_value = 100 * sec["numerator"] / sec["denominator"]
        objective = req.get("objective")
        if objective == "net_value":
            per_unit = _outcome_values(req).get(d["ad"]["ad_id"], float(req.get("outcome_value_usd") or 0))
            value = None if count is None or out_status != "confirmed" else count * per_unit - float(d["spend_usd"]) - count * float(req.get("incentive_cost_usd") or 0)
            unit, name = "USD", "net_value"
        elif objective == "max_confirmed_outcomes":
            value = count if count is not None and out_status == "confirmed" else None
            unit, name = "count", "max_confirmed_outcomes"
        else:
            value = float(d["spend_usd"]) / count if count and out_status == "confirmed" else None
            unit, name = "USD", "cost_per_outcome"
        status = out_status if out_status != "confirmed" else ("confirmed" if count and count > 0 else "confirmed")
        result.append({
            "ad_variant_id": d["ad"]["ad_id"], "scope_id": d["scope_id"],
            "primary": {"name": name, "value": round(value, 4) if value is not None else None, "unit": unit, "status": status, "count": count, "spend_usd": d["spend_usd"]},
            "secondary": {"name": sec_name, "value": round(sec_value, 4) if sec_value is not None else None, "unit": "percent", "status": sec_status, "operator": req.get("secondary_operator"), "limit": float(req.get("secondary_limit_pct") or 0), "meets_limit": guardrail_passes(sec_value, req.get("secondary_operator", "<="), float(req.get("secondary_limit_pct") or 0))},
            "delivery_id": d["delivery_id"], "date": d["delivery_date"], "spend_usd": d["spend_usd"],
            "eligible": d["eligible"], "scope": d["scope"], "ad": d["ad"], "ad_limit": d["ad_limit"],
            "outcome": out, "secondary_report": sec,
        })
    return result


def _outcome_values(request: dict[str, str]) -> dict[str, float]:
    values = {}
    question = request.get("question", "")
    for match in re.finditer(r"\$\s*([\d,]+(?:\.\d{1,2})?)\s+(?:per\s+[^,.;]+?\s+)?for\s+(ad[_-]\d+)", question, flags=re.I):
        values[match.group(2)] = float(match.group(1).replace(",", ""))
    return values


def _allocation_candidates(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    req = bundle["request"]
    rows = _primary_and_secondary(bundle)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["eligible"]:
            groups.setdefault((row["ad_variant_id"], row["scope_id"]), []).append(row)
    unit_values = _outcome_values(req)
    candidates = []
    budget = float(req.get("budget_usd") or 0)
    for (ad_id, scope_id), items in groups.items():
        if any(x["primary"]["status"] != "confirmed" or x["primary"]["count"] is None for x in items):
            continue
        spend = sum(float(x["spend_usd"]) for x in items)
        outcomes = sum(int(x["primary"]["count"] or 0) for x in items)
        if req.get("objective") == "net_value":
            per_unit = unit_values.get(ad_id, float(req.get("outcome_value_usd") or 0))
            value = outcomes * (per_unit - float(req.get("incentive_cost_usd") or 0)) - spend
            if spend > 0:
                value /= spend
        elif req.get("objective") == "max_confirmed_outcomes":
            value = float(outcomes)
        else:
            value = spend / outcomes if outcomes else None
        sec_rows = [x["secondary_report"] for x in items]
        if any(not r or r.get("status") != "confirmed" or not r.get("denominator") for r in sec_rows):
            meets = None
        else:
            numerator = sum(int(r.get("numerator") or 0) for r in sec_rows)
            denominator = sum(int(r.get("denominator") or 0) for r in sec_rows)
            rate = 100 * numerator / denominator if denominator else None
            meets = guardrail_passes(rate, req.get("secondary_operator", "<="), float(req.get("secondary_limit_pct") or 0))
        scope = items[-1]["scope"]
        ad_limit = items[-1]["ad_limit"]
        cap = placement_cap(scope, ad_limit, budget)
        if ad_limit and ad_limit.get("max_spend_usd") == 0:
            cap = 0.0
        remaining_units = ad_limit.get("remaining_capacity") if ad_limit else None
        if remaining_units is not None and value is not None:
            unit_spend = (spend / outcomes) if outcomes else 0.0
            cap = min(cap, float(remaining_units) * unit_spend)
        if value is None:
            continue
        candidates.append({"ad_variant_id": ad_id, "scope_id": scope_id, "primary_value": value, "guardrail": meets, "eligible": True, "max_spend_usd": cap, "scope_cap_usd": float(scope.get("max_spend_usd") if scope.get("max_spend_usd") is not None else budget), "observed_spend_usd": spend, "observed_outcomes": outcomes})
    return candidates


def _compact_evidence(bundle: dict[str, Any]) -> dict[str, Any]:
    """Keep the model context to decision-relevant fields and nonduplicated source IDs."""
    rows = _primary_and_secondary(bundle)
    deliveries = []
    delivery_by_id = {}
    scope_by_id = {}
    ad_by_id = {}
    limits_by_id = {}
    for item in rows:
        scope_id = item["scope_id"]
        ad_id = item["ad_variant_id"]
        scope_by_id[scope_id] = {"scope_id": scope_id, **{k: item["scope"].get(k) for k in ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band", "eligible", "max_spend_usd")}}
        ad_by_id[ad_id] = {"ad_variant_id": ad_id, **{k: item["ad"].get(k) for k in ("ad_copy", "cta", "media_path", "ad_source", "brand")}}
        if item["ad_limit"]:
            limit = item["ad_limit"]
            limits_by_id[limit["limit_id"]] = {k: limit.get(k) for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason")}
        d = {
            "delivery_id": item["delivery_id"], "scope_id": scope_id, "ad_variant_id": ad_id,
            "date": item["date"], "spend_usd": item["spend_usd"], "eligible": item["eligible"],
            "primary": {k: item["primary"].get(k) for k in ("name", "value", "unit", "status", "count")},
            "secondary": {k: item["secondary"].get(k) for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit")},
            "outcome_report_id": (item["outcome"] or {}).get("report_id"),
            "secondary_report_id": (item["secondary_report"] or {}).get("report_id"),
            "ad_limit_id": (item["ad_limit"] or {}).get("limit_id"),
        }
        deliveries.append(d)
        delivery_by_id[item["delivery_id"]] = d
    comparisons = []
    for group in bundle["comparisons"]:
        arms = []
        for test in group:
            d = delivery_by_id.get(test["delivery_id"], {})
            arms.append({
                "arm_id": test["arm_id"], "delivery_id": test["delivery_id"],
                "assignment_method": test["assignment_method"], "changed_element": test["changed_element"], "held_fixed": test["held_fixed"],
                "ad_variant_id": d.get("ad_variant_id"), "scope_id": d.get("scope_id"),
                "primary": d.get("primary"), "secondary": d.get("secondary"), "spend_usd": d.get("spend_usd"),
            })
        if arms:
            comparisons.append({"comparison_id": group[0]["comparison_id"], "reported_on": group[0]["reported_on"], "arms": arms})
    segments_by_delivery = {}
    for segment in bundle["segments"]:
        segments_by_delivery.setdefault(segment["delivery_id"], []).append({k: segment[k] for k in ("segment_report_id", "segment_start_ms", "segment_end_ms", "playbacks_at_start", "playbacks_at_end", "cta_clicks", "reported_on")})
    for d in deliveries:
        d["video_segments"] = segments_by_delivery.get(d["delivery_id"], [])
    return {
        "request": bundle["request"], "brief": bundle["brief"],
        "scopes": list(scope_by_id.values()), "ads": list(ad_by_id.values()),
        "ad_limits": list(limits_by_id.values()), "deliveries": deliveries,
        "allocation_candidates": _allocation_candidates(bundle), "completed_comparisons": comparisons,
    }


class CampaignAgent:
    def __init__(self, router, toolkit: SQLiteToolkit | None = None, media_indexer: MediaIndexer | None = None, trace_dir: Path | None = None, max_tool_turns: int = 7):
        self.router = router
        self.toolkit = toolkit or SQLiteToolkit()
        self.media = media_indexer or MediaIndexer(router)
        self.trace_dir = Path(trace_dir or (EVALUATION_DIR / "traces"))
        self.max_tool_turns = max_tool_turns

    def _handle_tool(self, name: str, args: dict[str, Any], case_id: str, bundle_holder: dict[str, Any], request: dict[str, str]) -> Any:
        if name == "get_case_evidence":
            bundle = self.toolkit.summarize_case(case_id, request)
            bundle_holder["bundle"] = bundle
            return {"request": bundle["request"], "brief": bundle["brief"], "scopes": bundle["scopes"], "deliveries": _primary_and_secondary(bundle), "allocation_candidates": _allocation_candidates(bundle), "comparisons": bundle["comparisons"], "video_segments": bundle["segments"]}
        if name == "inspect_creative":
            bundle = bundle_holder.get("bundle") or self.toolkit.summarize_case(case_id, request)
            found = next((d for d in bundle["deliveries"] if d["ad"].get("ad_id") == args["ad_variant_id"] and (not args.get("scope_id") or d["scope_id"] == args["scope_id"])), None)
            if not found:
                return {"status": "not_found", "ad_variant_id": args["ad_variant_id"]}
            segments = [s for s in bundle["segments"] if s["delivery_id"] == found["delivery_id"]]
            visual = self.media.inspect(found["ad"].get("media_path", ""), found["ad"].get("ad_copy") or "", found["ad"].get("cta") or "", segments, case_id)
            return {"ad_variant_id": found["ad"]["ad_id"], "ad_copy": found["ad"].get("ad_copy"), "cta": found["ad"].get("cta"), "ad_source": found["ad"].get("ad_source"), "media_path": found["ad"].get("media_path"), "segments": segments, "visual_inspection": visual}
        if name == "solve_allocation":
            bundle = bundle_holder.get("bundle") or self.toolkit.summarize_case(case_id, request)
            valid = {(c["ad_variant_id"], c["scope_id"]): c for c in _allocation_candidates(bundle)}
            objective = request.get("objective", "cost_per_outcome")
            return allocate_budget(list(valid.values()), req_budget, objective)
        if name == "check_test_feasibility":
            return evaluate_test_feasibility(request["question"], float(args["remaining_budget_usd"]), request["as_of"], request.get("decision_deadline"))
        return {"error": f"Unknown tool: {name}"}

    def normalize_plan(self, plan: dict[str, Any], case_id: str, request: dict[str, str]) -> dict[str, Any]:
        """Recompute contract metrics and allocation from cutoff-filtered local evidence."""
        bundle = self.toolkit.summarize_case(case_id, request)
        metrics = []
        for row in _primary_and_secondary(bundle):
            if not row["eligible"]:
                continue
            primary, secondary = row["primary"], row["secondary"]
            metrics.append({
                "ad_variant_id": row["ad_variant_id"], "scope": {"scope_id": row["scope_id"]},
                "primary": {"name": primary["name"], "value": round(primary["value"], 2) if primary["value"] is not None else None, "unit": primary["unit"], "status": primary["status"]},
                "secondary": {"name": secondary["name"], "value": round(secondary["value"], 2) if secondary["value"] is not None else None, "unit": secondary["unit"], "status": secondary["status"], "operator": secondary["operator"], "limit": secondary["limit"], "meets_limit": secondary["meets_limit"]},
            })
        allocation = allocate_budget(_allocation_candidates(bundle), float(request["budget_usd"]), request.get("objective", "cost_per_outcome"))
        plan["allocations_json"] = allocation["allocations"]
        plan["unallocated_budget_usd"] = allocation["unallocated_budget_usd"]
        plan["decision_metrics_json"] = metrics
        question = str(request.get("question", ""))
        creative_intent = bool(re.search(r"\b(?:recommend|propose|suggest|test|edit|change|make|approve|develop)\b.{0,90}\b(?:creative|copy|message|visual|video|image|opening|shot|frame|cue|line|sentence|framing|cup)\b|\b(?:creative|copy|message|visual|video|image|opening|shot|frame|cue|line|sentence|framing|cup)\b.{0,90}\b(?:recommend|propose|suggest|test|edit|change|make|approve|develop)\b|\bfollow[- ]up.{0,70}\b(?:creative|framing|shot|copy|message|visual|opening)\b|\b(?:creative detail|visual cue|compliance check|new creative idea|follow[- ]up creative test)\b", question, re.I))
        if not creative_intent:
            plan["creative_recommendations_json"] = []
        else:
            creative_rows = [x for x in plan.get("creative_recommendations_json", []) if x.get("element") and x.get("proposed_change")]
            if not creative_rows:
                ad_ids = list(dict.fromkeys(re.findall(r"\bad[_-]\d+\b", question, re.I)))
                element_match = re.search(r"\b(opening(?: shot)?|copy|sentence|message|framing|cup count|visual cue|video opening)\b", question, re.I)
                element = element_match.group(1).lower() if element_match else "requested creative element"
                creative_rows = [{"ad_variant_id": ad_ids[0] if ad_ids else None, "element": element, "proposed_change": "Test the requested creative change and evaluate it against the stated primary outcome and secondary limit."}]
            plan["creative_recommendations_json"] = creative_rows
        followup_intent = bool(re.search(r"\b(?:propose|proposed|follow[- ]?up|future test|test next|testable|test the|test a|test of|controlled test|experiment|schedule.{0,30}test|price.{0,30}test|test.{0,30}(?:price|schedule))\b", question, re.I))
        if not followup_intent:
            plan["comparisons_json"] = [item for item in plan.get("comparisons_json", []) if item.get("status") == "analyzed"]
        elif not any(item.get("status") == "proposed" for item in plan.get("comparisons_json", [])):
            ad_ids = list(dict.fromkeys(re.findall(r"\bad[_-]\d+\b", question, re.I)))
            ad_id = ad_ids[0] if ad_ids else None
            req_metric = request.get("success_event", "primary outcome")
            sec_metric = request.get("secondary_metric", "secondary guardrail")
            limit = request.get("secondary_limit_pct")
            decision = f"Switch if the proposed change improves {req_metric} and satisfies {sec_metric}"
            if limit not in (None, ""):
                decision += f" at the {request.get('secondary_operator', '<=')} {limit}% limit"
            decision += " after both arms have settled."
            plan["comparisons_json"] = [item for item in plan.get("comparisons_json", []) if item.get("status") == "analyzed"]
            plan["comparisons_json"].append({
                "status": "proposed", "comparison_id": None,
                "arms": [f"Current {ad_id or 'creative'}", f"Proposed follow-up edit to {ad_id or 'creative'}"],
                "varied": ["Requested creative or message change"],
                "held_fixed": ["audience", "placement", "offer", "budget"],
                "decision_rule": decision,
            })
        return Plan.model_validate(plan).model_dump()

    @staticmethod
    def _parse_plan(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
            raise

    def run_case(self, case_id: str, request: dict[str, str] | None = None) -> dict[str, Any]:
        request = request or self.toolkit.get_request(case_id)
        if not request:
            raise KeyError(case_id)
        preloaded_bundle = self.toolkit.summarize_case(case_id, request)
        evidence = _compact_evidence(preloaded_bundle)
        system = (
            "You are a careful media allocation analyst. Use only evidence available by the request's as_of cutoff. "
            "The user message contains the compact cutoff-filtered evidence bundle from the read-only evidence tool. "
            "Consider eligible scopes, ad and placement limits, completed comparisons, "
            "the primary metric, secondary guardrail, budget, and deadline. Do not credit a creative detail from a comparison "
            "that changed several elements. Inspect media only when visual content can change the recommendation. "
            "Use solve_allocation for final amounts. Keep unsupported budget unallocated. Return exactly one JSON object "
            "with fields case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, "
            "creative_recommendations_json, comparisons_json, evidence_refs_json, rationale. Every *_json field "
            "must be an array of objects; allocation objects use ad_variant_id, scope:{scope_id}, allocation_usd. "
            "Cite source IDs in evidence_refs_json. For creative_recommendations_json, return [] for pure budget-allocation, metric-discrepancy, or benchmark-only requests. Populate it only when the request explicitly asks what creative to keep, edit, make, approve, or test next, asks about a creative detail/cue/compliance check, or asks for a new creative idea. Do not put allocation rationales in creative_recommendations_json. "
            "For comparisons_json, inspect the supplied completed comparison records for this campaign. Include each relevant completed test as status=analyzed, with comparison_id, arm IDs, varied and held_fixed string arrays, and an evidence-based finding. If the request asks what to test next, whether an edit can be repeated/applied elsewhere, or to price/schedule a follow-up experiment, include a status=proposed comparison with comparison_id=null, short arm names, varied and held_fixed arrays, and a decision_rule; include explicit price/timing feasibility fields when present in the evidence/request. Leave comparisons_json=[] when neither a relevant completed comparison nor an explicit follow-up test request applies. Do not invent a comparison merely to benchmark cohorts or restate allocation results."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps({"case_id": case_id, "evidence": evidence, "instructions": "Use the supplied evidence. Always check completed comparisons for the campaign. Call inspect_creative when visual evidence could change an explicitly requested creative recommendation, solve_allocation for final amounts, and check_test_feasibility when the request has priced test terms. Keep budget allocation rationale out of creative_recommendations_json. Only propose a comparison when the request explicitly calls for a follow-up test, repeat/application test, or test pricing/scheduling. Then produce a complete plan matching the published output schema."}, ensure_ascii=False, default=str)},
        ]
        tool_log, bundle_holder = [{"tool": "get_case_evidence", "arguments": {"case_id": case_id}, "source": "preloaded read-only retrieval"}], {"bundle": preloaded_bundle}
        response = None
        for _ in range(self.max_tool_turns):
            response = self.router.chat(messages, tools=TOOL_DEFINITIONS, case_id=case_id)
            message = response.choices[0].message
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                assistant_msg["tool_calls"] = [tc.model_dump() for tc in message.tool_calls]
            messages.append(assistant_msg)
            if not message.tool_calls:
                break
            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                    result = self._handle_tool(name, args, case_id, bundle_holder, request)
                    tool_log.append({"tool": name, "arguments": args, "result": result})
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                    tool_log.append({"tool": name, "arguments": tool_call.function.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result, ensure_ascii=False, default=str)})
        if response is None:
            raise RuntimeError("No model response")
        message = response.choices[0].message
        validation_errors = []
        plan = None
        candidate_message = message
        for correction in range(2):
            try:
                data = self._parse_plan(candidate_message.content or "")
                plan = Plan.model_validate(data)
                if plan.case_id != case_id:
                    raise ValueError("case_id does not match request")
                if abs(sum(x["allocation_usd"] for x in plan.allocations_json) + plan.unallocated_budget_usd - float(request["budget_usd"])) > 0.02:
                    raise ValueError("allocations and unallocated budget do not reconcile to request budget")
                break
            except Exception as exc:
                validation_errors.append(f"{type(exc).__name__}: {exc}")
                messages.append({"role": "user", "content": f"The previous response was invalid or empty: {validation_errors[-1]}. Return only one complete JSON object with every required field and five *_json arrays of objects. Use case_id {case_id}; reconcile allocation amounts plus unallocated_budget_usd to ${float(request['budget_usd']):.2f}. Do not call tools in this response."})
                response = self.router.chat(messages, case_id=case_id)
                candidate_message = response.choices[0].message
                messages.append({"role": "assistant", "content": candidate_message.content or ""})
        if plan is None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            failure = {"case_id": case_id, "request": request, "tools": tool_log, "model": getattr(response, "model", None), "conversation": messages, "validation_errors": validation_errors}
            (self.trace_dir / f"{case_id}.failed.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
            raise RuntimeError(f"Model did not return a valid plan after two correction attempts: {validation_errors[-1]}")
        result = plan.model_dump()
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        trace = {"case_id": case_id, "request": request, "tools": tool_log, "model": getattr(response, "model", None), "conversation": messages, "final_plan": result}
        (self.trace_dir / f"{case_id}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2, default=str), encoding="utf-8", newline="\n")
        return result
