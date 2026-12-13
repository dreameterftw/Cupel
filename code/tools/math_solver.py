"""Deterministic allocation, guardrail, and proposed-test feasibility helpers."""
from __future__ import annotations

import re
from datetime import date
from typing import Any


def guardrail_passes(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    if operator in {"=", "=="}:
        return value == limit
    raise ValueError(f"Unsupported guardrail operator: {operator}")


def allocate_budget(candidates: list[dict[str, Any]], budget_usd: float, objective: str = "cost_per_outcome", quantum_usd: float = 1.0) -> dict[str, Any]:
    """Allocate each USD quantum to the best evidenced eligible placement until caps bind.

    Candidates use `ad_variant_id`, `scope_id`, `max_spend_usd`, and `primary_value`
    (lower-is-better CPA or higher-is-better net contribution per outcome).
    `guardrail` must be True; unknown guardrails are excluded conservatively.
    """
    if budget_usd < 0 or quantum_usd <= 0:
        raise ValueError("budget must be nonnegative and quantum must be positive")
    work = []
    for c in candidates:
        if not c.get("eligible", False) or c.get("guardrail") is not True:
            continue
        value = c.get("primary_value")
        cap = c.get("max_spend_usd")
        if value is None or cap is None or cap <= 0:
            continue
        if objective == "net_value" and value <= 0:
            continue
        if objective == "max_confirmed_outcomes" and value <= 0:
            continue
        work.append(c)
    if objective in {"net_value", "max_confirmed_outcomes"}:
        work.sort(key=lambda x: (-x["primary_value"], x.get("ad_variant_id", ""), x.get("scope_id", "")))
    else:
        work.sort(key=lambda x: (x["primary_value"], x.get("ad_variant_id", ""), x.get("scope_id", "")))
    remaining = round(float(budget_usd), 2)
    allocations = []
    remaining_by_id = [float(c["max_spend_usd"]) for c in work]
    scope_remaining: dict[str, float] = {}
    for c in work:
        sid = c.get("scope_id", "")
        shared_cap = float(c.get("scope_cap_usd", budget_usd))
        scope_remaining[sid] = min(scope_remaining.get(sid, shared_cap), shared_cap)
    # A deterministic greedy fill is suitable for fixed-rate historical evidence.
    for i, candidate in enumerate(work):
        sid = candidate.get("scope_id", "")
        amount = min(remaining, remaining_by_id[i], scope_remaining.get(sid, remaining))
        if amount <= 0:
            continue
        if amount >= quantum_usd:
            amount = (amount // quantum_usd) * quantum_usd
        amount = round(float(amount), 2)
        if amount <= 0:
            continue
        allocations.append({
            "ad_variant_id": candidate["ad_variant_id"],
            "scope": {"scope_id": candidate["scope_id"]},
            "allocation_usd": amount,
        })
        remaining = round(remaining - amount, 2)
        scope_remaining[sid] = round(scope_remaining.get(sid, 0.0) - amount, 2)
        if remaining < quantum_usd:
            break
    return {"allocations": allocations, "unallocated_budget_usd": round(max(remaining, 0.0), 2), "allocated_usd": round(budget_usd - remaining, 2)}


def placement_cap(scope: dict[str, Any], ad_limit: dict[str, Any] | None, budget: float) -> float:
    caps = [float(budget)]
    if scope.get("max_spend_usd") is not None:
        caps.append(float(scope["max_spend_usd"]))
    if ad_limit:
        if ad_limit.get("max_spend_usd") is not None:
            caps.append(float(ad_limit["max_spend_usd"]))
        if ad_limit.get("remaining_capacity") is not None:
            # Without a documented per-unit price, capacity cannot safely be converted to USD.
            # The caller retains it as evidence and does not treat it as a dollar cap.
            pass
    return max(0.0, min(caps))


def evaluate_test_feasibility(question: str, remaining_budget_usd: float, as_of: str, decision_deadline: str | None = None) -> dict[str, Any]:
    """Estimate only explicit price terms; surface uncertainty when test costs are absent."""
    prices = []
    for match in re.finditer(r"\$\s*([\d,]+(?:\.\d{1,2})?)", question):
        amount = float(match.group(1).replace(",", ""))
        context = question[max(0, match.start() - 30):match.end() + 48].lower()
        if not re.search(r"\b(?:test|testing|arm|one[- ]time|setup fee|test fee|price|priced|cost)\b", context):
            continue
        trailing = question[match.end():match.end() + 24].lower()
        multiplier = 2 if re.match(r"\s*(?:per|each)\s+arm\b", trailing) else 1
        prices.append(amount * multiplier)
    if not prices:
        return {"estimated_cost_usd": None, "available_for_test_usd": round(remaining_budget_usd, 2), "fits_budget": None, "status": "no explicit prices"}
    # Usually each arm is priced explicitly; summing is conservative and includes fixed fees.
    total = round(sum(prices), 2)
    result = {"estimated_cost_usd": total, "available_for_test_usd": round(remaining_budget_usd, 2), "fits_budget": total <= remaining_budget_usd, "status": "estimated from explicit dollar amounts"}
    durations = []
    for match in re.finditer(r"(\d+)\s*(?:calendar\s+)?days?", question, flags=re.I):
        context = question[max(0, match.start() - 32):match.end() + 32].lower()
        if re.search(r"test|delivery|report|settle|result|window", context):
            durations.append(int(match.group(1)))
    if decision_deadline and durations:
        available_days = (date.fromisoformat(decision_deadline) - date.fromisoformat(as_of)).days
        result["estimated_days"] = sum(durations)
        result["fits_deadline"] = sum(durations) <= available_days
    return result
