"""Validated submission row structures."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Allocation(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: dict[str, Any]
    allocation_usd: float = Field(ge=0)


class Plan(BaseModel):
    model_config = ConfigDict(extra="allow")
    case_id: str
    allocations_json: list[dict[str, Any]]
    unallocated_budget_usd: float = Field(ge=0)
    decision_metrics_json: list[dict[str, Any]]
    creative_recommendations_json: list[dict[str, Any]]
    comparisons_json: list[dict[str, Any]]
    evidence_refs_json: list[dict[str, Any]]
    rationale: str

    @field_validator("unallocated_budget_usd")
    @classmethod
    def round_budget(cls, value):
        if not float(value) < float("inf"):
            raise ValueError("must be a finite number")
        return round(float(value), 2)

    @field_validator("allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json")
    @classmethod
    def require_object_arrays(cls, value):
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise ValueError("must be an array of objects")
        return value

    @field_validator("allocations_json")
    @classmethod
    def validate_allocations(cls, value):
        for item in value:
            if not isinstance(item.get("ad_variant_id"), str) or not isinstance(item.get("scope"), dict) or not isinstance(item["scope"].get("scope_id"), str):
                raise ValueError("each allocation needs ad_variant_id and scope.scope_id")
            amount = float(item.get("allocation_usd", -1))
            if amount < 0 or amount == float("inf"):
                raise ValueError("allocation_usd must be finite and nonnegative")
        return value

    @classmethod
    def parse_output(cls, data: dict[str, Any]) -> "Plan":
        return cls.model_validate(data)
