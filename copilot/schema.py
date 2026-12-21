"""Structured outputs. Every model answer is forced into one of these schemas,
so the app never parses free text and can reject anything that does not fit."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DefectType = Literal["open", "short", "mousebite", "spur", "spurious_copper", "pin_hole", "not_a_defect"]


class DefectReport(BaseModel):
    defect_type: DefectType
    visual_evidence: str = Field(description="What in the image supports the type, in one or two sentences")
    copper_change: Literal["added", "missing", "both", "none"]
    severity: Literal["minor", "major", "critical"]
    recommended_action: str = Field(description="Next step for the operator, one sentence")
    confidence: Literal["low", "medium", "high"]


class Plan(BaseModel):
    needs_procedures: bool
    needs_log: bool
    defect_type: DefectType | Literal["any"] = "any"
    line: str = Field(default="any", description="Production line such as L1, or 'any'")
    group_by: Literal["none", "defect_type", "line", "shift", "day"] = "none"
    search_query: str = Field(default="", description="Keywords for the procedure search")


class Answer(BaseModel):
    answer: str
    citations: list[str] = Field(description="IDs of the sources used, such as P3 or L1")
    insufficient_evidence: bool


def schema_of(model: type[BaseModel]) -> dict:
    s = model.model_json_schema()
    s["additionalProperties"] = False
    return s
