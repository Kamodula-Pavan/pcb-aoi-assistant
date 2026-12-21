"""VLM defect reports: one structured report per finding."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from .schema import DefectReport, schema_of

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
VARIANTS = ["v1_basic", "v2_definitions", "v3_reference", "v4_reference_detector"]
SCHEMA = schema_of(DefectReport)


def load_prompt(variant: str) -> str:
    return (PROMPT_DIR / f"{variant}.txt").read_text(encoding="utf-8")


def describe_evidence(ev: dict) -> str:
    """Turn detector features into short plain sentences for the prompt."""
    lines = [f"- added copper pixels: {int(ev.get('added_px', 0))}",
             f"- missing copper pixels: {int(ev.get('missing_px', 0))}"]
    cc = int(ev.get("cc_delta", 0))
    if cc > 0:
        lines.append(f"- copper pieces in the box: {cc} more than the reference (something was cut)")
    elif cc < 0:
        lines.append(f"- copper pieces in the box: {-cc} fewer than the reference (something was joined)")
    else:
        lines.append("- copper pieces in the box: same count as the reference")
    hd = int(ev.get("hole_delta", 0))
    if hd:
        lines.append(f"- enclosed holes or gaps: {'+' if hd > 0 else ''}{hd} compared with the reference")
    return "\n".join(lines)


@dataclass
class ReportResult:
    report: DefectReport | None
    raw: str
    valid: bool
    seconds: float
    error: str = ""


def generate_report(llm, panel_png: bytes, variant: str = "v4_reference_detector",
                    detector_label: str = "", detector_score: float = 0.0,
                    evidence: dict | None = None) -> ReportResult:
    prompt = load_prompt(variant)
    if "{evidence}" in prompt:
        prompt = prompt.format(evidence=describe_evidence(evidence or {}),
                               detector_label=detector_label, detector_score=f"{detector_score:.2f}")
    res = llm.chat([{"role": "user", "content": prompt}], images=[panel_png], schema=SCHEMA)
    try:
        rep = DefectReport.model_validate(json.loads(res.text))
        return ReportResult(rep, res.text, True, res.seconds)
    except (json.JSONDecodeError, ValidationError) as e:
        return ReportResult(None, res.text, False, res.seconds, str(e)[:300])
