"""Question answering over procedures and the defect log, with citations.

Three steps, each with a structured output:
1. plan: the LLM decides whether it needs procedures, the log, or both, and
   fills a whitelisted filter (defect type, line, grouping). No free SQL.
2. gather: the retriever returns procedure chunks; the store returns counts.
   Each piece of evidence gets an ID such as SOP-03.4 or LOG-1.
3. answer: the LLM answers only from that evidence and lists the IDs it used.
   IDs that were not provided are removed and flagged, so a made-up source
   never reaches the user.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from .retrieval import Retriever
from .schema import Answer, Plan, schema_of
from .store import Store

PLAN_PROMPT = """You route questions for a PCB inspection assistant. Tools available:
- procedures: written rules for defect types, severity, rework, escalation, false calls (English and Chinese).
- log: a database of inspections with columns defect_type (open, short, mousebite, spur, spurious_copper, pin_hole), line (L1, L2, L3), shift (day, night) and day.
Set needs_log for questions about counts, trends or which line/shift/day has most defects.
Set needs_procedures for questions about what to do, why, rules, severity or causes.
Use group_by when the question compares lines, shifts, days or defect types.
search_query: short English keywords for the procedure search (translate Chinese questions).
Question: {question}"""

ANSWER_PROMPT = """Answer the question using only the evidence below. Each piece of evidence starts with its ID in square brackets.
Rules:
- Use only facts from the evidence. If the evidence does not answer the question, say so and set insufficient_evidence to true.
- List in citations the IDs you used, exactly as written, for example SOP-03.4 or LOG-1.
- Give numbers exactly as they appear in the evidence.
- Answer in the same language as the question. Keep it under 80 words.

Evidence:
{evidence}

Question: {question}"""


@dataclass
class AssistantResult:
    answer: str
    citations: list[str]
    insufficient_evidence: bool
    plan: dict
    evidence_ids: list[str]
    dropped_citations: list[str] = field(default_factory=list)
    valid_json: bool = True
    seconds: float = 0.0


class Assistant:
    def __init__(self, llm, store: Store, retriever: Retriever | None = None, k: int = 4):
        self.llm, self.store, self.retriever, self.k = llm, store, retriever or Retriever(), k

    def plan(self, question: str) -> tuple[Plan, float]:
        r = self.llm.chat([{"role": "user", "content": PLAN_PROMPT.format(question=question)}],
                          schema=schema_of(Plan), max_tokens=200)
        try:
            return Plan.model_validate(json.loads(r.text)), r.seconds
        except (json.JSONDecodeError, ValidationError):
            return Plan(needs_procedures=True, needs_log=False, search_query=question), r.seconds

    def gather(self, question: str, plan: Plan) -> dict[str, str]:
        ev: dict[str, str] = {}
        if plan.needs_procedures or not plan.needs_log:
            for c in self.retriever.search(plan.search_query or question, self.k):
                ev[c.id] = f"{c.title}: {c.text}"
        if plan.needs_log:
            rows = self.store.stats(plan.defect_type, plan.line, plan.group_by)
            first, last = self.store.date_range()
            desc = (f"Defect log (simulated demo data, {first[:10]} to {last[:10]}), filter defect_type="
                    f"{plan.defect_type}, line={plan.line}, grouped by {plan.group_by}: ")
            ev["LOG-1"] = desc + "; ".join(json.dumps(r) for r in rows)
        return ev

    def ask(self, question: str) -> AssistantResult:
        plan, t1 = self.plan(question)
        ev = self.gather(question, plan)
        evidence = "\n".join(f"[{k}] {v}" for k, v in ev.items())
        r = self.llm.chat([{"role": "user", "content": ANSWER_PROMPT.format(evidence=evidence, question=question)}],
                          schema=schema_of(Answer), max_tokens=400)
        try:
            a = Answer.model_validate(json.loads(r.text))
        except (json.JSONDecodeError, ValidationError):
            return AssistantResult(r.text, [], True, plan.model_dump(), list(ev), valid_json=False,
                                   seconds=t1 + r.seconds)
        kept = [c for c in a.citations if c in ev]
        dropped = [c for c in a.citations if c not in ev]
        return AssistantResult(a.answer, kept, a.insufficient_evidence, plan.model_dump(), list(ev),
                               dropped, True, t1 + r.seconds)
