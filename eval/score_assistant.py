"""Score the assistant on the 50-question set. Needs a running model server.

Measures, per question kind and language:
- valid: the answer came back as schema-valid JSON
- routed: the plan used the right source (log vs procedures) and filters
- correct: procedure answers contain the required facts; log answers contain
  the number (or top group) computed from the database; unanswerable
  questions are declined
- cited: the answer cites a source that actually holds the fact
- invented_citations: citation IDs the model made up (removed before display)

python eval/score_assistant.py --model qwen3-vl:8b-instruct-q4_K_M
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from copilot.assistant import Assistant
from copilot.llm import LLMClient
from copilot.store import Store


def has_all(text: str, groups: list[str]) -> bool:
    t = text.lower()
    return all(any(alt.lower() in t for alt in g.split("|")) for g in groups)


def expected_log(store: Store, q: dict) -> tuple[str, list[str]]:
    f = q["filter"]
    rows = store.stats(f["defect_type"], f["line"], f["group_by"])
    if f["group_by"] == "none":
        return "number", [str(rows[0][q.get("expect_field", "defects")])]
    return "group", [str(rows[0]["group"]).replace("_", " "), str(rows[0]["group"])]


def score(q: dict, r, store: Store) -> dict:
    row = {"id": q["id"], "kind": q["kind"], "lang": q["lang"], "valid": r.valid_json,
           "invented_citations": len(r.dropped_citations), "seconds": round(r.seconds, 2),
           "answer": r.answer, "citations": r.citations, "plan": r.plan}
    p = r.plan
    if q["kind"] == "procedure":
        row["routed"] = bool(p.get("needs_procedures"))
        row["correct"] = (not r.insufficient_evidence) and has_all(r.answer, q["keywords"])
        row["cited"] = any(c.split(".")[0] in q["expect_docs"] for c in r.citations)
    elif q["kind"] == "log":
        f = q["filter"]
        row["routed"] = bool(p.get("needs_log")) and all(
            p.get(k, "any") == v for k, v in f.items() if not (k == "group_by" and v == "none"))
        kind, want = expected_log(store, q)
        nums = re.findall(r"\d+", r.answer.replace(",", ""))
        row["correct"] = (want[0] in nums) if kind == "number" else any(w.lower() in r.answer.lower() for w in want)
        row["expected"] = want[0]
        row["cited"] = "LOG-1" in r.citations
    else:
        row["routed"] = True
        row["correct"] = bool(r.insufficient_evidence)
        row["cited"] = True
    return row


def summarize(rows: list[dict]) -> dict:
    out = {}
    groups = {"all": rows}
    for k in ("procedure", "log", "unanswerable"):
        groups[k] = [r for r in rows if r["kind"] == k]
    for lang in ("en", "zh"):
        groups[f"lang_{lang}"] = [r for r in rows if r["lang"] == lang]
    for name, g in groups.items():
        if not g:
            continue
        out[name] = {"n": len(g), **{m: round(sum(bool(r[m]) for r in g) / len(g), 4)
                                     for m in ("valid", "routed", "correct", "cited")}}
    out["invented_citations_total"] = sum(r["invented_citations"] for r in rows)
    out["median_seconds"] = statistics.median(r["seconds"] for r in rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--db", default="data/defect_log.sqlite")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    a = ap.parse_args()
    llm = LLMClient(a.model, a.backend, a.base_url)
    store = Store(a.db)
    bot = Assistant(llm, store)
    qs = [json.loads(line) for line in Path(a.questions).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for q in qs:
        try:
            res = bot.ask(q["question"])
        except Exception as e:  # keep going if one call times out
            from copilot.assistant import AssistantResult
            res = AssistantResult(f"error: {e}", [], False, {}, [], valid_json=False)
        rows.append(score(q, res, store))
        print(f"{q['id']} {q['kind']:12s} correct={rows[-1]['correct']} cited={rows[-1]['cited']}")
    summary = summarize(rows)
    tag = llm.model.replace(":", "_").replace("/", "_")
    out = Path(f"eval/results/assistant_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": llm.model, "backend": llm.backend, "summary": summary, "rows": rows},
                              ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
