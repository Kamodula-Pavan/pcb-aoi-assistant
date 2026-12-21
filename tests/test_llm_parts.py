
import numpy as np

from copilot.assistant import Assistant
from copilot.crops import make_panel
from copilot.llm import ScriptedLLM
from copilot.reporter import VARIANTS, describe_evidence, generate_report, load_prompt
from copilot.retrieval import Retriever, tokenize
from copilot.store import Store

GOOD = {"defect_type": "short", "visual_evidence": "Red copper bridges two traces.", "copper_change": "added",
        "severity": "critical", "recommended_action": "Hold the board.", "confidence": "high"}


def panel():
    a = np.zeros((100, 100), np.uint8)
    a[40:50] = 255
    return make_panel(a, a, (30, 30, 60, 60))


def test_panel_is_png():
    assert panel()[:8] == b"\x89PNG\r\n\x1a\n"


def test_all_prompts_exist_and_v4_has_slots():
    for v in VARIANTS:
        assert load_prompt(v)
    assert "{evidence}" in load_prompt("v4_reference_detector")


def test_report_valid_and_invalid():
    llm = ScriptedLLM([GOOD, "not json", {**GOOD, "defect_type": "scratch"}])
    assert generate_report(llm, panel(), "v4_reference_detector", "short", 0.9, {"added_px": 40}).valid
    assert not generate_report(llm, panel(), "v1_basic").valid
    assert not generate_report(llm, panel(), "v1_basic").valid  # type outside the schema
    assert llm.calls[0]["schema"]["properties"]["defect_type"]
    assert "added copper pixels: 40" in llm.calls[0]["messages"][0]["content"]


def test_evidence_text():
    t = describe_evidence({"added_px": 0, "missing_px": 30, "cc_delta": 1})
    assert "more than the reference" in t


def test_tokenize_mixed_language():
    toks = tokenize("Short 短路處理")
    assert "short" in toks and "短路" in toks


def store(tmp_path):
    s = Store(tmp_path / "log.sqlite")
    s.add_inspection("a", "L1", "day", "2026-12-01T08:00", [{"box": [0, 0, 5, 5], "label": "short", "score": 0.9}])
    s.add_inspection("b", "L2", "night", "2026-12-01T20:00", [{"box": [0, 0, 5, 5], "label": "open", "score": 0.9},
                                                             {"box": [9, 9, 15, 15], "label": "short", "score": 0.8}])
    return s


def test_store_stats_and_filters(tmp_path):
    s = store(tmp_path)
    assert s.stats("short")[0]["defects"] == 2
    assert s.stats(line="L1")[0]["boards_inspected"] == 1
    assert s.stats(group_by="line")[0]["group"] == "L2"
    assert s.stats("short'; DROP TABLE defects;--")[0]["defects"] == 0  # values are bound, never pasted
    assert s.stats()[0]["defects"] == 3


def test_assistant_uses_log_and_drops_invented_citations(tmp_path):
    plan = {"needs_procedures": False, "needs_log": True, "defect_type": "short", "line": "any",
            "group_by": "none", "search_query": ""}
    answer = {"answer": "There are 2 shorts.", "citations": ["LOG-1", "SOP-99.1"], "insufficient_evidence": False}
    llm = ScriptedLLM([plan, answer])
    r = Assistant(llm, store(tmp_path), Retriever()).ask("How many shorts?")
    assert r.citations == ["LOG-1"] and r.dropped_citations == ["SOP-99.1"]
    assert '"defects": 2' in llm.calls[1]["messages"][0]["content"]


def test_assistant_procedure_route(tmp_path):
    plan = {"needs_procedures": True, "needs_log": False, "defect_type": "any", "line": "any",
            "group_by": "none", "search_query": "short rework scalpel"}
    answer = {"answer": "Remove it with a scalpel.", "citations": ["SOP-03.3"], "insufficient_evidence": False}
    llm = ScriptedLLM([plan, answer])
    r = Assistant(llm, store(tmp_path), Retriever()).ask("How do I fix a short?")
    assert "SOP-03.3" in r.evidence_ids and r.citations == ["SOP-03.3"]


def test_assistant_bad_plan_falls_back_to_search(tmp_path):
    llm = ScriptedLLM(["{broken", {"answer": "x", "citations": [], "insufficient_evidence": True}])
    r = Assistant(llm, store(tmp_path), Retriever()).ask("What is a false call?")
    assert r.plan["needs_procedures"] and r.insufficient_evidence
