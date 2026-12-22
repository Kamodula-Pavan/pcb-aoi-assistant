import io

import cv2
from fastapi.testclient import TestClient

import copilot.api as api
from copilot.llm import ScriptedLLM

client = TestClient(api.app)


def png(path):
    ok, buf = cv2.imencode(".png", cv2.imread(path, 0))
    return io.BytesIO(buf.tobytes())


def test_health_and_index():
    assert client.get("/api/health").json()["ok"]
    assert "PCB-AOI Assistant" in client.get("/").text


def test_inspect_upload_then_report():
    r = client.post("/api/inspect", files={"test": ("t.png", png("tests/fixtures/test.png")),
                                           "template": ("r.png", png("tests/fixtures/ref.png"))})
    assert r.status_code == 200
    j = r.json()
    assert j["defects"]
    d = j["defects"][0]
    scripted = ScriptedLLM([{"defect_type": d["label"], "visual_evidence": "x", "copper_change": "missing",
                             "severity": "critical", "recommended_action": "Hold.", "confidence": "high"}])
    old = api.llm
    api.llm = scripted
    try:
        rr = client.post("/api/report", json={"inspection_id": j["inspection_id"], "box": d["box"],
                                              "label": d["label"], "score": d["score"], "evidence": d["evidence"]})
    finally:
        api.llm = old
    assert rr.status_code == 200 and rr.json()["valid"]


def test_ask_without_model_server_falls_back_to_search():
    j = client.post("/api/ask", json={"question": "How do I rework a short?"}).json()
    assert j["answer"] is None and j["sources"]


def test_bad_upload_rejected():
    r = client.post("/api/inspect", data={"sample": "nope"})
    assert r.status_code == 404
