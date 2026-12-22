"""FastAPI service and web UI.

uvicorn copilot.api:app --port 8765
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .assistant import Assistant
from .crops import make_panel
from .data import load_split
from .detect import Detector
from .llm import LLMClient
from .pipeline import Inspector
from .reporter import VARIANTS, generate_report
from .retrieval import Retriever
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("COPILOT_DATA", ROOT / "data_deeppcb"))
MODEL = Path(os.getenv("COPILOT_DETECTOR", ROOT / "models" / "detector.joblib"))

app = FastAPI(title="PCB-AOI Assistant", version="0.2.0")
store = Store(os.getenv("COPILOT_DB", ROOT / "data" / "defect_log.sqlite"))
detector = Detector.load(str(MODEL))
threshold = json.loads(MODEL.with_suffix(".json").read_text())["score_threshold"]
llm = LLMClient()
retriever = Retriever()
inspector = Inspector(detector, threshold, store, llm)
assistant = Assistant(llm, store, retriever)
_images: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_samples = {s.name: s for s in load_split(DATA, "test")[:40]} if (DATA / "PCBData").exists() else {}


def _read(upload: UploadFile) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(upload.file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(400, f"cannot read {upload.filename}")
    return img


@app.get("/api/health")
def health():
    return {"ok": True, "model": llm.model, "backend": llm.backend, "samples": len(_samples)}


@app.get("/api/samples")
def samples():
    return sorted(_samples)


@app.get("/api/samples/{name}/{kind}.png")
def sample_image(name: str, kind: str):
    s = _samples.get(name)
    if not s or kind not in ("test", "template"):
        raise HTTPException(404)
    t, r = s.load()
    ok, buf = cv2.imencode(".png", t if kind == "test" else r)
    return Response(buf.tobytes(), media_type="image/png")


@app.post("/api/inspect")
def inspect(sample: str = Form(""), line: str = Form("L1"), shift: str = Form("day"),
            test: UploadFile | None = File(None), template: UploadFile | None = File(None)):
    if sample:
        if sample not in _samples:
            raise HTTPException(404, "unknown sample")
        t, r = _samples[sample].load()
    elif test and template:
        t, r = _read(test), _read(template)
        if t.shape != r.shape:
            raise HTTPException(400, "tested and reference images must have the same size")
    else:
        raise HTTPException(400, "give a sample name or both images")
    out = inspector.inspect(t, r, sample or (test.filename if test else "upload"), line, shift)
    _images[out["inspection_id"]] = (t, r)
    return out


class ReportReq(BaseModel):
    inspection_id: int
    box: list[int]
    label: str
    score: float
    evidence: dict = {}
    variant: str = "v4_reference_detector"


@app.post("/api/report")
def report(req: ReportReq):
    if req.inspection_id not in _images:
        raise HTTPException(404, "inspection images are no longer in memory")
    if req.variant not in VARIANTS:
        raise HTTPException(400, "unknown prompt variant")
    t, r = _images[req.inspection_id]
    try:
        rr = generate_report(llm, make_panel(t, r, req.box), req.variant, req.label, req.score, req.evidence)
    except Exception as e:  # model server down
        raise HTTPException(503, f"model server not reachable: {e}") from e
    return {"valid": rr.valid, "report": rr.report.model_dump() if rr.valid else None,
            "raw": None if rr.valid else rr.raw, "seconds": round(rr.seconds, 2), "model": llm.model}


@app.get("/api/panel/{iid}")
def panel(iid: int, x1: int, y1: int, x2: int, y2: int):
    if iid not in _images:
        raise HTTPException(404)
    t, r = _images[iid]
    return Response(make_panel(t, r, (x1, y1, x2, y2)), media_type="image/png")


class AskReq(BaseModel):
    question: str


@app.post("/api/ask")
def ask(req: AskReq):
    try:
        r = assistant.ask(req.question)
    except Exception as e:
        hits = retriever.search(req.question, 3)
        return {"answer": None, "error": f"model server not reachable ({type(e).__name__}); showing search results only",
                "sources": [{"id": c.id, "title": c.title, "text": c.text} for c in hits]}
    by_id = {c.id: c for c in retriever.chunks}
    sources = [{"id": cid, "title": by_id[cid].title, "text": by_id[cid].text} if cid in by_id
               else {"id": cid, "title": "Defect log (simulated demo data)", "text": ""} for cid in r.citations]
    return {"answer": r.answer, "citations": r.citations, "insufficient_evidence": r.insufficient_evidence,
            "dropped_citations": r.dropped_citations, "plan": r.plan, "sources": sources,
            "seconds": round(r.seconds, 2)}


@app.get("/api/log")
def log(group_by: str = "defect_type"):
    return {"recent": store.recent(15), "stats": store.stats(group_by=group_by), "range": store.date_range()}


@app.get("/api/results")
def results():
    out = {}
    for p in sorted((ROOT / "eval" / "results").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        d.pop("rows", None)
        out[p.stem] = d
    return out


app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
