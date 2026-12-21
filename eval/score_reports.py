"""Score VLM defect reports against DeepPCB ground truth, for each prompt variant.

Test set (fixed seed): N real defects per class from the DeepPCB test split,
plus N detector candidates that match no ground truth (true label
not_a_defect), so the model is also tested on rejecting false alarms.

For every variant: schema-valid rate, accuracy, per-class accuracy, median
latency. For v4 (which sees the detector's guess) also: how often the VLM
fixed a wrong detector label and how often it broke a right one.

python eval/score_reports.py --model qwen3-vl:8b-instruct-q4_K_M --per-class 25
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from copilot.crops import make_panel
from copilot.data import CLASSES, iou, load_split
from copilot.detect import FEATURE_NAMES, Detector, candidates, feature_matrix
from copilot.llm import LLMClient
from copilot.reporter import VARIANTS, generate_report


def build_set(data: str, model_path: str, per_class: int, seed: int = 0) -> list[dict]:
    det = Detector.load(model_path)
    rng = np.random.default_rng(seed)
    samples = load_split(data, "test")
    rng.shuffle(samples)
    want = {name: per_class for name in list(CLASSES.values()) + ["not_a_defect"]}
    items = []
    for s in samples:
        if not any(want.values()):
            break
        t, r = s.load()
        boxes = candidates(t, r)
        if not len(boxes):
            continue
        m = iou(boxes, s.boxes) if len(s.boxes) else np.zeros((len(boxes), 0))
        X = feature_matrix(t, r, boxes)
        P = det.model.predict_proba(X)
        ids = list(det.model.classes_)
        for i, b in enumerate(boxes):
            best = m[i].max() if m.shape[1] else 0
            if best > 0.5:
                truth = CLASSES[int(s.labels[m[i].argmax()])]
            elif best < 0.05:
                truth = "not_a_defect"
            else:
                continue
            if want[truth] <= 0:
                continue
            p = P[i]
            guess = max((c for c in ids if c != 0), key=lambda c: p[ids.index(c)])
            score = 1 - p[ids.index(0)]
            items.append({"image": s.name, "box": [int(v) for v in b], "truth": truth,
                          "detector_label": CLASSES[guess] if score >= 0.5 else "not_a_defect",
                          "detector_score": float(score),
                          "evidence": dict(zip(FEATURE_NAMES, map(float, X[i]))),
                          "_t": s.test_path, "_r": s.template_path})
            want[truth] -= 1
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--data", default="data_deeppcb")
    ap.add_argument("--detector", default="models/detector.joblib")
    ap.add_argument("--per-class", type=int, default=25)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    import cv2
    llm = LLMClient(a.model, a.backend, a.base_url)
    items = build_set(a.data, a.detector, a.per_class)
    print(f"{len(items)} findings")
    panels = []
    for it in items:
        t = cv2.imread(str(it["_t"]), 0)
        r = cv2.imread(str(it["_r"]), 0)
        panels.append(make_panel(t, r, it["box"]))
    labels = list(CLASSES.values()) + ["not_a_defect"]
    det_acc = sum(it["detector_label"] == it["truth"] for it in items) / len(items)
    results = {"model": llm.model, "n": len(items), "detector_accuracy_same_set": round(det_acc, 4), "variants": {}}
    rows = []
    for v in a.variants.split(","):
        preds, valid, secs = [], 0, []
        for it, png in zip(items, panels):
            try:
                rr = generate_report(llm, png, v, it["detector_label"], it["detector_score"], it["evidence"])
            except Exception as e:  # keep going if one call times out
                from copilot.reporter import ReportResult
                rr = ReportResult(None, f"error: {e}", False, 0.0)
            if len(preds) % 10 == 0:
                print(f"  {v}: {len(preds)}/{len(items)}", flush=True)
            secs.append(rr.seconds)
            valid += rr.valid
            pred = rr.report.defect_type if rr.valid else "invalid"
            preds.append(pred)
            rows.append({"variant": v, "image": it["image"], "box": it["box"], "truth": it["truth"],
                         "detector": it["detector_label"], "pred": pred,
                         "report": rr.report.model_dump() if rr.valid else rr.raw[:400]})
        acc = sum(p == it["truth"] for p, it in zip(preds, items)) / len(items)
        per = {c: round(sum(p == c for p, it in zip(preds, items) if it["truth"] == c) /
                        max(1, sum(it["truth"] == c for it in items)), 4) for c in labels}
        entry = {"valid_json": round(valid / len(items), 4), "accuracy": round(acc, 4),
                 "macro_accuracy": round(float(np.mean(list(per.values()))), 4), "per_class": per,
                 "median_seconds": round(statistics.median(secs), 2)}
        if "detector" in v:
            entry["fixed_detector"] = sum(p == it["truth"] != it["detector_label"] for p, it in zip(preds, items))
            entry["broke_detector"] = sum(it["detector_label"] == it["truth"] != p for p, it in zip(preds, items))
        results["variants"][v] = entry
        print(v, json.dumps(entry))
    tag = llm.model.replace(":", "_").replace("/", "_")
    out = Path(f"eval/results/reports_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**results, "rows": rows}, indent=2))
    print(f"detector on the same findings: {det_acc:.2%}")


if __name__ == "__main__":
    main()
