"""Score the detector on the DeepPCB test split (500 images) with the official
rule (IoU > 0.33, same class) and the stricter IoU > 0.5, and time it on CPU.

python eval/score_detector.py --data data_deeppcb --model models/detector.joblib
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from copilot.data import NAME_TO_ID, load_split
from copilot.detect import Detector
from copilot.metrics import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_deeppcb")
    ap.add_argument("--model", default="models/detector.joblib")
    ap.add_argument("--out", default="eval/results/detector_test.json")
    a = ap.parse_args()
    det = Detector.load(a.model)
    thr = json.loads(Path(a.model).with_suffix(".json").read_text())["score_threshold"]
    samples = load_split(a.data, "test")
    preds, gts, times = [], [], []
    for s in samples:
        t, r = s.load()
        t0 = time.perf_counter()
        d = det.predict(t, r)
        times.append((time.perf_counter() - t0) * 1000)
        preds.append((np.array([x.box for x in d]).reshape(-1, 4),
                      np.array([NAME_TO_ID[x.label] for x in d], int),
                      np.array([x.score for x in d])))
        gts.append((s.boxes, s.labels))
    res = {
        "images": len(samples),
        "official_iou_0.33": evaluate(preds, gts, 0.33, thr),
        "strict_iou_0.5": evaluate(preds, gts, 0.5, thr),
        "cpu_ms_per_image": {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))},
        "cpu": platform.processor() or platform.machine(),
        "threshold_from": "validation split of trainval",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    o, s5 = res["official_iou_0.33"], res["strict_iou_0.5"]
    print(f"IoU>0.33  mAP {o['mAP']:.4f}  P {o['precision']:.4f}  R {o['recall']:.4f}  F {o['f_score']:.4f}")
    print(f"IoU>0.5   mAP {s5['mAP']:.4f}  P {s5['precision']:.4f}  R {s5['recall']:.4f}  F {s5['f_score']:.4f}")
    print("AP per class (0.33):", {k: round(v, 4) for k, v in o["AP"].items()})
    print("CPU ms/image:", res["cpu_ms_per_image"])


if __name__ == "__main__":
    main()
