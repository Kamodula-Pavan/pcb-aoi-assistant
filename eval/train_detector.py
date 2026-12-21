"""Train the defect classifier on DeepPCB trainval and pick the score threshold
on a held-out 20% validation split. The test split is never touched here.

python eval/train_detector.py --data data_deeppcb --out models/detector.joblib
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier

from copilot.data import iou, load_split
from copilot.detect import Detector, candidates, feature_matrix
from copilot.metrics import best_threshold, evaluate


def rows_for(sample):
    test, template = sample.load()
    boxes = candidates(test, template)
    X = feature_matrix(test, template, boxes)
    y = np.zeros(len(boxes), int)
    if len(boxes) and len(sample.boxes):
        m = iou(boxes, sample.boxes)
        hit = m.max(1) > 0.33
        y[hit] = sample.labels[m.argmax(1)[hit]]
    return X, y


def build(samples, jobs):
    out = Parallel(n_jobs=jobs)(delayed(rows_for)(s) for s in samples)
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def make_model(seed=0):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight=None, random_state=seed)


def predict_all(det, samples, jobs):
    def one(s):
        t, r = s.load()
        d = det.predict(t, r)
        from copilot.data import NAME_TO_ID
        return (np.array([x.box for x in d]).reshape(-1, 4),
                np.array([NAME_TO_ID[x.label] for x in d], int),
                np.array([x.score for x in d]))
    return Parallel(n_jobs=jobs, prefer="threads")(delayed(one)(s) for s in samples)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_deeppcb")
    ap.add_argument("--out", default="models/detector.joblib")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    t0 = time.time()
    samples = load_split(a.data, "trainval")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(samples))
    val = [samples[i] for i in idx[:200]]
    train = [samples[i] for i in idx[200:]]
    Xtr, ytr = build(train, a.jobs)
    print(f"train rows {len(ytr)}, class counts {np.bincount(ytr)}")
    model = make_model().fit(Xtr, ytr)
    preds = predict_all(Detector(model), val, a.jobs)
    gts = [(s.boxes, s.labels) for s in val]
    thr = best_threshold(preds, gts)
    vres = evaluate(preds, gts, 0.33, thr)
    print(f"validation: threshold {thr}, mAP {vres['mAP']:.4f}, F {vres['f_score']:.4f}")
    Xv, yv = build(val, a.jobs)
    final = make_model().fit(np.concatenate([Xtr, Xv]), np.concatenate([ytr, yv]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, a.out)
    meta = {"score_threshold": thr, "validation": vres, "train_images": len(samples),
            "train_rows": int(len(ytr) + len(yv)), "seconds": round(time.time() - t0, 1)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "validation"}, indent=2))


if __name__ == "__main__":
    main()
