"""DeepPCB benchmark metrics: a detection is correct when IoU with an unmatched
ground-truth box of the same class exceeds the threshold (0.33 in the
official benchmark). AP is VOC all-point interpolated."""
from __future__ import annotations

import numpy as np

from .data import CLASSES, iou


def match(preds, gts, thr):
    """preds: list per image of (boxes, labels, scores); gts: list of (boxes, labels).
    Returns per-class arrays of (score, is_tp) and gt counts."""
    per_class = {c: [] for c in CLASSES}
    n_gt = {c: 0 for c in CLASSES}
    for (pb, pl, ps), (gb, gl) in zip(preds, gts):
        for c in CLASSES:
            g = gb[gl == c]
            n_gt[c] += len(g)
            m = pl == c
            b, s = pb[m], ps[m]
            order = np.argsort(-s)
            used = np.zeros(len(g), bool)
            ious = iou(b, g)
            for i in order:
                tp = False
                if len(g):
                    cand = np.where(~used & (ious[i] > thr))[0]
                    if len(cand):
                        j = cand[np.argmax(ious[i, cand])]
                        used[j] = True
                        tp = True
                per_class[c].append((s[i], tp))
    return per_class, n_gt


def average_precision(rows, n_gt):
    if n_gt == 0:
        return float("nan")
    if not rows:
        return 0.0
    rows = sorted(rows, key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in rows])
    fp = np.cumsum([not r[1] for r in rows])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds, gts, thr=0.33, score_threshold=0.5) -> dict:
    per_class, n_gt = match(preds, gts, thr)
    ap = {CLASSES[c]: average_precision(per_class[c], n_gt[c]) for c in CLASSES}
    allrows = [r for c in CLASSES for r in per_class[c]]
    kept = [r for r in allrows if r[0] >= score_threshold]
    tp = sum(r[1] for r in kept)
    fp = len(kept) - tp
    total = sum(n_gt.values())
    p = tp / max(tp + fp, 1)
    r = tp / max(total, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return {"iou": thr, "score_threshold": score_threshold, "mAP": float(np.nanmean(list(ap.values()))),
            "AP": ap, "precision": p, "recall": r, "f_score": f,
            "tp": int(tp), "fp": int(fp), "fn": int(total - tp), "n_gt": int(total)}


def best_threshold(preds, gts, thr=0.33) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    fs = [evaluate(preds, gts, thr, t)["f_score"] for t in grid]
    return float(grid[int(np.argmax(fs))])
