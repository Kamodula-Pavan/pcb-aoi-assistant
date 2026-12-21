"""Reference-comparison PCB defect detector.

Automated optical inspection compares each board with a known-good reference.
This detector does the same in two stages:

1. Candidates: pixels where the tested board and its aligned template differ,
   cleaned with morphology and grouped into regions.
2. Classification: a gradient-boosted classifier labels each region as one of
   six defect types or as a false alarm, using features that describe *how*
   the copper changed (added or missing copper, connectivity change, holes).

Stage 2 is what turns a raw difference map into named defects with a score.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .data import CLASSES

MIN_SIDE = 32  # DeepPCB boxes are rarely smaller than ~26 px a side
PAD = 6


@dataclass
class Defect:
    box: tuple[int, int, int, int]
    label: str
    score: float
    probs: dict[str, float] = field(default_factory=dict)
    features: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"box": list(self.box), "label": self.label, "score": round(self.score, 4),
                "probs": {k: round(v, 4) for k, v in self.probs.items()},
                "evidence": {k: round(float(v), 3) for k, v in self.features.items()
                             if k in EVIDENCE_KEYS}}


EVIDENCE_KEYS = ("added_px", "missing_px", "cc_delta", "hole_delta", "copper_ratio_change")


def binarize(img: np.ndarray) -> np.ndarray:
    """Copper mask. DeepPCB scans show copper as dark on a light laminate."""
    return (img < 128).astype(np.uint8)


def _regions(diff: np.ndarray, dil: int, min_px: int) -> list[list[int]]:
    grouped = cv2.dilate(diff, np.ones((dil, dil), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grouped)
    changed = np.bincount(lab.ravel(), weights=diff.ravel(), minlength=n)  # changed pixels per region
    h, w = diff.shape
    boxes = []
    for i, (x, y, bw, bh, _) in enumerate(stats[1:], 1):
        if changed[i] < min_px:
            continue
        cx, cy = x + bw / 2, y + bh / 2
        sw = max(bw - (dil - 1) + 2 * PAD, MIN_SIDE)
        sh = max(bh - (dil - 1) + 2 * PAD, MIN_SIDE)
        boxes.append([max(0, int(cx - sw / 2)), max(0, int(cy - sh / 2)),
                      min(w, int(cx + sw / 2)), min(h, int(cy + sh / 2))])
    return boxes


def candidates(test: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Candidate boxes (n, 4) where the tested board differs from its template.

    Two difference maps are combined: a strict one (exact pixel difference,
    3x3 opening) that keeps small defects whole, and a tolerant one that
    ignores 1-2 px misregistration along trace edges, which otherwise forms
    long strips that swallow nearby defects.
    """
    t, r = binarize(test), binarize(template)
    strict = cv2.morphologyEx(cv2.absdiff(t, r), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = np.ones((5, 5), np.uint8)
    tolerant = (t & (1 - cv2.dilate(r, k))) | (r & (1 - cv2.dilate(t, k)))
    boxes = _regions(strict, 3, 8) + _regions(tolerant, 3, 3)
    boxes = np.array(boxes, dtype=int).reshape(-1, 4)
    return dedupe(boxes)


def dedupe(boxes: np.ndarray, thr: float = 0.9) -> np.ndarray:
    from .data import iou
    keep = []
    for i, b in enumerate(boxes):
        if not keep or iou(b[None], boxes[keep]).max() < thr:
            keep.append(i)
    return boxes[keep]


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.3) -> list[int]:
    from .data import iou
    order = np.argsort(-scores)
    keep: list[int] = []
    for i in order:
        if not keep or iou(boxes[i][None], boxes[keep]).max() < thr:
            keep.append(int(i))
    return keep


def _count(mask: np.ndarray) -> int:
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1


def features(test: np.ndarray, template: np.ndarray, box, masks=None) -> dict[str, float]:
    t, r = masks if masks is not None else (binarize(test), binarize(template))
    x1, y1, x2, y2 = box
    m = 4  # context margin so a cut trace is seen as two pieces
    h, w = t.shape
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    tc, rc = t[Y1:Y2, X1:X2], r[Y1:Y2, X1:X2]
    added = (tc == 1) & (rc == 0)
    missing = (tc == 0) & (rc == 1)
    area = tc.size
    f = {
        "w": x2 - x1, "h": y2 - y1, "aspect": (x2 - x1) / max(1, y2 - y1),
        "added_px": added.sum(), "missing_px": missing.sum(),
        "added_frac": added.sum() / area, "missing_frac": missing.sum() / area,
        "copper_test": tc.mean(), "copper_ref": rc.mean(),
        "copper_ratio_change": tc.mean() - rc.mean(),
        "cc_test": _count(tc), "cc_ref": _count(rc),
        "hole_test": _count(1 - tc), "hole_ref": _count(1 - rc),
        "added_blobs": _count(added), "missing_blobs": _count(missing),
    }
    f["cc_delta"] = f["cc_test"] - f["cc_ref"]
    f["hole_delta"] = f["hole_test"] - f["hole_ref"]
    # does the change touch the crop border (trace-level change) or sit inside copper?
    for name, mk in (("added", added), ("missing", missing)):
        ys, xs = np.nonzero(mk)
        if len(xs):
            f[f"{name}_spread"] = (xs.max() - xs.min() + ys.max() - ys.min()) / (tc.shape[0] + tc.shape[1])
            dil = cv2.dilate(mk.astype(np.uint8), np.ones((3, 3), np.uint8)) & (1 - mk.astype(np.uint8))
            f[f"{name}_ring_copper"] = rc[dil.astype(bool)].mean() if dil.any() else 0.0
        else:
            f[f"{name}_spread"] = 0.0
            f[f"{name}_ring_copper"] = 0.0
    # 4x4 grid of added / missing density gives the classifier coarse shape
    for name, mk in (("a", added), ("m", missing)):
        g = cv2.resize(mk.astype(np.float32), (4, 4), interpolation=cv2.INTER_AREA)
        for i, v in enumerate(g.ravel()):
            f[f"{name}{i}"] = v
    return {k: float(v) for k, v in f.items()}


FEATURE_NAMES = list(features(np.zeros((64, 64), np.uint8), np.zeros((64, 64), np.uint8), (10, 10, 40, 40)).keys())


def feature_matrix(test, template, boxes) -> np.ndarray:
    masks = (binarize(test), binarize(template))
    rows = []
    for b in boxes:
        f = features(test, template, b, masks)
        rows.append([f[k] for k in FEATURE_NAMES])
    return np.array(rows, dtype=float).reshape(-1, len(FEATURE_NAMES))


class Detector:
    """Candidates + classifier. Label 0 of the classifier means 'no defect'."""

    def __init__(self, model=None):
        self.model = model

    @classmethod
    def load(cls, path: str):
        import joblib
        return cls(joblib.load(path))

    def predict(self, test: np.ndarray, template: np.ndarray, min_score: float = 0.0) -> list[Defect]:
        boxes = candidates(test, template)
        if len(boxes) == 0:
            return []
        X = feature_matrix(test, template, boxes)
        P = self.model.predict_proba(X)
        cls_ids = list(self.model.classes_)
        bg_col = cls_ids.index(0) if 0 in cls_ids else None
        scores = 1.0 - (P[:, bg_col] if bg_col is not None else 0.0)
        keep = nms(boxes, scores)
        boxes, P, X = boxes[keep], P[keep], X[keep]
        out = []
        for b, p, row in zip(boxes, P, X):
            bg = p[cls_ids.index(0)] if 0 in cls_ids else 0.0
            best = max((c for c in cls_ids if c != 0), key=lambda c: p[cls_ids.index(c)])
            score = 1.0 - bg
            if score < min_score:
                continue
            out.append(Defect(tuple(int(v) for v in b), CLASSES[best], float(score),
                              {CLASSES[c]: float(p[cls_ids.index(c)]) for c in cls_ids if c != 0},
                              dict(zip(FEATURE_NAMES, row))))
        return sorted(out, key=lambda d: -d.score)
