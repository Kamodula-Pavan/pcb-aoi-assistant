"""DeepPCB loading helpers.

DeepPCB (MIT license, https://github.com/tangsanli5201/DeepPCB) gives 1,500
aligned pairs of a defect-free template and a tested image, 640x640, with
boxes x1,y1,x2,y2,type. 1,000 pairs are trainval and 500 are test.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CLASSES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "spurious_copper", 6: "pin_hole"}
NAME_TO_ID = {v: k for k, v in CLASSES.items()}


@dataclass
class Sample:
    name: str
    test_path: Path
    template_path: Path
    boxes: np.ndarray  # (n, 4) int, x1 y1 x2 y2
    labels: np.ndarray  # (n,) int in 1..6

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        test = cv2.imread(str(self.test_path), cv2.IMREAD_GRAYSCALE)
        template = cv2.imread(str(self.template_path), cv2.IMREAD_GRAYSCALE)
        if test is None or template is None:
            raise FileNotFoundError(self.test_path)
        return test, template


def read_boxes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        if len(parts) == 5:
            rows.append([int(float(p)) for p in parts])
    arr = np.array(rows, dtype=int).reshape(-1, 5)
    return arr[:, :4], arr[:, 4]


def load_split(root: str | Path, split: str) -> list[Sample]:
    """split is 'trainval' or 'test'."""
    root = Path(root) / "PCBData"
    out = []
    for line in (root / f"{split}.txt").read_text().split("\n"):
        if not line.strip():
            continue
        image, ann = line.split()
        boxes, labels = read_boxes(root / ann)
        out.append(Sample(Path(image).stem,
                          root / image.replace(".jpg", "_test.jpg"),
                          root / image.replace(".jpg", "_temp.jpg"),
                          boxes, labels))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (n,4) and b (m,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)
