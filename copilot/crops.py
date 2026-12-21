"""Builds the image the VLM sees for one finding: the tested board, the
defect-free reference and a colour change map, side by side.

Showing the reference is the point: a single crop of a binarized board is hard
to read even for people, but "this copper is here and not in the reference"
is easy."""
from __future__ import annotations

import cv2
import numpy as np

PANEL = 224


def _crop(img, box, scale=2.2):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(max(x2 - x1, y2 - y1, 32) * scale)
    h, w = img.shape[:2]
    X1, Y1 = int(max(0, min(w - side, cx - side / 2))), int(max(0, min(h - side, cy - side / 2)))
    return img[Y1:Y1 + side, X1:X1 + side], (x1 - X1, y1 - Y1, x2 - X1, y2 - Y1), side


def make_panel(test: np.ndarray, template: np.ndarray, box) -> bytes:
    t, (bx1, by1, bx2, by2), side = _crop(test, box)
    r, _, _ = _crop(template, box)
    tb, rb = t < 128, r < 128  # copper is dark
    change = np.full((*t.shape, 3), 255, np.uint8)
    change[tb & rb] = (90, 90, 90)
    change[tb & ~rb] = (40, 40, 220)   # added copper: red (BGR)
    change[~tb & rb] = (220, 120, 30)  # missing copper: blue
    tiles = []
    for im in (cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), cv2.cvtColor(r, cv2.COLOR_GRAY2BGR), change):
        im = cv2.resize(im, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
        k = PANEL / side
        cv2.rectangle(im, (int(bx1 * k), int(by1 * k)), (int(bx2 * k), int(by2 * k)), (0, 170, 0), 2)
        tiles.append(im)
    gap = np.full((PANEL, 8, 3), 255, np.uint8)
    head = np.full((26, PANEL * 3 + 16, 3), 255, np.uint8)
    for i, label in enumerate(("TESTED", "REFERENCE", "CHANGE")):
        cv2.putText(head, label, (i * (PANEL + 8) + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    img = np.vstack([head, np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])])
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()
