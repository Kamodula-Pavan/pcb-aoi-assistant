"""Fill the demo defect log by running the detector on DeepPCB test images.

Defects come from real detector output. Line, shift and timestamps are
SIMULATED (seeded random), and every row is flagged simulated=1.

python scripts/seed_log.py --data data_deeppcb --db data/defect_log.sqlite
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from copilot.data import load_split
from copilot.detect import Detector
from copilot.store import Store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_deeppcb")
    ap.add_argument("--db", default="data/defect_log.sqlite")
    ap.add_argument("--model", default="models/detector.joblib")
    a = ap.parse_args()
    Path(a.db).unlink(missing_ok=True)
    det = Detector.load(a.model)
    thr = json.loads(Path(a.model).with_suffix(".json").read_text())["score_threshold"]
    store = Store(a.db)
    rng = np.random.default_rng(7)
    start = datetime(2026, 12, 1, 6, 0)
    lines = ["L1", "L2", "L3"]
    for k, s in enumerate(load_split(a.data, "test")):
        t, r = s.load()
        found = [d.as_dict() for d in det.predict(t, r, min_score=thr)]
        when = start + timedelta(minutes=int(k * 40 + rng.integers(0, 30)))
        shift = "day" if 6 <= when.hour < 18 else "night"
        store.add_inspection(s.name, str(rng.choice(lines, p=[0.4, 0.35, 0.25])), shift,
                             when.isoformat(timespec="minutes"), found, simulated=True)
    print(store.stats(group_by="defect_type"), store.date_range())


if __name__ == "__main__":
    main()
