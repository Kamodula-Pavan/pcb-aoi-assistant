"""Inspect one board: detect, optionally write VLM reports, save to the log."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

from .crops import make_panel
from .detect import Detector
from .reporter import generate_report
from .store import Store


class Inspector:
    def __init__(self, detector: Detector, threshold: float, store: Store, llm=None,
                 variant: str = "v4_reference_detector"):
        self.detector, self.threshold, self.store, self.llm, self.variant = detector, threshold, store, llm, variant

    def inspect(self, test: np.ndarray, template: np.ndarray, image: str = "upload",
                line: str = "L1", shift: str = "day", with_reports: bool = False) -> dict:
        found = self.detector.predict(test, template, min_score=self.threshold)
        defects = []
        for d in found:
            row = d.as_dict()
            if with_reports and self.llm is not None:
                rr = generate_report(self.llm, make_panel(test, template, d.box), self.variant,
                                     d.label, d.score, d.features)
                row["report"] = rr.report.model_dump() if rr.valid else None
                row["report_json"] = json.dumps(row["report"]) if rr.valid else None
            defects.append(row)
        iid = self.store.add_inspection(image, line, shift, datetime.now().isoformat(timespec="minutes"), defects)
        return {"inspection_id": iid, "defects": defects, "threshold": self.threshold,
                "shape": list(test.shape)}
