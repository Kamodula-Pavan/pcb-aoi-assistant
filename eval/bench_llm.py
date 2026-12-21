"""Latency and throughput of report generation on your GPU.

Runs the same findings one at a time and then with several requests in
flight, and records seconds per report, reports per minute and output
tokens per second. Run once per model tag (e.g. q4_K_M and q8_0) to
measure what quantization costs and saves.

python eval/bench_llm.py --model qwen3-vl:8b-instruct-q4_K_M --n 20 --concurrency 4
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from copilot.crops import make_panel
from copilot.data import load_split
from copilot.llm import LLMClient
from copilot.reporter import SCHEMA, load_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--data", default="data_deeppcb")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    llm = LLMClient(a.model, a.backend, a.base_url)
    panels = []
    for s in load_split(a.data, "test")[: a.n]:
        t, r = s.load()
        panels.append(make_panel(t, r, s.boxes[0]))
    prompt = load_prompt("v3_reference")

    def one(png):
        return llm.chat([{"role": "user", "content": prompt}], images=[png], schema=SCHEMA)

    one(panels[0])  # warm-up: load weights
    t0 = time.perf_counter()
    seq = [one(p) for p in panels]
    seq_wall = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        par = list(ex.map(one, panels))
    par_wall = time.perf_counter() - t0
    tok = [r.output_tokens / r.seconds for r in seq if r.output_tokens]
    res = {"model": llm.model, "backend": llm.backend, "n": len(panels),
           "sequential": {"median_s": round(statistics.median(r.seconds for r in seq), 3),
                          "p95_s": round(sorted(r.seconds for r in seq)[int(0.95 * (len(seq) - 1))], 3),
                          "reports_per_min": round(60 * len(seq) / seq_wall, 2),
                          "output_tok_per_s": round(statistics.median(tok), 1) if tok else None},
           f"concurrency_{a.concurrency}": {"reports_per_min": round(60 * len(par) / par_wall, 2)}}
    tag = llm.model.replace(":", "_").replace("/", "_")
    out = Path(f"eval/results/bench_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
