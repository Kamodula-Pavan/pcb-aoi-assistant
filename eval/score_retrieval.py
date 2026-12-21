"""Retrieval check that needs no model: for each procedure question, is a chunk
from an expected document among the top k results?

python eval/score_retrieval.py
"""
from __future__ import annotations

import json
from pathlib import Path

from copilot.retrieval import Retriever


def main(path="eval/questions.jsonl", out="eval/results/retrieval.json"):
    qs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    qs = [q for q in qs if q["kind"] == "procedure"]
    r = Retriever()
    res = {}
    for k in (1, 4):
        for lang in ("en", "zh", "all"):
            sub = [q for q in qs if lang == "all" or q["lang"] == lang]
            hit = sum(any(c.doc in q["expect_docs"] for c in r.search(q["question"], k)) for q in sub)
            res[f"hit@{k}_{lang}"] = {"hits": hit, "n": len(sub), "rate": round(hit / len(sub), 4)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=2))
    for key, v in res.items():
        print(f"{key:12s} {v['hits']}/{v['n']} = {v['rate']:.2%}")


if __name__ == "__main__":
    main()
