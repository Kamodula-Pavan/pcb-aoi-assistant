"""Search over procedure documents.

Documents are split at '## ' headings, so each chunk is one rule a person
would cite ("SOP-03 Short circuit > Rework"). Ranking is BM25 by default;
if an embedding model is configured, BM25 and vector ranks are fused with
reciprocal rank fusion. English is tokenised by words, Chinese by character
bigrams, so mixed-language questions work without a segmenter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DOC_DIR = Path(__file__).resolve().parent.parent / "docs" / "procedures"
CJK = re.compile(r"[\u4e00-\u9fff]")
STOP = set("a an the of to and or is are be in on for with that this it as by at from what how when which do does should can i my we".split())


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = [w for w in re.findall(r"[a-z0-9.]+", text) if w not in STOP]
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        toks += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
    # crude stemming so "shorts" finds "short"
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not CJK.match(t) else t for t in toks]


@dataclass
class Chunk:
    id: str        # e.g. SOP-03.4
    doc: str       # e.g. SOP-03
    title: str     # "SOP-03 Short circuit > Rework"
    text: str


def load_chunks(doc_dir: Path = DOC_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(doc_dir.glob("SOP-*.md")):
        doc = path.stem.split("_")[0]
        raw = path.read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip()
        for i, sec in enumerate(re.split(r"\n## ", raw)[1:], 1):
            head, _, body = sec.partition("\n")
            chunks.append(Chunk(f"{doc}.{i}", doc, f"{title} > {head.strip()}", body.strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, embedder=None, embed_model: str | None = None):
        self.chunks = chunks or load_chunks()
        self.bm25 = BM25Okapi([tokenize(c.title + " " + c.text) for c in self.chunks])
        self.embedder, self.embed_model, self.vecs = embedder, embed_model, None
        if embedder and embed_model:
            v = np.array(embedder.embed([c.title + "\n" + c.text for c in self.chunks], embed_model))
            self.vecs = v / np.linalg.norm(v, axis=1, keepdims=True)

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        bm = self.bm25.get_scores(tokenize(query))
        order = list(np.argsort(-bm))
        if self.vecs is not None:
            q = np.array(self.embedder.embed([query], self.embed_model)[0])
            sim = self.vecs @ (q / np.linalg.norm(q))
            vorder = list(np.argsort(-sim))
            rrf = {i: 1 / (60 + order.index(i)) + 1 / (60 + vorder.index(i)) for i in range(len(self.chunks))}
            order = sorted(rrf, key=lambda i: -rrf[i])
        return [self.chunks[i] for i in order[:k]]
