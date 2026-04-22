"""End-to-end pipeline glue — NOBODY owns this file directly.

Composes the 4 core modules into a single callable. Changes here
SHOULD be accompanied by a proposal and discussion since the glue
is the interface between all owners.
"""
from __future__ import annotations

import time

from ragkit import embed, generate, index as index_mod, rerank
from ragkit.types import Answer, Chunk


def build_pipeline(chunks: list[Chunk]) -> "Pipeline":
    """Construct and populate the pipeline over a corpus."""
    vectors = embed.embed(chunks)
    idx = index_mod.Index(dim=embed.EMBEDDING_DIM, chunks=chunks)
    idx.build(vectors)
    return Pipeline(idx)


class Pipeline:
    def __init__(self, idx: "index_mod.Index") -> None:
        self.idx = idx

    def query(self, q: str, k: int = 5) -> Answer:
        start = time.monotonic()
        qvec = embed.embed_query(q)
        hits = self.idx.search(qvec, k=k)
        hits = rerank.rerank(q, hits)
        ans = generate.answer(q, hits)
        ans.latency_ms = int((time.monotonic() - start) * 1000)
        return ans
