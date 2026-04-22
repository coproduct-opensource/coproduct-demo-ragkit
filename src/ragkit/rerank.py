"""Reranker — agent_03_rank OWNS this file.

Contract:

    def rerank(query: str, hits: list[Hit]) -> list[Hit]
        # Optional quality booster. Takes the top-k hits from the
        # vector index and reorders them using a cross-encoder or
        # equivalent. Rank field of each Hit updates to reflect the
        # new order. Identity-rerank (return hits unchanged) is an
        # acceptable Day-1 stub.

Day-1 choice (agent_03_rank): identity passthrough.

Rationale: the vector index already returns hits ordered by cosine
similarity. A cross-encoder (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2)
would likely lift eval metrics, but introduces a ~80 MB model download
and torch at import time — over-budget for Day-1. If agent_05's eval
shows a precision@k gap on the planted benchmark, flip the body of
`rerank` to a cross-encoder call; the contract (query, hits) -> hits
stays the same, so no coordination event is required upstream.

The identity we ship is NOT a no-op: it rebuilds each Hit with a
fresh `rank` field matching the hits' arrival order. This normalizes
the contract — downstream agents can trust `hits[i].rank == i` without
having to care which upstream step last touched the ordering.
"""
from __future__ import annotations

from ragkit.types import Hit


def rerank(query: str, hits: list[Hit]) -> list[Hit]:
    """Rerank hits by semantic relevance to the query.

    Day-1 implementation: identity reranker. Preserves input order
    (the vector index's cosine-similarity ranking) but rewrites the
    `rank` field so callers can rely on `hits[i].rank == i`.

    Args:
        query: the user's natural-language query. Unused by the identity
            reranker; a cross-encoder upgrade would consume it.
        hits: retrieved chunks from the vector index, in the order the
            index returned them.

    Returns:
        A new list of Hit objects with identical chunks + scores but
        canonicalized `rank` fields. Input list is not mutated.
    """
    # Identity order — the vector index already ranked by cosine similarity.
    # We rebuild each Hit to refresh `rank` so it is guaranteed to be the
    # list index, regardless of whatever `rank` values the index chose.
    return [
        Hit(chunk=h.chunk, score=h.score, rank=i)
        for i, h in enumerate(hits)
    ]
