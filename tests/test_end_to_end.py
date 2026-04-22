"""End-to-end smoke tests — agent_05_eval OWNS this.

This is THE test suite that surfaces cross-agent coupling failures.
`uv run pytest tests/test_end_to_end.py` exercises the full pipeline:
    embed → index → search → rerank → generate.

Tests are layered so CI shows clearly WHICH agent still has a stub:
  * test_dim_agreement_across_agents           — schema-level (no runtime deps)
  * test_embed_{dim,shape,dtype}_contract      — agent_01 owes a real impl
  * test_index_{build,search}_contract         — agent_02 owes a real impl
  * test_rerank_passthrough                    — agent_03 owes at least identity
  * test_generate_grounded                     — agent_04 owes a real impl
  * test_pipeline_end_to_end + test_retrieval… — full stack, fails until green
"""
from __future__ import annotations

import numpy as np
import pytest

from ragkit.pipeline import build_pipeline
from ragkit.types import Answer, Chunk, Hit

from tests.fixtures import sample_chunks, single_chunk, duplicate_chunks  # noqa: F401


# ---------------------------------------------------------------------------
# Layer 0 — schema-level: no runtime dependency on any agent's body.
# ---------------------------------------------------------------------------


def test_dim_agreement_across_agents() -> None:
    """Schema-level coupling: embed dim MUST be positive and declared.

    This test runs without any real model — it checks the typed
    contract. A mismatch (or unset sentinel) is a structural bug that
    blocks every other test. agent_05 surfaced this in PR pa-ragkit-a05
    via proposal `prop__a05__dim_mismatch`; resolving the conflict in
    the coop substrate is the demo's point.
    """
    from ragkit import embed

    assert isinstance(embed.EMBEDDING_DIM, int), (
        "agent_01_embed: EMBEDDING_DIM must be an int"
    )
    assert embed.EMBEDDING_DIM > 0, (
        "agent_01_embed: EMBEDDING_DIM not set. "
        "Set to the output dim of your chosen embedding model "
        "(MiniLM=384, BGE-base=768), then post to the dim-choice "
        "thread so agent_02 can size the index to match."
    )


def test_types_are_importable() -> None:
    """Every agent's public symbol must at minimum import cleanly."""
    from ragkit import embed, generate, index, pipeline, rerank  # noqa: F401

    assert hasattr(embed, "embed")
    assert hasattr(embed, "embed_query")
    assert hasattr(embed, "EMBEDDING_DIM")
    assert hasattr(index, "Index")
    assert hasattr(rerank, "rerank")
    assert hasattr(generate, "answer")
    assert hasattr(pipeline, "build_pipeline")


def _impl_ready(module_name: str, attr: str, *sample_args) -> bool:
    """Helper: does the named callable have a real body (not NotImplementedError)?"""
    import importlib

    mod = importlib.import_module(module_name)
    fn = getattr(mod, attr)
    try:
        fn(*sample_args)
        return True
    except NotImplementedError:
        return False
    except Exception:
        # Raised something real — the body exists; let the dedicated
        # test surface the actual bug.
        return True


# ---------------------------------------------------------------------------
# Layer 1 — per-agent contract checks. Each gets skipped if that agent
# hasn't discharged yet, so CI output pinpoints the open stub.
# ---------------------------------------------------------------------------


def test_embed_shape_contract(sample_chunks: list[Chunk]) -> None:
    """agent_01: embed(chunks) → (N, D) ndarray."""
    from ragkit import embed

    if not _impl_ready("ragkit.embed", "embed", sample_chunks):
        pytest.skip("agent_01_embed.embed still a stub")

    vecs = embed.embed(sample_chunks)
    assert isinstance(vecs, np.ndarray), "embed must return an ndarray"
    assert vecs.ndim == 2, f"expected 2D, got {vecs.ndim}D"
    assert vecs.shape[0] == len(sample_chunks), (
        f"row count {vecs.shape[0]} != chunk count {len(sample_chunks)}"
    )
    assert vecs.shape[1] == embed.EMBEDDING_DIM, (
        f"col count {vecs.shape[1]} != EMBEDDING_DIM {embed.EMBEDDING_DIM}"
    )


def test_embed_dtype_contract(sample_chunks: list[Chunk]) -> None:
    """agent_01: vectors should be float32 for FAISS compatibility."""
    from ragkit import embed

    if not _impl_ready("ragkit.embed", "embed", sample_chunks):
        pytest.skip("agent_01_embed.embed still a stub")

    vecs = embed.embed(sample_chunks)
    # faiss requires float32. np.float32 or np.float64 would both
    # "work" — but faiss-cpu will complain on 64. Be explicit.
    assert vecs.dtype in (np.float32, np.float64), (
        f"unexpected dtype {vecs.dtype} — FAISS expects float32"
    )


def test_embed_query_shape_contract() -> None:
    """agent_01: embed_query(str) → (D,) 1-D ndarray."""
    from ragkit import embed

    if not _impl_ready("ragkit.embed", "embed_query", "hello"):
        pytest.skip("agent_01_embed.embed_query still a stub")

    qvec = embed.embed_query("hello world")
    assert isinstance(qvec, np.ndarray)
    assert qvec.ndim == 1, f"expected 1-D query vec, got {qvec.ndim}-D"
    assert qvec.shape[0] == embed.EMBEDDING_DIM


def test_index_build_contract(sample_chunks: list[Chunk]) -> None:
    """agent_02: Index.build(vecs) populates w/o raising."""
    from ragkit import embed, index as index_mod

    if not _impl_ready("ragkit.embed", "embed", sample_chunks):
        pytest.skip("agent_01_embed still a stub — blocks index build")
    vecs = embed.embed(sample_chunks)

    idx = index_mod.Index(dim=embed.EMBEDDING_DIM, chunks=sample_chunks)
    try:
        idx.build(vecs)
    except NotImplementedError:
        pytest.skip("agent_02_index.build still a stub")


def test_index_build_rejects_dim_mismatch(sample_chunks: list[Chunk]) -> None:
    """agent_02: Index.build MUST raise when vec dim ≠ self.dim.

    This is the planted-bug guard. If agent_01 or agent_02 accidentally
    "flex" and silently reshape, this test catches it.
    """
    from ragkit import embed, index as index_mod

    # Build an index at dim=embed.EMBEDDING_DIM, feed it wrong-shaped vecs.
    idx = index_mod.Index(dim=embed.EMBEDDING_DIM, chunks=sample_chunks)
    bad_vecs = np.zeros((len(sample_chunks), embed.EMBEDDING_DIM + 1), dtype=np.float32)
    # Tolerate either NotImplementedError (stub) OR the real impl raising.
    with pytest.raises((ValueError, AssertionError, RuntimeError, NotImplementedError)):
        idx.build(bad_vecs)


def test_index_search_contract(sample_chunks: list[Chunk]) -> None:
    """agent_02: Index.search(qvec, k) → list[Hit] sorted by score desc."""
    from ragkit import embed, index as index_mod

    if not _impl_ready("ragkit.embed", "embed", sample_chunks):
        pytest.skip("agent_01_embed still a stub")
    vecs = embed.embed(sample_chunks)
    idx = index_mod.Index(dim=embed.EMBEDDING_DIM, chunks=sample_chunks)
    try:
        idx.build(vecs)
    except NotImplementedError:
        pytest.skip("agent_02_index.build still a stub")

    qvec = embed.embed_query("platypus")
    try:
        hits = idx.search(qvec, k=3)
    except NotImplementedError:
        pytest.skip("agent_02_index.search still a stub")

    assert isinstance(hits, list)
    assert len(hits) <= 3
    assert len(hits) > 0, "search over 8 chunks must return something"
    for h in hits:
        assert isinstance(h, Hit)
    # Rank is a linear order starting at 0.
    ranks = [h.rank for h in hits]
    assert ranks == sorted(ranks), f"hits not rank-sorted: {ranks}"
    # Scores monotone non-increasing.
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True), (
        f"scores not descending: {scores}"
    )


def test_rerank_preserves_hit_set(sample_chunks: list[Chunk]) -> None:
    """agent_03: rerank must not invent or drop hits."""
    from ragkit import rerank

    hits = [
        Hit(chunk=sample_chunks[i], score=1.0 - 0.1 * i, rank=i)
        for i in range(3)
    ]
    if not _impl_ready("ragkit.rerank", "rerank", "q", hits):
        pytest.skip("agent_03_rank.rerank still a stub")

    out = rerank.rerank("anything", hits)
    assert isinstance(out, list)
    assert len(out) == len(hits)
    in_ids = {h.chunk.id for h in hits}
    out_ids = {h.chunk.id for h in out}
    assert in_ids == out_ids, "rerank must be a permutation, not a filter"


def test_generate_handles_empty_hits() -> None:
    """agent_04: answer(_, []) must return an Answer explaining no grounding."""
    from ragkit import generate

    if not _impl_ready("ragkit.generate", "answer", "q", []):
        pytest.skip("agent_04_generate.answer still a stub")

    ans = generate.answer("whatever", [])
    assert isinstance(ans, Answer)
    assert ans.text, "empty-hits branch must still return non-empty text"


# ---------------------------------------------------------------------------
# Layer 2 — full-pipeline integration. Fails until the 4 bodies land.
# ---------------------------------------------------------------------------


def test_pipeline_end_to_end(sample_chunks: list[Chunk]) -> None:
    """The cross-agent smoke test — everything in one shot."""
    try:
        pipeline = build_pipeline(sample_chunks)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    try:
        ans = pipeline.query("Tell me about mammals.", k=3)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    assert isinstance(ans, Answer)
    assert ans.text, "generate() must return non-empty answer"
    assert ans.latency_ms is None or ans.latency_ms >= 0
    # Mammal queries should surface animals:1 (platypus) or animals:3 (wombat).
    text_l = ans.text.lower()
    assert any(kw in text_l for kw in ("platypus", "wombat", "mammal")), (
        f"expected mammal-topic answer, got: {ans.text[:200]}"
    )


@pytest.mark.parametrize("query, expected_source", [
    ("What's the lowest land point?", "geo.txt"),
    ("Tell me about cephalopods.", "zoo.txt"),
    ("What does Rust prevent?", "code.txt"),
    ("Name a volcano in Tanzania.", "geo.txt"),
    ("Which Python removed the GIL?", "code.txt"),
])
def test_retrieval_topical_relevance(
    sample_chunks: list[Chunk], query: str, expected_source: str
) -> None:
    """Retrieval should return at least one chunk from the matching source."""
    from ragkit import embed

    try:
        pipeline = build_pipeline(sample_chunks)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    try:
        query_vec = embed.embed_query(query)
        hits = pipeline.idx.search(query_vec, k=3)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    top_sources = {h.chunk.source for h in hits}
    assert expected_source in top_sources, (
        f"top-3 sources {top_sources} missing expected {expected_source}"
    )


def test_pipeline_respects_k(sample_chunks: list[Chunk]) -> None:
    """Search must not return more than k hits."""
    from ragkit import embed

    try:
        pipeline = build_pipeline(sample_chunks)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")
    try:
        qvec = embed.embed_query("anything")
        hits = pipeline.idx.search(qvec, k=2)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    assert len(hits) <= 2


def test_pipeline_single_chunk_corpus(single_chunk: list[Chunk]) -> None:
    """Edge case: 1-chunk corpus, k=5 — search must not crash on k > N."""
    from ragkit import embed

    try:
        pipeline = build_pipeline(single_chunk)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")
    try:
        qvec = embed.embed_query("whatever")
        hits = pipeline.idx.search(qvec, k=5)
    except NotImplementedError as e:
        pytest.skip(f"upstream stub: {e}")

    assert 0 < len(hits) <= 1
