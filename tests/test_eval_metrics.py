"""Unit tests for the RAGAS-style metric primitives in scripts/eval.py.

These run today — they don't depend on any agent's body. If agent_05
changes a metric's formula, these pin the behavior.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make scripts/ importable.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))

from ragkit.types import Answer, Chunk, Citation, Hit  # noqa: E402

from eval import (  # noqa: E402
    answer_relevance,
    context_precision,
    context_recall,
    faithfulness,
)
from tests.goldens import Golden  # noqa: E402


def _hit(cid: str, rank: int, score: float = 1.0) -> Hit:
    return Hit(
        chunk=Chunk(id=cid, text=f"text for {cid}", source="x.txt"),
        score=score,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# context_precision
# ---------------------------------------------------------------------------


def test_context_precision_all_relevant() -> None:
    g = Golden(query="q", expected_chunk_ids=("a", "b"))
    hits = [_hit("a", 0), _hit("b", 1)]
    assert context_precision(hits, g) == 1.0


def test_context_precision_none_relevant() -> None:
    g = Golden(query="q", expected_chunk_ids=("a",))
    hits = [_hit("x", 0), _hit("y", 1)]
    assert context_precision(hits, g) == 0.0


def test_context_precision_partial() -> None:
    g = Golden(query="q", expected_chunk_ids=("a",))
    hits = [_hit("a", 0), _hit("y", 1), _hit("z", 2)]
    # 1 of 3 retrieved is relevant.
    assert abs(context_precision(hits, g) - 1 / 3) < 1e-9


def test_context_precision_empty_hits() -> None:
    g = Golden(query="q", expected_chunk_ids=("a",))
    assert context_precision([], g) == 0.0


# ---------------------------------------------------------------------------
# context_recall
# ---------------------------------------------------------------------------


def test_context_recall_all_found() -> None:
    g = Golden(query="q", expected_chunk_ids=("a", "b"))
    hits = [_hit("a", 0), _hit("b", 1), _hit("c", 2)]
    assert context_recall(hits, g) == 1.0


def test_context_recall_half_found() -> None:
    g = Golden(query="q", expected_chunk_ids=("a", "b"))
    hits = [_hit("a", 0), _hit("z", 1)]
    assert context_recall(hits, g) == 0.5


def test_context_recall_no_goldens_is_one() -> None:
    g = Golden(query="q", expected_chunk_ids=())
    assert context_recall([_hit("a", 0)], g) == 1.0


# ---------------------------------------------------------------------------
# answer_relevance
# ---------------------------------------------------------------------------


def test_answer_relevance_full_match() -> None:
    g = Golden(
        query="q",
        expected_chunk_ids=("a",),
        expected_keywords=("dead sea", "430"),
    )
    ans = Answer(text="The Dead Sea lies 430 m below sea level.")
    assert answer_relevance(ans, g) == 1.0


def test_answer_relevance_partial_match() -> None:
    g = Golden(
        query="q",
        expected_chunk_ids=("a",),
        expected_keywords=("dead sea", "430"),
    )
    ans = Answer(text="Something about the Dead Sea but no numbers.")
    assert answer_relevance(ans, g) == 0.5


def test_answer_relevance_no_keywords_is_one() -> None:
    g = Golden(query="q", expected_chunk_ids=("a",), expected_keywords=())
    ans = Answer(text="anything")
    assert answer_relevance(ans, g) == 1.0


def test_answer_relevance_requires_all_tokens_of_phrase() -> None:
    g = Golden(
        query="q",
        expected_chunk_ids=("a",),
        expected_keywords=("three hearts",),
    )
    # "three" alone doesn't count — phrase is an AND.
    ans_partial = Answer(text="The animal has three limbs.")
    assert answer_relevance(ans_partial, g) == 0.0
    ans_full = Answer(text="An octopus has three separate hearts.")
    assert answer_relevance(ans_full, g) == 1.0


# ---------------------------------------------------------------------------
# faithfulness
# ---------------------------------------------------------------------------


def test_faithfulness_all_citations_grounded() -> None:
    hits = [_hit("a", 0), _hit("b", 1)]
    ans = Answer(
        text="x",
        citations=[
            Citation(chunk_id="a", span_start=0, span_end=1),
            Citation(chunk_id="b", span_start=2, span_end=3),
        ],
    )
    assert faithfulness(ans, hits) == 1.0


def test_faithfulness_one_hallucinated_citation() -> None:
    hits = [_hit("a", 0)]
    ans = Answer(
        text="x",
        citations=[
            Citation(chunk_id="a", span_start=0, span_end=1),
            Citation(chunk_id="ghost", span_start=2, span_end=3),
        ],
    )
    assert faithfulness(ans, hits) == 0.5


def test_faithfulness_empty_citations_with_hits_is_penalized() -> None:
    hits = [_hit("a", 0)]
    ans = Answer(text="x", citations=[])
    assert faithfulness(ans, hits) == 0.5


def test_faithfulness_no_hits_no_citations_is_one() -> None:
    ans = Answer(text="x", citations=[])
    assert faithfulness(ans, []) == 1.0
