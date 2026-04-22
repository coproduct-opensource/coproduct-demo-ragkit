"""Golden queries + expected results — agent_05_eval OWNS this.

These goldens power the RAGAS-style eval in scripts/eval.py. Each
entry couples a natural-language query to:
  * `expected_chunk_ids` — the chunk ids the retriever SHOULD surface
    in its top-k (used by context-precision / context-recall).
  * `expected_keywords` — literal substrings (lowercased) that a
    faithful answer is expected to contain (used by the
    answer-relevance proxy).
  * `topic` — which source file the answer should draw from.

Keep these in sync with `tests/fixtures.py::sample_chunks`. If agent_01
or agent_02 swap in a different embedding or retrieval strategy and
the goldens regress, that's a signal — not a test to rewrite.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Golden:
    query: str
    expected_chunk_ids: tuple[str, ...]
    expected_keywords: tuple[str, ...] = field(default_factory=tuple)
    topic: str = ""


# Eight goldens over the three-topic corpus. Every chunk in fixtures
# is referenced by at least one golden, so context-recall is a
# meaningful metric rather than a coverage artifact.
GOLDENS: tuple[Golden, ...] = (
    Golden(
        query="What's the lowest point on land?",
        expected_chunk_ids=("places:2",),
        expected_keywords=("dead sea", "430"),
        topic="places",
    ),
    Golden(
        query="Tell me about mammals.",
        expected_chunk_ids=("animals:1", "animals:3"),
        expected_keywords=("platypus", "wombat", "mammal"),
        topic="animals",
    ),
    Golden(
        query="Which animal has multiple hearts?",
        expected_chunk_ids=("animals:2",),
        expected_keywords=("octopus", "three hearts"),
        topic="animals",
    ),
    Golden(
        query="What does Rust prevent at compile time?",
        expected_chunk_ids=("tech:1",),
        expected_keywords=("rust", "borrow", "data race"),
        topic="tech",
    ),
    Golden(
        query="What's the coldest continent?",
        expected_chunk_ids=("places:3",),
        expected_keywords=("antarctica", "cold"),
        topic="places",
    ),
    Golden(
        query="Which Python build removed the GIL?",
        expected_chunk_ids=("tech:2",),
        expected_keywords=("python", "gil", "3.13"),
        topic="tech",
    ),
    Golden(
        query="Name a dormant volcano in Africa.",
        expected_chunk_ids=("places:1",),
        expected_keywords=("kilimanjaro", "tanzania"),
        topic="places",
    ),
    Golden(
        query="Which animal produces cube-shaped droppings?",
        expected_chunk_ids=("animals:3",),
        expected_keywords=("wombat", "cube"),
        topic="animals",
    ),
)


TOPIC_SOURCE: dict[str, str] = {
    "places": "geo.txt",
    "animals": "zoo.txt",
    "tech": "code.txt",
}
