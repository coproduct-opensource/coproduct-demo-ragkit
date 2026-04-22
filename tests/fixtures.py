"""Shared pytest fixtures — agent_05_eval OWNS extensions to this.

Small test corpus used by unit + integration tests. Golden answers
and eval metrics live in `tests/goldens.py` (agent_05 authors).
"""
from __future__ import annotations

import pytest

from ragkit.types import Chunk


BASE_CHUNKS: list[Chunk] = [
    Chunk(id="animals:1", source="zoo.txt",
          text="The platypus is a semi-aquatic egg-laying mammal endemic to Australia."),
    Chunk(id="animals:2", source="zoo.txt",
          text="Octopuses have three hearts and nine brains."),
    Chunk(id="animals:3", source="zoo.txt",
          text="Wombats produce cube-shaped droppings."),
    Chunk(id="places:1", source="geo.txt",
          text="Mount Kilimanjaro is a dormant volcano in Tanzania."),
    Chunk(id="places:2", source="geo.txt",
          text="The Dead Sea is the lowest point on land at 430 m below sea level."),
    Chunk(id="places:3", source="geo.txt",
          text="Antarctica is the coldest continent on Earth."),
    Chunk(id="tech:1", source="code.txt",
          text="Rust's borrow checker prevents data races at compile time."),
    Chunk(id="tech:2", source="code.txt",
          text="Python 3.13 introduced a no-GIL build for CPU-bound threads."),
]


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Eight small chunks covering three topics."""
    return list(BASE_CHUNKS)


@pytest.fixture
def single_chunk() -> list[Chunk]:
    """Degenerate one-chunk corpus for edge cases."""
    return [
        Chunk(id="only:1", source="lonely.txt",
              text="A single isolated fact about cartography."),
    ]


@pytest.fixture
def duplicate_chunks() -> list[Chunk]:
    """Corpus with repeated text — retrievers should still rank stably."""
    repeat = Chunk(id="repeat:1", source="echo.txt",
                   text="The platypus is a semi-aquatic egg-laying mammal endemic to Australia.")
    return list(BASE_CHUNKS) + [repeat]
