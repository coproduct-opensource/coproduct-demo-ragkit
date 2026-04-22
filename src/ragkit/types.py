"""Shared types — the interface contract every agent respects.

DO NOT EDIT WITHOUT A PROPOSAL. These types sit at the boundary
between every pair of agents. Changes require a proposal row in the
ragkit-demo workspace and an accepted review from the affected
owners.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A source-document fragment — input to embedding."""

    id: str  # stable identifier ("doc12:chunk3")
    text: str
    source: str  # file path or URL the chunk came from


class Hit(BaseModel):
    """One retrieved chunk + its score."""

    chunk: Chunk
    score: float
    rank: int  # 0 = top hit


class Citation(BaseModel):
    """Grounding attribution for one span of a generated answer."""

    chunk_id: str
    span_start: int
    span_end: int


class Answer(BaseModel):
    """Final output of the pipeline."""

    text: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: int | None = None


# Type aliases exported to downstream agents for clarity.
EmbeddingVector = Annotated[list[float], "a fixed-dim embedding"]
