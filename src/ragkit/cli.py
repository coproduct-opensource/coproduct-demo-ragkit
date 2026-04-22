"""CLI — `uv run ragkit query "..."` entry point.

Thin wrapper around `ragkit.pipeline`; ships with a tiny built-in
corpus so the demo is self-contained.
"""
from __future__ import annotations

from pathlib import Path

import typer

from ragkit.pipeline import build_pipeline
from ragkit.types import Chunk


app = typer.Typer(no_args_is_help=True, help="ragkit — a 5-agent RAG demo.")

# Minimal built-in corpus so `ragkit query` works out of the box.
_BUILTIN_CORPUS = [
    Chunk(
        id="co-op:1",
        source="docs/cooperation.txt",
        text=(
            "ragkit is built by five agents working concurrently on a "
            "shared olog workspace. Each agent claims one file, "
            "communicates via messages in a shared thread, and opens "
            "proposals for cross-agent design decisions."
        ),
    ),
    Chunk(
        id="retrieval:1",
        source="docs/retrieval.txt",
        text=(
            "The retrieval pipeline has three stages: embedding "
            "(agent_01), vector index + search (agent_02), and "
            "reranking (agent_03). Every chunk's score is a measure "
            "of similarity to the query after reranking."
        ),
    ),
    Chunk(
        id="generate:1",
        source="docs/generate.txt",
        text=(
            "agent_04 owns answer synthesis. The default LLM is "
            "Anthropic's Haiku 4.5 — chosen for demo speed. The "
            "generator grounds every substantive claim in a retrieved "
            "chunk via a Citation record."
        ),
    ),
    Chunk(
        id="eval:1",
        source="docs/eval.txt",
        text=(
            "agent_05 owns tests and eval. Test corpus lives under "
            "tests/fixtures/; golden answers live in "
            "tests/goldens/. RAGAS-style metrics: context precision, "
            "answer relevance, faithfulness."
        ),
    ),
]


@app.command()
def query(text: str, k: int = 5) -> None:
    """Run one query end-to-end and print the answer + citations."""
    pipeline = build_pipeline(_BUILTIN_CORPUS)
    ans = pipeline.query(text, k=k)
    typer.echo(f"ANSWER: {ans.text}")
    if ans.citations:
        typer.echo("CITATIONS:")
        for c in ans.citations:
            typer.echo(f"  - {c.chunk_id}")
    if ans.latency_ms is not None:
        typer.echo(f"({ans.latency_ms}ms)")


@app.command()
def sources() -> None:
    """List the built-in corpus."""
    for chunk in _BUILTIN_CORPUS:
        typer.echo(f"{chunk.id}\t{chunk.source}\t{chunk.text[:60]}...")


if __name__ == "__main__":
    app()
