"""Offline eval runner — agent_05_eval OWNS this.

RAGAS-style metrics on the test corpus:
  * context_precision:  of the top-k retrieved chunks, what fraction are
                        in the golden relevance set?
  * context_recall:     of the golden relevant chunks, what fraction
                        appear in the top-k?
  * answer_relevance:   keyword-overlap proxy — does the generated text
                        mention the expected concepts? (RAGAS's real
                        definition is a semantic-similarity-to-query
                        measure; the lexical proxy avoids needing a
                        second encoder at eval time.)
  * faithfulness:       every citation in the answer must point at a
                        chunk that was in the retrieved set. (Full
                        RAGAS faithfulness decomposes the answer into
                        claims and entails them — deferred; we check
                        the structural version, which still catches
                        hallucinated citations.)

Usage:
    uv run python scripts/eval.py run
    uv run python scripts/eval.py run --k 5 --json-out report.json

The report prints both per-query detail and an aggregate. Zero
dependencies beyond what the main package already ships; no LLM judge.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import typer

# Ensure src/ is importable when run as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ragkit.pipeline import build_pipeline  # noqa: E402
from ragkit.types import Answer, Hit  # noqa: E402
from tests.fixtures import BASE_CHUNKS  # noqa: E402
from tests.goldens import GOLDENS, Golden  # noqa: E402


app = typer.Typer(no_args_is_help=True, help="ragkit eval runner (agent_05).")


# ---------------------------------------------------------------------------
# Metric primitives — each takes what it strictly needs and returns [0, 1].
# ---------------------------------------------------------------------------


def context_precision(hits: list[Hit], golden: Golden) -> float:
    """Fraction of retrieved chunks that appear in the golden set.

    Edge: 0 hits → 0.0. Matches the RAGAS-ish convention where an empty
    context is maximally unhelpful, not division-by-zero.
    """
    if not hits:
        return 0.0
    retrieved_ids = [h.chunk.id for h in hits]
    relevant = sum(1 for cid in retrieved_ids if cid in golden.expected_chunk_ids)
    return relevant / len(retrieved_ids)


def context_recall(hits: list[Hit], golden: Golden) -> float:
    """Fraction of golden chunks that appear in the retrieved set.

    Edge: no golden chunks declared → 1.0 (trivially satisfied).
    """
    if not golden.expected_chunk_ids:
        return 1.0
    retrieved_ids = {h.chunk.id for h in hits}
    hit_count = sum(1 for cid in golden.expected_chunk_ids if cid in retrieved_ids)
    return hit_count / len(golden.expected_chunk_ids)


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return set(_WORD.findall(s.lower()))


def answer_relevance(ans: Answer, golden: Golden) -> float:
    """Lexical proxy for RAGAS answer-relevance.

    Measures what fraction of expected-keyword tokens show up in the
    generated answer's lowercased token set. Each keyword may be
    multi-word (e.g. "dead sea", "three hearts") — we require ALL tokens
    of a keyword to appear, then average across keywords.

    Returns 1.0 if no keywords are declared (degenerate golden).
    """
    if not golden.expected_keywords:
        return 1.0
    ans_tokens = _tokens(ans.text)
    hits = 0
    for kw in golden.expected_keywords:
        kw_tokens = _tokens(kw)
        if kw_tokens and kw_tokens.issubset(ans_tokens):
            hits += 1
    return hits / len(golden.expected_keywords)


def faithfulness(ans: Answer, hits: list[Hit]) -> float:
    """Structural faithfulness: every citation maps to a retrieved chunk.

    If the answer has no citations, returns 1.0 ONLY when the answer
    also has no substantive claims we can verify. A generator that
    omits citations altogether gets penalized at 0.5 (neither
    verifiable nor obviously hallucinating). This is a conservative
    midpoint — swap for an LLM-judge variant in a real pipeline.
    """
    retrieved_ids = {h.chunk.id for h in hits}
    if not ans.citations:
        # Empty context → can't be unfaithful. Otherwise: 0.5 penalty.
        return 1.0 if not hits else 0.5
    grounded = sum(1 for c in ans.citations if c.chunk_id in retrieved_ids)
    return grounded / len(ans.citations)


# ---------------------------------------------------------------------------
# Per-query + aggregate report shape.
# ---------------------------------------------------------------------------


@dataclass
class QueryReport:
    query: str
    topic: str
    context_precision: float
    context_recall: float
    answer_relevance: float
    faithfulness: float
    retrieved_ids: list[str]
    expected_ids: list[str]
    answer_text: str
    latency_ms: int | None


@dataclass
class AggregateReport:
    n_queries: int
    k: int
    mean_context_precision: float
    mean_context_recall: float
    mean_answer_relevance: float
    mean_faithfulness: float
    per_query: list[QueryReport]

    def as_json(self) -> str:
        return json.dumps(
            {
                "n_queries": self.n_queries,
                "k": self.k,
                "mean": {
                    "context_precision": round(self.mean_context_precision, 4),
                    "context_recall": round(self.mean_context_recall, 4),
                    "answer_relevance": round(self.mean_answer_relevance, 4),
                    "faithfulness": round(self.mean_faithfulness, 4),
                },
                "per_query": [asdict(q) for q in self.per_query],
            },
            indent=2,
        )


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def evaluate(goldens: tuple[Golden, ...], k: int) -> AggregateReport:
    """Run the pipeline on every golden and collect metrics.

    Raises NotImplementedError (propagated from upstream agents' stubs)
    if the pipeline isn't ready yet. Caller decides how to surface.
    """
    pipeline = build_pipeline(list(BASE_CHUNKS))
    per_query: list[QueryReport] = []

    for g in goldens:
        # Re-embed the query through the pipeline to get hits as the
        # pipeline would see them (exercises embed_query + search +
        # rerank, matching what `generate.answer` consumes).
        ans = pipeline.query(g.query, k=k)
        # Re-run retrieval to collect Hit records for precision/recall.
        from ragkit import embed as _embed
        from ragkit import rerank as _rerank
        qvec = _embed.embed_query(g.query)
        raw_hits = pipeline.idx.search(qvec, k=k)
        hits = _rerank.rerank(g.query, raw_hits)

        per_query.append(
            QueryReport(
                query=g.query,
                topic=g.topic,
                context_precision=context_precision(hits, g),
                context_recall=context_recall(hits, g),
                answer_relevance=answer_relevance(ans, g),
                faithfulness=faithfulness(ans, hits),
                retrieved_ids=[h.chunk.id for h in hits],
                expected_ids=list(g.expected_chunk_ids),
                answer_text=ans.text,
                latency_ms=ans.latency_ms,
            )
        )

    return AggregateReport(
        n_queries=len(per_query),
        k=k,
        mean_context_precision=_mean([q.context_precision for q in per_query]),
        mean_context_recall=_mean([q.context_recall for q in per_query]),
        mean_answer_relevance=_mean([q.answer_relevance for q in per_query]),
        mean_faithfulness=_mean([q.faithfulness for q in per_query]),
        per_query=per_query,
    )


# ---------------------------------------------------------------------------
# CLI — `uv run python scripts/eval.py run`.
# ---------------------------------------------------------------------------


@app.command()
def run(
    k: int = typer.Option(3, help="top-k retrieval depth"),
    json_out: str = typer.Option(
        "", help="optional path to write the full JSON report"
    ),
) -> None:
    """Run the eval suite and print a RAGAS-style summary."""
    try:
        report = evaluate(GOLDENS, k=k)
    except NotImplementedError as e:
        typer.echo(f"eval blocked: upstream stub — {e}")
        typer.echo("discharge the pending PRs (pa-ragkit-a01..a04), then re-run.")
        raise typer.Exit(code=2)

    typer.echo(f"ragkit eval · n={report.n_queries} · k={report.k}")
    typer.echo(
        f"  context_precision={report.mean_context_precision:.3f}"
        f"  context_recall={report.mean_context_recall:.3f}"
        f"  answer_relevance={report.mean_answer_relevance:.3f}"
        f"  faithfulness={report.mean_faithfulness:.3f}"
    )

    if json_out:
        Path(json_out).write_text(report.as_json())
        typer.echo(f"wrote detailed report to {json_out}")


@app.command("metrics")
def describe_metrics() -> None:
    """Describe each metric definition in human-readable form."""
    typer.echo(
        "context_precision · of retrieved top-k, fraction in golden set\n"
        "context_recall    · of golden chunks, fraction present in top-k\n"
        "answer_relevance  · fraction of expected keyword-phrases present\n"
        "                    in the answer text (lexical proxy)\n"
        "faithfulness      · fraction of answer citations that point at\n"
        "                    retrieved chunks (no hallucinated sources)\n"
    )


if __name__ == "__main__":
    app()
