"""Answer generation — agent_04_generate OWNS this file.

Contract:

    def answer(query: str, hits: list[Hit]) -> Answer
        # Synthesize a final answer grounded in the retrieved
        # passages. Returns an Answer with:
        #   text: the response
        #   citations: list of Citation records pointing into the
        #              hits' chunks so the UI can highlight sources

agent_04 chooses the LLM provider. Anthropic is the default
(claude-haiku-4-5 for speed in the demo); any change needs a
proposal since it affects dev-time cost.
"""
from __future__ import annotations

import os
import re

from ragkit.types import Answer, Citation, Hit

# Model choice: Haiku 4.5 is the fastest + most cost-effective current
# Claude model. The ragkit demo is latency-sensitive (a reviewer runs
# `uv run ragkit query ...` interactively) and the synthesis task is
# extractive-plus-light-paraphrase — well within Haiku's wheelhouse.
_MODEL = "claude-haiku-4-5"

# max_tokens sized for grounded RAG answers: a few sentences with
# citations, not a long essay. Haiku caps at 64K but we only need ~1K.
_MAX_TOKENS = 1024


def answer(query: str, hits: list[Hit]) -> Answer:
    """Generate a grounded answer from retrieved hits.

    If `hits` is empty, returns an Answer with text explaining that
    no relevant passages were found. Citations are optional (may be
    empty list) but every substantive span in the response SHOULD
    have at least one Citation pointing at the grounding chunk.
    """
    if not hits:
        return Answer(
            text="No relevant passages were found for this query.",
            citations=[],
        )

    # NO-API-KEY fallback: extractive answer from the top hit. This
    # keeps CI green without a real API call and matches the honest
    # default of "show the source verbatim when you can't paraphrase."
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return _extractive_fallback(hits)

    try:
        return _claude_answer(query, hits)
    except Exception:
        # Network blip, rate limit, transient 5xx — degrade to the
        # extractive path rather than raising. The fallback is always
        # grounded in real retrieved text, so there's no risk of
        # hallucinated content.
        return _extractive_fallback(hits)


def _extractive_fallback(hits: list[Hit]) -> Answer:
    """Deterministic extractive answer — no LLM required."""
    top = hits[0]
    snippet = top.chunk.text[:200]
    text = f"Based on passage [0]: {snippet}"
    # The cited span is the snippet prefix; span_start/span_end index
    # into the source chunk text (not the generated answer), matching
    # the Citation contract in types.py.
    citation = Citation(
        chunk_id=top.chunk.id,
        span_start=0,
        span_end=len(snippet),
    )
    return Answer(text=text, citations=[citation])


def _claude_answer(query: str, hits: list[Hit]) -> Answer:
    """Call Haiku 4.5 to synthesize an answer citing passage numbers."""
    # Import lazily so the fallback path doesn't pay the import cost.
    import anthropic

    client = anthropic.Anthropic()

    passages = "\n\n".join(
        f"[{i}] {h.chunk.text}" for i, h in enumerate(hits)
    )

    system = (
        "You are a retrieval-augmented question answerer. Answer the "
        "user's question using ONLY information in the numbered "
        "passages. Cite each supporting passage inline with its number "
        "in square brackets, e.g., [0] or [2]. If the passages do not "
        "contain the answer, say so plainly. Keep the answer concise "
        "(1-3 sentences)."
    )

    user = f"Question: {query}\n\nPassages:\n{passages}"

    response = client.messages.create(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
    )

    text = "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()

    citations = _parse_citations(text, hits)

    return Answer(text=text, citations=citations)


# Matches [0], [12], etc. — passage index references Claude emits.
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _parse_citations(text: str, hits: list[Hit]) -> list[Citation]:
    """Extract Citation records from [N]-style inline references.

    For each `[N]` found in the answer, emit one Citation pointing at
    the full text span of hits[N].chunk (the UI can highlight the
    whole grounding chunk; finer span tracking is a future upgrade).
    Unique chunk_ids only — duplicate `[N]` references collapse.
    """
    seen: set[str] = set()
    citations: list[Citation] = []
    for match in _CITATION_PATTERN.finditer(text):
        idx = int(match.group(1))
        if idx < 0 or idx >= len(hits):
            # Claude hallucinated a passage number — skip it rather
            # than raise; the grounded citations we do have still
            # provide provenance.
            continue
        chunk = hits[idx].chunk
        if chunk.id in seen:
            continue
        seen.add(chunk.id)
        citations.append(
            Citation(
                chunk_id=chunk.id,
                span_start=0,
                span_end=len(chunk.text),
            )
        )
    return citations
