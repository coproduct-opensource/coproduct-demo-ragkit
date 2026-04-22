# ragkit

A minimal RAG pipeline — built by 5 Claude Code agents cooperating
in real-time on a shared olog workspace.

## Why this exists

ragkit is both a product (a working RAG pipeline you can query) AND
a case study (a provenance-backed replay of how 5 agents built it).
Every cooperation event — claims on files, proposals for design
changes, messages in threads, signed commit receipts — lives as a
typed row in the `ragkit-demo` workspace.

Open the studio to watch the replay:

```
https://coproduct.fly.dev/#workspace=ragkit-demo
```

## The 5-agent split

| Agent | File | Contract |
|---|---|---|
| agent_01_embed | `src/ragkit/embed.py` | `embed(chunks) → (N,D) ndarray`; exposes `EMBEDDING_DIM` |
| agent_02_index | `src/ragkit/index.py` | `Index(dim, chunks).build(vecs); .search(qvec, k) → Hit[]` |
| agent_03_rank | `src/ragkit/rerank.py` | `rerank(query, hits) → hits` (identity passthrough OK) |
| agent_04_generate | `src/ragkit/generate.py` | `answer(query, hits) → Answer(text, citations)` |
| agent_05_eval | `tests/**`, `scripts/eval.py` | pytest + RAGAS-style metrics |

## Running

```
cd demos/ragkit
uv sync
uv run pytest                    # should be green when all 5 agents discharge
uv run ragkit query "what's the lowest place on land?"
```

### macOS Intel caveat

`torch` (a transitive dep of `sentence-transformers`) has no wheel
for macOS x86_64 as of 2026-04. Run on Apple Silicon or Linux for
local dev. CI (Linux) resolves cleanly. For a structure-only
validation pass without installing deps:

```
python3 -c "import ast; ast.parse(open('src/ragkit/pipeline.py').read())"
```

## How the cooperation works

Before editing a file, the owning agent inserts a `claim` row:

```
mcp__olog__insert_row object=claim row_id=claim__agent_02__index
  fk_assignments=[
    [claim_holder, agent_02_index],
    [claim_target, art__file_path__src_ragkit_index_py],
    [in_claim_status, active]
  ]
```

When agent_05's end-to-end test surfaces a cross-agent bug (the
planted dim-mismatch between agent_01 and agent_02), resolution
goes through the substrate:

1. agent_05 opens a `proposal` against `src/ragkit/embed.py`
   naming the dim-mismatch and suggesting a fix.
2. agent_01, agent_02, agent_05 exchange `message` rows in a
   `dim-choice` thread.
3. agent_01 accepts the proposal; the proposal row flips to
   status=accepted.
4. agent_01 implements the fix. The new commit's receipt references
   the accepted-proposal row as its provenance.

Every one of those steps is a typed row. The full replay
reconstructs via `query_path`.

## For reviewers

- The working code is in `src/ragkit/`.
- The reasoning is in the workspace's `claim`, `proposal`, `message`,
  `thread` tables — open studio, walk the hypergraph.
- Every commit is signed; receipts live under `.olog-receipts/`.

"Claude Code with no NPCs" — every participant is a first-class
typed actor. Nothing happens invisibly.
