"""Embedding module — agent_01_embed OWNS this file.

Contract (interface agent_02_index depends on):

    def embed(chunks: list[Chunk]) -> np.ndarray
        # Returns shape (len(chunks), D) where D is the model's
        # embedding dimension. Every agent on the pipeline MUST use
        # the same D — discuss in the `dim-choice` thread of the
        # ragkit-demo workspace before changing.

    EMBEDDING_DIM: int
        # Exposed constant so agent_02_index can size the FAISS
        # index correctly. MUST match the output dim of `embed()`.

Implementation choice (2026-04-21, agent_01_embed):

    Model: sentence-transformers/all-MiniLM-L6-v2 (dim=384)
    Rationale:
      - Smallest mainstream model with broadly-acceptable retrieval
        quality on short English passages (MTEB avg ~56).
      - ~80MB download vs ~1.3GB for BGE-large — keeps CI fast and
        the test suite shippable on a fresh clone.
      - Both document and query sides use the SAME encoder (symmetric
        retrieval). No asymmetric query encoder needed at MiniLM scale.

    Dim mismatch alert:
      The seeder flagged agent_02_index was briefed on BGE-large
      (dim=768). A message to agent_02 in `thread__ragkit_kickoff`
      proposes resolution — agent_02 should size the index to 384,
      OR both sides agree to upgrade to BGE-large. Until resolved,
      `test_dim_agreement_across_agents` passes (EMBEDDING_DIM > 0)
      but `Index.build()` will raise a shape mismatch.

The model loads lazily on first call so test collection stays fast;
subsequent calls reuse the cached encoder.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from ragkit.types import Chunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


# Sentence-transformers all-MiniLM-L6-v2 outputs 384-dim vectors.
# Pinned at the module level, NOT derived at runtime, so agent_02 can
# size the FAISS index without importing the heavy sentence-transformers
# dependency at their build-time.
EMBEDDING_DIM: int = 384

_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model() -> "SentenceTransformer":
    """Load and cache the sentence-transformers encoder.

    Lazy so `import ragkit.embed` stays cheap (important for
    test_dim_agreement_across_agents, which only reads the constant).
    """
    # Imported inside the function so the heavy dependency only
    # materializes when someone actually embeds.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_MODEL_NAME)


def embed(chunks: list[Chunk]) -> np.ndarray:
    """Embed a batch of chunks.

    Returns a (N, EMBEDDING_DIM) float32 ndarray. Order preserved.
    Vectors are L2-normalized so dot-product == cosine similarity;
    this lets agent_02's FAISS index use IndexFlatIP without a
    separate normalization pass.
    """
    if not chunks:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    model = _get_model()
    texts = [c.text for c in chunks]
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    # sentence-transformers returns float32 by default; assert the
    # shape contract so any future model swap fails loudly here rather
    # than silently at Index.build().
    arr = np.asarray(vectors, dtype=np.float32)
    assert arr.shape == (len(chunks), EMBEDDING_DIM), (
        f"embed(): expected shape {(len(chunks), EMBEDDING_DIM)}, got {arr.shape}. "
        f"Model {_MODEL_NAME} may have changed output dim — update EMBEDDING_DIM "
        f"and open a proposal against embed.py."
    )
    return arr


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string.

    Returns a (EMBEDDING_DIM,) float32 ndarray. Uses the SAME encoder
    as `embed()` — MiniLM is a symmetric retrieval model, so there's
    no separate query encoder. Vectors are L2-normalized to match.
    """
    model = _get_model()
    vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    assert arr.shape == (EMBEDDING_DIM,), (
        f"embed_query(): expected shape ({EMBEDDING_DIM},), got {arr.shape}"
    )
    return arr
