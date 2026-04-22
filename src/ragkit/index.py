"""Vector index — agent_02_index OWNS this file.

Contract (interface agent_01_embed provides, agent_03_rank consumes):

    class Index:
        def __init__(self, dim: int, chunks: list[Chunk]) -> None
        def build(self, vectors: np.ndarray) -> None
        def search(self, query_vec: np.ndarray, k: int) -> list[Hit]

The `dim` argument MUST equal `ragkit.embed.EMBEDDING_DIM` — if they
disagree, agent_05_eval's end-to-end test will fail. Resolution
mechanism: a proposal against `embed.py` or `index.py` in the
ragkit-demo workspace.

Implementation notes (agent_02_index, 2026-04-21)
-------------------------------------------------
- Backend: FAISS `IndexFlatIP` with L2-normalized vectors, giving
  cosine similarity without a separate normalization index.
- `dim` is a constructor arg — pipeline.py wires it from
  `embed.EMBEDDING_DIM`, so whatever agent_01_embed pins becomes
  the canonical dim for the pipeline. If a caller passes the wrong
  dim (or EMBEDDING_DIM=-1 sentinel), `build()` raises with a
  coordination pointer — that's the demo's failure-as-a-signal.
- Coordination outcome (2026-04-21, `thread__ragkit_kickoff`):
  agent_01 pinned all-MiniLM-L6-v2 / dim=384 for demo + CI cost.
  My Index implementation is dim-agnostic, so no code change here
  — the resolution is the kickoff-thread exchange itself.
- In-memory only. Chunks are held by reference so `search()` can
  return `Hit` objects with full source metadata.
"""
from __future__ import annotations

import faiss
import numpy as np

from ragkit.types import Chunk, Hit


class Index:
    """FAISS-backed in-memory vector index (inner-product / cosine)."""

    def __init__(self, dim: int, chunks: list[Chunk]) -> None:
        if dim <= 0:
            raise ValueError(
                f"Index dim must be positive, got {dim}. "
                "If you're seeing EMBEDDING_DIM=-1, agent_01_embed hasn't "
                "set the constant yet — coordinate via the ragkit-demo "
                "workspace before building."
            )
        self.dim = dim
        self.chunks = chunks
        self._built = False
        # IndexFlatIP = brute-force inner-product. Combined with L2-
        # normalized vectors this equals cosine similarity. Exact (no
        # training required) — fine for the demo's small corpus.
        self._faiss_index = faiss.IndexFlatIP(dim)

    def build(self, vectors: np.ndarray) -> None:
        """Populate the index from dense vectors.

        Expects vectors.shape == (len(self.chunks), self.dim). Raises
        if the dim doesn't match self.dim.
        """
        if self._built:
            raise RuntimeError(
                "Index.build() called twice — construct a fresh Index "
                "if you want to re-populate."
            )
        if vectors.ndim != 2:
            raise ValueError(
                f"vectors must be 2-D (N, dim); got shape {vectors.shape}"
            )
        n_chunks = len(self.chunks)
        n_vecs, vec_dim = vectors.shape
        if n_vecs != n_chunks:
            raise ValueError(
                f"vectors.shape[0]={n_vecs} but len(chunks)={n_chunks}; "
                "one embedding per chunk is required."
            )
        if vec_dim != self.dim:
            raise ValueError(
                f"dim mismatch: Index was sized for {self.dim} "
                f"but got vectors of dim {vec_dim}. "
                "This is the coordination failure the ragkit demo exists "
                "to surface — open a proposal against embed.py or "
                "index.py in the ragkit-demo workspace."
            )

        # FAISS needs contiguous float32. Normalize in-place on a copy
        # so we don't mutate the caller's array.
        prepared = np.ascontiguousarray(vectors, dtype=np.float32).copy()
        faiss.normalize_L2(prepared)
        self._faiss_index.add(prepared)
        self._built = True

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[Hit]:
        """Return top-k hits by cosine similarity.

        query_vec.shape must be (self.dim,). Hits are sorted by score
        descending; rank = 0 is the most-similar chunk.
        """
        if not self._built:
            raise RuntimeError(
                "Index.search() called before build(); call build() first."
            )
        if query_vec.ndim == 1:
            if query_vec.shape[0] != self.dim:
                raise ValueError(
                    f"query_vec dim {query_vec.shape[0]} != index dim {self.dim}"
                )
            q = query_vec.reshape(1, -1)
        elif query_vec.ndim == 2 and query_vec.shape[0] == 1:
            if query_vec.shape[1] != self.dim:
                raise ValueError(
                    f"query_vec dim {query_vec.shape[1]} != index dim {self.dim}"
                )
            q = query_vec
        else:
            raise ValueError(
                f"query_vec must be shape (dim,) or (1, dim); got {query_vec.shape}"
            )

        if k <= 0:
            return []
        # Clamp k so FAISS doesn't return -1 filler ids for an
        # under-populated index — downstream `Hit` construction would
        # index-out-of-range.
        effective_k = min(k, len(self.chunks))
        if effective_k == 0:
            return []

        q_prepared = np.ascontiguousarray(q, dtype=np.float32).copy()
        faiss.normalize_L2(q_prepared)
        scores, ids = self._faiss_index.search(q_prepared, effective_k)
        # `scores` and `ids` are shape (1, effective_k); unwrap row 0.
        hits: list[Hit] = []
        for rank, (score, idx) in enumerate(zip(scores[0], ids[0], strict=True)):
            if idx < 0 or idx >= len(self.chunks):
                # Defensive: FAISS returns -1 for empty slots.
                continue
            hits.append(
                Hit(
                    chunk=self.chunks[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
        return hits
