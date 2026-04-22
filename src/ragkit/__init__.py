"""ragkit — minimal RAG pipeline.

Five agents cooperate on this codebase:
  agent_01_embed     → src/ragkit/embed.py
  agent_02_index     → src/ragkit/index.py
  agent_03_rank      → src/ragkit/rerank.py
  agent_04_generate  → src/ragkit/generate.py
  agent_05_eval      → tests/ + scripts/eval.py

Every cooperation event (claims, proposals, messages, threads) is a
row in the `ragkit-demo` olog workspace. The project is both the
product AND the case study — the replay history is the pitch.
"""
from ragkit.types import Chunk, Hit, Answer

__all__ = ["Chunk", "Hit", "Answer"]
