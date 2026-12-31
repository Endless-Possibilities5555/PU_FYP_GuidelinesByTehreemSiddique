"""Safeguard A: only chunks above the similarity threshold count as evidence."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vector_store import VectorStore


@dataclass(frozen=True)
class Hit:
    source_id: str
    chunk: dict[str, Any]
    score: float


def retrieve(question: str, store: VectorStore, embedder: Any, top_k: int,
             threshold: float) -> list[Hit]:
    found = store.search(embedder.encode([question])[0], top_k)
    relevant = [(c, s) for c, s in found if s >= threshold]  # higher inner product = closer
    return [Hit(f"S{n}", c, s) for n, (c, s) in enumerate(relevant, start=1)]
