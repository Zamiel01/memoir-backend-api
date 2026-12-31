"""Simple JSON-backed vector store with cosine similarity search."""

from __future__ import annotations

import json
import math
import os
from typing import Optional

import numpy as np

STORE_PATH = os.path.join(os.path.dirname(__file__), "vectors.json")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """In-memory vector store persisted to JSON.

    Each record: {
        "event_id": str,
        "media_id": str,
        "embedding": list[float],
        "caption": str | None,
        "tags": list[str],
        "taken_at": int | None
    }
    """

    def __init__(self, path: str = STORE_PATH) -> None:
        self.path = path
        self.records: list[dict] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.records = json.load(f)
            except (json.JSONDecodeError, OSError):
                self.records = []
        else:
            self.records = []

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.records, f)

    def add(
        self,
        event_id: str,
        media_id: str,
        embedding: list[float],
        caption: Optional[str] = None,
        tags: Optional[list[str]] = None,
        taken_at: Optional[int] = None,
    ) -> None:
        # Remove existing record for same media_id if present
        self.records = [r for r in self.records if r["media_id"] != media_id]
        self.records.append(
            {
                "event_id": event_id,
                "media_id": media_id,
                "embedding": embedding,
                "caption": caption,
                "tags": tags or [],
                "taken_at": taken_at,
            }
        )
        self.save()

    def add_many(self, items: list[dict]) -> int:
        """Add many records. Returns count added."""
        for item in items:
            self.add(
                event_id=item["event_id"],
                media_id=item["media_id"],
                embedding=item["embedding"],
                caption=item.get("caption"),
                tags=item.get("tags"),
                taken_at=item.get("taken_at"),
            )
        return len(items)

    def search(
        self,
        query_embedding: list[float],
        event_id: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict]:
        """Return top-k records ranked by cosine similarity to query_embedding."""
        if not self.records:
            return []

        q = np.array(query_embedding, dtype=np.float32)
        scored: list[tuple[float, dict]] = []

        for record in self.records:
            if event_id is not None and record["event_id"] != event_id:
                continue
            emb = np.array(record["embedding"], dtype=np.float32)
            score = _cosine_similarity(q, emb)
            scored.append((score, record))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [record for _, record in scored[:limit]]

    def count(self, event_id: Optional[str] = None) -> int:
        if event_id is None:
            return len(self.records)
        return sum(1 for r in self.records if r["event_id"] == event_id)

    def clear(self) -> None:
        self.records = []
        self.save()
