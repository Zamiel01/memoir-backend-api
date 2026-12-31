"""Universal Embedder wrapper for Memoir search backend.

Provides a unified interface for embedding text into a shared
vector space, enabling semantic search (e.g. query "bride dancing"
matches media items with captions/tags about weddings and dancing).

Backed by FastEmbed (ONNX Runtime) — no PyTorch, no CUDA, small model
downloads (~45 MB for BGE small). This is a drop-in replacement for the
previous sentence-transformers/CLIP backend — the store and API stay the same.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from fastembed import TextEmbedding
    _HAS_FASTEMBED = True
except ImportError:  # pragma: no cover
    _HAS_FASTEMBED = False


class UniversalEmbedder:
    """Unified text embedder backed by FastEmbed.

    Methods:
        embed_text(text) -> list[float]
        embed_image(image_path_or_url) -> list[float]
            (embeds the text content; for image search, callers should pass
            combined caption + tags text via the index endpoint)
        cosine_similarity(a, b) -> float
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Optional[str] = None,
    ) -> None:
        if not _HAS_FASTEMBED:
            raise RuntimeError(
                "fastembed is not installed. "
                "Run: pip install fastembed onnxruntime"
            )
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Embed a text string into the shared vector space."""
        model = self._load()
        embeddings = list(model.embed([text]))
        return embeddings[0].tolist()

    def embed_image(self, image_path: str) -> list[float]:
        """Embed text content into the shared vector space.

        Accepts any text string (caption, tags, or combined text).
        For image search, the index endpoint should pass a combined
        caption + tags string here rather than a raw file path.
        """
        model = self._load()
        embeddings = list(model.embed([image_path]))
        return embeddings[0].tolist()

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two embedding vectors."""
        x = np.array(a, dtype=np.float32)
        y = np.array(b, dtype=np.float32)
        dot = float(np.dot(x, y))
        nx = float(np.linalg.norm(x))
        ny = float(np.linalg.norm(y))
        if nx == 0.0 or ny == 0.0:
            return 0.0
        return dot / (nx * ny)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension (384 for BGE small)."""
        return 384
