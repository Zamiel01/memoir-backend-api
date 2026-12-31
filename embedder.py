"""Universal Embedder wrapper for Memoir search backend.

Provides a unified interface for embedding text and images into a shared
vector space, enabling cross-modal semantic search (e.g. query "bride dancing"
and match against event photos).

Currently backed by CLIP (ViT-B/32) via sentence-transformers, which produces
512-dimensional L2-normalized vectors for both text and images in the same
space. This is a drop-in replacement for MediaPipe Universal Embedder /
EmbeddingGemma — swap the model loader if you later switch to the .litertlm
bundle via MediaPipe's Python SDK.
"""

from __future__ import annotations

from io import BytesIO
from typing import Optional
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except ImportError:  # pragma: no cover
    _HAS_ST = False


class UniversalEmbedder:
    """Unified text + image embedder.

    Methods:
        embed_text(text) -> list[float]
        embed_image(image_path_or_url) -> list[float]
        cosine_similarity(a, b) -> float
    """

    def __init__(self, model_name: str = "clip-ViT-B-32", device: Optional[str] = None) -> None:
        if not _HAS_ST:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            )
        self.model_name = model_name
        self.device = device
        self._model: Optional[SentenceTransformer] = None

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Embed a text string into the shared vector space."""
        model = self._load()
        vec = model.encode([text], convert_to_numpy=True, normalize_embeddings=True)
        return vec[0].tolist()

    def embed_image(self, image_path: str) -> list[float]:
        """Embed an image file into the shared vector space.

        Accepts a local file path or an HTTP(S) URL. Images are loaded via
        Pillow and converted to RGB before being passed to CLIP.
        """
        model = self._load()

        if image_path.startswith(("http://", "https://")):
            req = Request(
                image_path,
                headers={"User-Agent": "Mozilla/5.0 (Memoir Search Backend)"},
            )
            with urlopen(req) as resp:
                img = Image.open(BytesIO(resp.read())).convert("RGB")
        else:
            img = Image.open(image_path).convert("RGB")

        vec = model.encode([img], convert_to_numpy=True, normalize_embeddings=True)
        return vec[0].tolist()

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
        """Return the embedding dimension (512 for CLIP ViT-B/32)."""
        return 512
