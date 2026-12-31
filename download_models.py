"""Pre-download the CLIP embedding model so it's cached on the instance."""

from __future__ import annotations

from embedder import UniversalEmbedder


def main() -> None:
    print("Loading CLIP model (this downloads ~180 MB on first run)...")
    embedder = UniversalEmbedder(model_name="clip-ViT-B-32")
    # Force load by embedding a dummy text
    vec = embedder.embed_text("warmup")
    print(f"Model loaded. Embedding dimension: {embedder.dimension}")
    print(f"Sample embedding (first 5 values): {vec[:5]}")


if __name__ == "__main__":
    main()
