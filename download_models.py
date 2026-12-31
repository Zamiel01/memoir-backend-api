"""Pre-download the FastEmbed model so it's cached on the instance."""

from __future__ import annotations

from embedder import UniversalEmbedder


def main() -> None:
    print("Loading FastEmbed model (downloads ~45 MB on first run)...")
    embedder = UniversalEmbedder(model_name="BAAI/bge-small-en-v1.5")
    vec = embedder.embed_text("warmup")
    print(f"Model loaded. Embedding dimension: {embedder.dimension}")
    print(f"Sample embedding (first 5 values): {vec[:5]}")


if __name__ == "__main__":
    main()
