"""Memoir Search Backend API — FastAPI service.

Exposes a semantic search endpoint backed by FastEmbed (ONNX) embeddings
and a local JSON vector store. Run on AWS EC2 and reach via public IP:

    uvicorn main:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health          — service health + model status
    POST /search          — semantic search by text query
    POST /index           — index media items for an event
    GET  /stats           — vector store statistics
    DELETE /index/{event_id} — clear all embeddings for an event
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from embedder import UniversalEmbedder
from models import (
    HealthResponse,
    IndexRequest,
    IndexResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from store import VectorStore

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Memoir Search API",
    description="Semantic mood/moment search for the Memoir event platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to your frontend origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global singletons
# ---------------------------------------------------------------------------

embedder = UniversalEmbedder()
store = VectorStore()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check service health and whether the embedding model is loaded."""
    try:
        embedder._load()
        model_loaded = True
    except Exception:  # pragma: no cover
        model_loaded = False
    return HealthResponse(status="ok", model_loaded=model_loaded)


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Semantic search.

    Embeds the query text, computes cosine similarity against all indexed
    vectors (optionally scoped to one event), and returns the top `limit`
    matches ranked by relevance.
    """
    query_embedding = embedder.embed_text(req.query)
    results = store.search(
        query_embedding=query_embedding,
        event_id=req.event_id,
        limit=req.limit,
    )

    items = [
        SearchResultItem(
            media_id=r["media_id"],
            event_id=r["event_id"],
            score=UniversalEmbedder.cosine_similarity(query_embedding, r["embedding"]),
            caption=r.get("caption"),
            tags=r.get("tags", []),
            taken_at=r.get("taken_at"),
        )
        for r in results
    ]

    return SearchResponse(
        query=req.query,
        results=items,
        total=len(items),
    )


@app.post("/index", response_model=IndexResponse)
def index(req: IndexRequest) -> IndexResponse:
    """Index media items for an event.

    Each media item must include: id, caption, tags, taken_at. The caption
    and tags are combined into text and embedded via FastEmbed (BGE small),
    producing semantic vectors for search.
    """
    items: list[dict] = []
    skipped = 0

    for item in req.media_items:
        caption = item.get("caption") or ""
        tags = item.get("tags") or []
        text_content = f"{caption} {' '.join(tags)}".strip()
        if not text_content:
            skipped += 1
            continue
        try:
            embedding = embedder.embed_text(text_content)
            items.append(
                {
                    "event_id": req.event_id,
                    "media_id": item["id"],
                    "embedding": embedding,
                    "caption": item.get("caption"),
                    "tags": item.get("tags", []),
                    "taken_at": item.get("taken_at"),
                }
            )
        except Exception:
            skipped += 1

    store.add_many(items)
    return IndexResponse(
        event_id=req.event_id,
        indexed=len(items),
        skipped=skipped,
    )


@app.get("/stats")
def stats() -> dict:
    """Return vector store statistics."""
    return {
        "total_vectors": store.count(),
        "embedding_dimension": embedder.dimension,
        "model": embedder.model_name,
    }


@app.delete("/index/{event_id}")
def clear_event_index(event_id: str) -> dict:
    """Remove all indexed embeddings for a given event."""
    before = store.count(event_id)
    store.records = [r for r in store.records if r["event_id"] != event_id]
    store.save()
    return {"event_id": event_id, "removed": before - store.count(event_id)}
