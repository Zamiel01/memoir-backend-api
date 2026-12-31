"""Pydantic request/response models for the Memoir search API."""

from typing import Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural language search query, e.g. 'bride dancing'")
    event_id: Optional[str] = Field(None, description="Optional event ID to scope the search")
    limit: int = Field(10, ge=1, le=100, description="Maximum number of results to return")


class SearchResultItem(BaseModel):
    media_id: str
    event_id: str
    score: float = Field(..., description="Cosine similarity score (0-1, higher = more relevant)")
    caption: Optional[str] = None
    tags: list[str] = []
    taken_at: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]
    total: int


class IndexRequest(BaseModel):
    event_id: str
    media_items: list[dict] = Field(..., description="List of media items with id, caption, tags, taken_at, and image_path/url")


class IndexResponse(BaseModel):
    event_id: str
    indexed: int
    skipped: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
