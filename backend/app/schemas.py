from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ImageAssetRead(BaseModel):
    id: int
    filename: str
    thumbnail_url: str | None = None
    image_url: str | None = None
    width: int | None = None
    height: int | None = None
    file_size: int | None = None
    caption: str | None = None
    tags: list[str] = Field(default_factory=list)
    dominant_colors: list[str] = Field(default_factory=list)
    created_at: str | None = None


class UploadResponse(BaseModel):
    success: bool
    image_ids: list[int]
    message: str


class IndexResponse(BaseModel):
    success: bool
    indexed: int
    failed: int
    processed: int | None = None
    skipped: int | None = None
    clip_model_key: str | None = None
    clip_model_dir: str | None = None
    clip_embedding_dim: int | None = None


class TextSearchRequest(BaseModel):
    query: str
    top_k: int = 12
    weights: dict[str, float] | None = None
    clip_model: str | None = None
    clip_model_dir: str | None = None


class ImageSearchRequest(BaseModel):
    image_id: int
    top_k: int = 12
    clip_model: str | None = None
    clip_model_dir: str | None = None


class AgentChatRequest(BaseModel):
    message: str
    top_k: int = 12
    clip_model: str | None = None
    clip_model_dir: str | None = None


class SearchResult(BaseModel):
    id: int
    filename: str
    thumbnail_url: str | None
    image_url: str | None
    caption: str | None
    tags: list[str]
    dominant_colors: list[str]
    score: float | None
    explain: str | None


class SearchResponse(BaseModel):
    query: str | None = None
    image_id: int | None = None
    latency_ms: float
    results: list[dict[str, Any]]


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[dict[str, Any]]
    results: list[dict[str, Any]] = Field(default_factory=list)
    albums: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float | None = None
