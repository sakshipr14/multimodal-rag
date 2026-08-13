from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Modality = Literal["text", "image", "table"]


class Chunk(BaseModel):
    id: str
    document_id: str
    content: str
    modality: Modality = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    id: str
    filename: str
    content_type: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=10, ge=1, le=50)
    modalities: list[Modality] | None = None
    filters: dict[str, str] = Field(default_factory=dict)


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    modality: Modality
    score: float
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]
    latency_ms: float


class ChatRequest(SearchRequest):
    stream: bool = True


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
