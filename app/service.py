import asyncio
import json
import uuid
from pathlib import Path

import httpx

from .config import settings
from .parsers import parse_file
from .retrieval import HybridIndex
from .schemas import Document, SearchRequest, SearchResponse


class RAGService:
    def __init__(self) -> None:
        self.upload_dir = settings.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.index = HybridIndex(settings.data_dir / "index")

    def ingest_path(
        self,
        source: Path,
        original_name: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> Document:
        document = Document(
            id=str(uuid.uuid4()), filename=original_name or source.name, content_type=content_type
        )
        chunks = parse_file(source, document.id)
        document.chunk_count = len(chunks)
        self.index.add(chunks, [document.model_dump(mode="json")])
        return document

    def search(self, request: SearchRequest) -> SearchResponse:
        hits, latency = self.index.search(
            request.query, request.top_k, request.modalities, request.filters
        )
        return SearchResponse(query=request.query, results=hits, latency_ms=latency)

    async def answer(self, query: str, sources: list) -> str:
        context = "\n\n".join(f"[{i + 1}] {hit.content}" for i, hit in enumerate(sources))
        if settings.enable_generation and settings.llm_base_url and settings.llm_model:
            payload = {
                "model": settings.llm_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer only from the supplied context. Cite [n] sources. If insufficient, say so.",
                    },
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
                ],
                "temperature": 0.1,
            }
            headers = (
                {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
            )
            async with httpx.AsyncClient(timeout=45) as client:
                response = await client.post(
                    f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
        if not sources:
            return "I could not find relevant material in the knowledge base."
        return f"Based on the retrieved knowledge base: {sources[0].content} [1]"

    async def stream_answer(self, query: str, sources: list):
        answer = await self.answer(query, sources)
        for word in answer.split(" "):
            yield f"event: token\ndata: {json.dumps({'token': word + ' '})}\n\n"
            await asyncio.sleep(0)
        yield f"event: sources\ndata: {json.dumps([{'document_id': s.document_id, 'chunk_id': s.chunk_id, 'score': s.score, 'metadata': s.metadata} for s in sources])}\n\n"
        yield "event: done\ndata: {}\n\n"
