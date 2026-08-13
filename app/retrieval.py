import json
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings
from .embeddings import embed_clip_text, embed_images, embed_text
from .schemas import Chunk, SearchHit


class HybridIndex:
    """Persistent modality-aware FAISS + BM25 index with weighted reciprocal rank fusion."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory or settings.data_dir
        self.directory.mkdir(parents=True, exist_ok=True)
        self.chunks: dict[str, Chunk] = {}
        self.documents: dict[str, dict] = {}
        self.indexes: dict[str, faiss.Index] = {}
        self.index_ids: dict[str, list[str]] = {}
        self.bm25: BM25Okapi | None = None
        self.sparse_ids: list[str] = []
        self.lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        chunks_file, docs_file = self.directory / "chunks.json", self.directory / "documents.json"
        if chunks_file.exists():
            self.chunks = {
                item["id"]: Chunk.model_validate(item)
                for item in json.loads(chunks_file.read_text())
            }
        if docs_file.exists():
            self.documents = json.loads(docs_file.read_text())
        if self.chunks:
            self._rebuild(persist=False)

    def _persist(self) -> None:
        (self.directory / "chunks.json").write_text(
            json.dumps([c.model_dump(mode="json") for c in self.chunks.values()])
        )
        (self.directory / "documents.json").write_text(json.dumps(self.documents, default=str))
        for modality, index in self.indexes.items():
            faiss.write_index(index, str(self.directory / f"{modality}.faiss"))

    def add(self, chunks: Iterable[Chunk], documents: Iterable[dict]) -> None:
        with self.lock:
            self.chunks.update({chunk.id: chunk for chunk in chunks})
            self.documents.update({doc["id"]: doc for doc in documents})
            self._rebuild(persist=True)

    def _rebuild(self, persist: bool) -> None:
        self.indexes, self.index_ids = {}, {}
        groups: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self.chunks.values():
            groups["image" if chunk.modality == "image" else "text"].append(chunk)
        for modality, group in groups.items():
            vectors = (
                embed_images([c.metadata["path"] for c in group])
                if modality == "image"
                else embed_text([c.content for c in group])
            )
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.indexes[modality], self.index_ids[modality] = index, [c.id for c in group]
        text_chunks = [c for c in self.chunks.values() if c.modality != "image"]
        self.sparse_ids = [c.id for c in text_chunks]
        self.bm25 = (
            BM25Okapi([c.content.lower().split() for c in text_chunks]) if text_chunks else None
        )
        if persist:
            self._persist()

    @staticmethod
    def _passes(chunk: Chunk, filters: dict[str, str]) -> bool:
        return all(str(chunk.metadata.get(key, "")) == value for key, value in filters.items())

    def search(
        self,
        query: str,
        top_k: int,
        modalities: list[str] | None = None,
        filters: dict[str, str] | None = None,
    ) -> tuple[list[SearchHit], float]:
        began, filters = time.perf_counter(), filters or {}
        allowed = set(modalities or ["text", "image", "table"])
        rrf: dict[str, float] = defaultdict(float)
        candidate_k = min(settings.candidate_k, max(len(self.chunks), 1))
        with self.lock:
            if "text" in self.indexes and allowed.intersection({"text", "table"}):
                _scores, positions = self.indexes["text"].search(embed_text([query]), candidate_k)
                for rank, pos in enumerate(positions[0], 1):
                    if pos >= 0:
                        chunk = self.chunks[self.index_ids["text"][pos]]
                        if chunk.modality in allowed and self._passes(chunk, filters):
                            rrf[chunk.id] += settings.dense_weight / (60 + rank)
            if "image" in self.indexes and "image" in allowed:
                _scores, positions = self.indexes["image"].search(
                    embed_clip_text(query), candidate_k
                )
                for rank, pos in enumerate(positions[0], 1):
                    if pos >= 0:
                        chunk = self.chunks[self.index_ids["image"][pos]]
                        if self._passes(chunk, filters):
                            rrf[chunk.id] += settings.dense_weight / (60 + rank)
            if self.bm25 and allowed.intersection({"text", "table"}):
                ranked = np.argsort(self.bm25.get_scores(query.lower().split()))[::-1][:candidate_k]
                for rank, pos in enumerate(ranked, 1):
                    chunk = self.chunks[self.sparse_ids[int(pos)]]
                    if chunk.modality in allowed and self._passes(chunk, filters):
                        rrf[chunk.id] += (1 - settings.dense_weight) / (60 + rank)
        hits = [
            SearchHit(
                chunk_id=cid,
                document_id=self.chunks[cid].document_id,
                content=self.chunks[cid].content,
                modality=self.chunks[cid].modality,
                score=round(score, 6),
                metadata=self.chunks[cid].metadata,
            )
            for cid, score in sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]
        ]
        return hits, round((time.perf_counter() - began) * 1000, 2)
