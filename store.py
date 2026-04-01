import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

import config
from chunker import Chunk
from embedder import EmbeddedChunk


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int


class VectorStore:
    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []

    def build(self, embedded_chunks: list[EmbeddedChunk]) -> None:
        self._index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
        vectors = np.array(
            [ec.vector for ec in embedded_chunks], dtype=np.float32
        )
        self._index.add(vectors)
        self._chunks = [ec.chunk for ec in embedded_chunks]

    def save(self, index_dir: Path = config.INDEX_DIR) -> None:
        if self._index is None or not self._chunks:
            raise RuntimeError("Store is empty — call build() before save().")

        index_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(config.FAISS_INDEX_PATH))

        payload = {
            "model": config.EMBEDDING_MODEL,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunks": [asdict(chunk) for chunk in self._chunks],
        }
        config.CHUNKS_JSON_PATH.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def load(self, index_dir: Path = config.INDEX_DIR) -> None:
        if not config.FAISS_INDEX_PATH.exists() or not config.CHUNKS_JSON_PATH.exists():
            raise FileNotFoundError(
                f"No index found at {index_dir}. Run `python rag.py index` first."
            )

        self._index = faiss.read_index(str(config.FAISS_INDEX_PATH))

        payload = json.loads(config.CHUNKS_JSON_PATH.read_text(encoding="utf-8"))
        self._chunks = [Chunk(**c) for c in payload["chunks"]]

    def search(self, query_vector: list[float], k: int = config.TOP_K) -> list[RetrievalResult]:
        if self._index is None:
            raise RuntimeError("Store not loaded — call load() first.")

        query = np.array([query_vector], dtype=np.float32)
        scores, indices = self._index.search(query, k)

        results: list[RetrievalResult] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                continue
            results.append(RetrievalResult(
                chunk=self._chunks[idx],
                score=float(score),
                rank=rank,
            ))

        return results
