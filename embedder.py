import sys
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

import config
from chunker import Chunk


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    vector: list[float]
    token_count: int


class Embedder:
    def __init__(self) -> None:
        self._model = SentenceTransformer(config.EMBEDDING_MODEL)

    def embed_chunks(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        results: list[EmbeddedChunk] = []

        for batch_start in range(0, len(chunks), config.EMBEDDING_BATCH_SIZE):
            batch = chunks[batch_start : batch_start + config.EMBEDDING_BATCH_SIZE]
            texts = [chunk.text for chunk in batch]

            vectors = self._model.encode(texts, show_progress_bar=False)

            for chunk, vector in zip(batch, vectors):
                normalized = _normalize(vector.tolist())
                results.append(EmbeddedChunk(
                    chunk=chunk,
                    vector=normalized,
                    token_count=len(chunk.text.split()),
                ))

        total_tokens = sum(r.token_count for r in results)
        print(
            f"[embedder] {len(chunks)} chunks | ~{total_tokens} tokens | cost: $0.00 (local model)",
            file=sys.stderr,
        )

        return results

    def embed_query(self, query: str) -> list[float]:
        vector = self._model.encode([query], show_progress_bar=False)[0]
        return _normalize(vector.tolist())


def _normalize(vector: list[float]) -> list[float]:
    arr = np.array(vector, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr.tolist()
    return (arr / norm).tolist()
