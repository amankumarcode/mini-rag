from dataclasses import dataclass
from pathlib import Path

import nltk

import config


@dataclass(frozen=True)
class Chunk:
    text: str
    source_file: str
    chunk_index: int
    strategy_used: str


class Chunker:
    @staticmethod
    def chunk_file(file_path: Path, strategy: str = config.CHUNK_STRATEGY) -> list[Chunk]:
        text = file_path.read_text(encoding="utf-8")
        return Chunker.chunk_text(text, source_file=str(file_path), strategy=strategy)

    @staticmethod
    def chunk_text(text: str, source_file: str, strategy: str = config.CHUNK_STRATEGY) -> list[Chunk]:
        if strategy == "fixed":
            return Chunker._fixed(text, source_file)
        elif strategy == "sentence":
            return Chunker._sentence(text, source_file)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy!r}. Use 'fixed' or 'sentence'.")

    @staticmethod
    def _fixed(text: str, source_file: str) -> list[Chunk]:
        size = config.CHUNK_SIZE
        overlap = config.CHUNK_OVERLAP
        step = size - overlap

        chunks: list[Chunk] = []
        start = 0
        index = 0

        while start < len(text):
            end = start + size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    source_file=source_file,
                    chunk_index=index,
                    strategy_used="fixed",
                ))
                index += 1
            start += step

        return chunks

    @staticmethod
    def _sentence(text: str, source_file: str) -> list[Chunk]:
        nltk.download("punkt_tab", quiet=True)

        sentences = nltk.sent_tokenize(text)
        window = config.SENTENCE_WINDOW
        overlap = 1

        chunks: list[Chunk] = []
        index = 0
        start = 0

        while start < len(sentences):
            window_sentences = sentences[start : start + window]
            chunk_text = " ".join(window_sentences).strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    source_file=source_file,
                    chunk_index=index,
                    strategy_used="sentence",
                ))
                index += 1
            start += window - overlap

        return chunks
