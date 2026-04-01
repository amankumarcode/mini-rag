import argparse
import sys
from pathlib import Path

import anthropic

import config
from chunker import Chunker
from embedder import Embedder
from store import RetrievalResult, VectorStore


# --- Index mode ---

def cmd_index(docs_dir: Path, strategy: str) -> None:
    files = list(docs_dir.glob("**/*.md")) + list(docs_dir.glob("**/*.txt"))
    if not files:
        print(f"No .md or .txt files found in {docs_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[index] Found {len(files)} file(s). Chunking with strategy: {strategy!r}", file=sys.stderr)

    chunks = []
    for file in sorted(files):
        file_chunks = Chunker.chunk_file(file, strategy=strategy)
        print(f"[index]   {file.name}: {len(file_chunks)} chunk(s)", file=sys.stderr)
        chunks.extend(file_chunks)

    print(f"[index] Total chunks: {len(chunks)}. Embedding...", file=sys.stderr)

    embedder = Embedder()
    embedded_chunks = embedder.embed_chunks(chunks)

    store = VectorStore()
    store.build(embedded_chunks)
    store.save()

    print(f"[index] Index saved to {config.INDEX_DIR}", file=sys.stderr)


# --- Query mode ---

def cmd_query(question: str, k: int, strategy: str) -> None:
    store = VectorStore()
    store.load()

    embedder = Embedder()
    query_vector = embedder.embed_query(question)

    results = store.search(query_vector, k=k)

    prompt = _build_prompt(question, results)
    answer = _generate(prompt)

    print(answer)


def _build_prompt(question: str, results: list[RetrievalResult]) -> str:
    context_blocks = []
    for r in results:
        context_blocks.append(
            f"[Source: {r.chunk.source_file} | chunk {r.chunk.chunk_index} | score: {r.score:.3f}]\n"
            f"{r.chunk.text}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a helpful assistant that answers questions strictly based on the provided context.

<context>
{context}
</context>

<instructions>
- Answer the question using only the information in the context above.
- If the context does not contain enough information to answer the question, respond with:
  "I don't have enough information in the provided documents to answer that question."
- Do not speculate, infer beyond what is stated, or use outside knowledge.
- Be concise and direct.
</instructions>

<question>
{question}
</question>"""


def _generate(prompt: str) -> str:
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=config.GENERATION_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


# --- CLI ---

def main() -> None:
    parser = argparse.ArgumentParser(description="Mini RAG — index and query your docs")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Embed and index a docs folder")
    index_parser.add_argument("--docs", type=Path, default=config.DOCS_DIR)
    index_parser.add_argument("--strategy", choices=["fixed", "sentence"], default=config.CHUNK_STRATEGY)

    query_parser = subparsers.add_parser("query", help="Ask a question against the index")
    query_parser.add_argument("--question", required=True)
    query_parser.add_argument("--k", type=int, default=config.TOP_K)
    query_parser.add_argument("--strategy", choices=["fixed", "sentence"], default=config.CHUNK_STRATEGY)

    args = parser.parse_args()

    if args.command == "index":
        cmd_index(args.docs, args.strategy)
    elif args.command == "query":
        cmd_query(args.question, args.k, args.strategy)


if __name__ == "__main__":
    main()
