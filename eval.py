"""
Evaluation script — compares fixed vs sentence chunking strategies.

Usage:
    python eval.py --docs ./docs --questions eval_questions.txt
"""
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import config
from chunker import Chunker
from embedder import Embedder
from rag import _build_prompt, _generate
from store import RetrievalResult, VectorStore


@dataclass
class EvalResult:
    question: str
    strategy: str
    retrieved_sources: list[str]
    top_score: float
    retrieval_latency_ms: float
    answer: str
    grounded: bool


def load_questions(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [line.strip() for line in lines if line.strip()]
    if not questions:
        print(f"No questions found in {path}", file=sys.stderr)
        sys.exit(1)
    return questions


def build_store(docs_dir: Path, strategy: str, embedder: Embedder) -> VectorStore:
    files = list(docs_dir.glob("**/*.md")) + list(docs_dir.glob("**/*.txt"))
    chunks = []
    for file in sorted(files):
        chunks.extend(Chunker.chunk_file(file, strategy=strategy))

    embedded = embedder.embed_chunks(chunks)
    store = VectorStore()
    store.build(embedded)
    return store


def is_grounded(answer: str) -> bool:
    refusal_phrases = [
        "i don't have enough information",
        "not mentioned",
        "not provided",
        "cannot answer",
        "no information",
    ]
    lowered = answer.lower()
    refused = any(phrase in lowered for phrase in refusal_phrases)
    too_short = len(answer.strip()) < 20
    return not refused and not too_short


def run_eval(question: str, strategy: str, store: VectorStore, embedder: Embedder) -> EvalResult:
    query_vector = embedder.embed_query(question)

    t0 = time.perf_counter()
    results = store.search(query_vector, k=config.TOP_K)
    latency_ms = (time.perf_counter() - t0) * 1000

    prompt = _build_prompt(question, results)
    answer = _generate(prompt)

    return EvalResult(
        question=question,
        strategy=strategy,
        retrieved_sources=[
            f"{Path(r.chunk.source_file).name}[{r.chunk.chunk_index}]"
            for r in results
        ],
        top_score=results[0].score if results else 0.0,
        retrieval_latency_ms=latency_ms,
        answer=answer,
        grounded=is_grounded(answer),
    )


def print_table(rows: list[tuple[EvalResult, EvalResult]]) -> None:
    col_q = 42
    col_strategy = 10
    col_sources = 36
    col_score = 7
    col_latency = 10
    col_grounded = 8
    total = col_q + col_strategy + col_sources + col_score + col_latency + col_grounded + 13

    header = (
        f"{'Question':<{col_q}} "
        f"{'Strategy':<{col_strategy}} "
        f"{'Top Chunks':<{col_sources}} "
        f"{'Score':>{col_score}} "
        f"{'Latency':>{col_latency}} "
        f"{'Grounded':<{col_grounded}}"
    )
    print("\n" + "=" * total)
    print("CHUNKING STRATEGY COMPARISON")
    print("=" * total)
    print(header)
    print("-" * total)

    for fixed, sentence in rows:
        for result in (fixed, sentence):
            q_display = result.question[:col_q] if result.strategy == "fixed" else " " * col_q
            sources_display = ", ".join(result.retrieved_sources[:3])
            if len(sources_display) > col_sources:
                sources_display = sources_display[: col_sources - 1] + "…"
            grounded_display = "YES" if result.grounded else "NO"

            print(
                f"{q_display:<{col_q}} "
                f"{result.strategy:<{col_strategy}} "
                f"{sources_display:<{col_sources}} "
                f"{result.top_score:>{col_score}.3f} "
                f"{result.retrieval_latency_ms:>{col_latency - 2}.1f}ms "
                f"{grounded_display:<{col_grounded}}"
            )
        print("-" * total)

    # Summary
    fixed_grounded = sum(1 for f, _ in rows if f.grounded)
    sentence_grounded = sum(1 for _, s in rows if s.grounded)
    fixed_avg_score = sum(f.top_score for f, _ in rows) / len(rows)
    sentence_avg_score = sum(s.top_score for _, s in rows) / len(rows)
    fixed_avg_latency = sum(f.retrieval_latency_ms for f, _ in rows) / len(rows)
    sentence_avg_latency = sum(s.retrieval_latency_ms for _, s in rows) / len(rows)

    print("\nSUMMARY")
    print(f"{'':>54} {'fixed':<10} {'sentence':<10}")
    print(f"{'Grounded answers':>54} {fixed_grounded}/{len(rows):<9} {sentence_grounded}/{len(rows)}")
    print(f"{'Avg top-1 score':>54} {fixed_avg_score:<10.3f} {sentence_avg_score:.3f}")
    print(f"{'Avg retrieval latency':>54} {fixed_avg_latency:<8.1f}ms {sentence_avg_latency:.1f}ms")
    print("=" * total + "\n")


def print_answers(rows: list[tuple[EvalResult, EvalResult]]) -> None:
    for fixed, sentence in rows:
        print(f"\nQ: {fixed.question}")
        print(f"  [fixed]    {fixed.answer[:200].strip()}{'...' if len(fixed.answer) > 200 else ''}")
        print(f"  [sentence] {sentence.answer[:200].strip()}{'...' if len(sentence.answer) > 200 else ''}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval — compare chunking strategies")
    parser.add_argument("--docs", type=Path, default=config.DOCS_DIR)
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("eval_questions.txt"),
        help="Path to a text file with one question per line",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    print(f"[eval] Loaded {len(questions)} question(s) from {args.questions}", file=sys.stderr)

    print("[eval] Building indexes for both strategies...", file=sys.stderr)
    embedder = Embedder()
    fixed_store = build_store(args.docs, "fixed", embedder)
    sentence_store = build_store(args.docs, "sentence", embedder)

    rows: list[tuple[EvalResult, EvalResult]] = []
    for i, question in enumerate(questions, start=1):
        print(f"[eval] Question {i}/{len(questions)}: {question}", file=sys.stderr)
        fixed_result = run_eval(question, "fixed", fixed_store, embedder)
        sentence_result = run_eval(question, "sentence", sentence_store, embedder)
        rows.append((fixed_result, sentence_result))

    print_table(rows)
    print_answers(rows)


if __name__ == "__main__":
    main()
