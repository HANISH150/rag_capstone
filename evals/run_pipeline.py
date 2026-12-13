# evals/run_pipeline.py
# Purpose: run every golden question through the RAG pipeline in "naive" and/or
# "final" mode, and save the answer + retrieved chunks + timings to a JSON file.
# This file does NOT score anything. Scoring comes later (Steps 4 and 5).
#
# Run from the project root, with the FastAPI server STOPPED:
#   python -m evals.run_pipeline --mode both

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from app.config import settings
from app.llm import LLMClient
from app.retrieval import BM25Index, Embedder, HybridRetriever, Reranker, VectorStore
from evals.validate_dataset import GoldenItem, load_golden_dataset

# Folder where result files are saved
RESULTS_DIR = Path("evals/results")


# ----------------------------------------------------------------------
# The two retrieval modes. Both return a list of chunk dictionaries.
# ----------------------------------------------------------------------

def retrieve_naive(retriever: HybridRetriever, question: str) -> list[dict]:
    """NAIVE (the 'before'): dense search only. No BM25, no RRF, no reranker, no score gate."""
    # Embed the question (the BGE prefix is added inside embed_query)
    query_vector = retriever.embedder.embed_query(question)
    # Take the top 5 directly. 5 = same number of chunks the final mode sends to Gemini,
    # so both modes give Gemini the same amount of context (a fair comparison)
    return retriever.store.search(query_vector, settings.rerank_top_n)

def retrieve_hybrid(retriever: HybridRetriever, question: str) -> list[dict]:
    """HYBRID (the middle step): dense + BM25 merged with RRF. NO reranker, NO score gate."""
    # hybrid_search() is the same method the app now uses. Keep the top 5 like the other modes.
    return retriever.hybrid_search(question)[: settings.rerank_top_n]

def retrieve_final(retriever: HybridRetriever, question: str) -> list[dict]:
    """FINAL (the Day 32 pipeline): hybrid -> rerank -> score gate."""
    # retrieve_reranked() always runs the Day 32 pipeline, whatever settings.use_reranker says,
    # so this mode keeps measuring the same thing even after we changed the app's default.
    return retriever.retrieve_reranked(question)


# Lookup table so we can pick the function by its mode name
RETRIEVERS = {"naive": retrieve_naive, "hybrid": retrieve_hybrid, "final": retrieve_final}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def build_pipeline() -> tuple[HybridRetriever, LLMClient]:
    """Load the same heavy objects that main.py loads in lifespan, once."""
    embedder = Embedder()                                   # BGE model
    store = VectorStore(dimension=embedder.dimension)       # opens the local Qdrant folder
    retriever = HybridRetriever(embedder, store, BM25Index(), Reranker())
    retriever.refresh_bm25()                                # build keyword index from stored chunks
    return retriever, LLMClient()


def preflight(retriever: HybridRetriever, items: list[GoldenItem]) -> None:
    """Check the database actually contains the PDF our questions are about."""
    stored = retriever.store.get_all_chunks()
    sources = sorted({chunk["source"] for chunk in stored})
    print(f"Chunks in database : {len(stored)}")
    print(f"Files in database  : {sources}")

    # Which files does the dataset expect?
    wanted = {item.source_file for item in items if item.source_file}
    missing = wanted - set(sources)
    if missing:
        raise SystemExit(
            f"\nERROR: the dataset expects {sorted(missing)} but the database does not have it.\n"
            "Ingest the PDF first, or fix 'source_file' in the dataset so the names match exactly."
        )
    extra = set(sources) - wanted
    if extra:
        print(f"Note: database also has other files {sorted(extra)}. They will compete in retrieval.")
    print()


def generate_with_retry(llm: LLMClient, question: str, chunks: list[dict], attempts: int = 4) -> str:
    """Call Gemini; if it fails (rate limit, network), wait and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return llm.answer(question, chunks)    # collects the whole streamed answer into one string
        except Exception as error:
            if attempt == attempts:
                raise                              # out of attempts: let the caller record the error
            wait = 5 * 2 ** (attempt - 1)          # waits 5s, 10s, 20s
            print(f"    Gemini error ({error}). Retrying in {wait}s...")
            time.sleep(wait)


def run_one(item: GoldenItem, mode: str, retriever: HybridRetriever,
            llm: LLMClient, delay: float) -> dict:
    """Run ONE question and return everything we want to remember about it."""
    record = {
        "id": item.id,
        "question_type": item.question_type,
        "question": item.question,
        "expected_answer": item.expected_answer,
        "mode": mode,
        "answer": "",
        "retrieved": [],
        "retrieval_ms": None,
        "generation_ms": None,
        "error": None,
    }
    try:
        # --- Step A: retrieval (timed) ---
        started = time.perf_counter()
        chunks = RETRIEVERS[mode](retriever, item.question)
        record["retrieval_ms"] = round((time.perf_counter() - started) * 1000)

        # Save the FULL chunk text: later steps check evidence phrases against it
        record["retrieved"] = [
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                # naive hits carry a cosine "score", hybrid hits an "rrf_score",
                # final hits a "rerank_score". They are NOT comparable across modes.
                "score": chunk.get("rerank_score", chunk.get("rrf_score", chunk.get("score"))),
            }
            for chunk in chunks
        ]

        # --- Step B: generation (timed). Empty chunks -> refusal message, no Gemini call ---
        started = time.perf_counter()
        record["answer"] = generate_with_retry(llm, item.question, chunks)
        record["generation_ms"] = round((time.perf_counter() - started) * 1000)

        # Pause between real Gemini calls to stay under free-tier rate limits
        if chunks:
            time.sleep(delay)

    except Exception as error:
        # One bad question should not kill the whole run
        record["error"] = str(error)

    return record


def run_mode(mode: str, items: list[GoldenItem], retriever: HybridRetriever,
             llm: LLMClient, delay: float) -> list[dict]:
    """Run all questions in one mode, printing a short progress line for each."""
    print(f"===== MODE: {mode.upper()} =====")
    records = []
    for number, item in enumerate(items, start=1):
        record = run_one(item, mode, retriever, llm, delay)
        records.append(record)

        if record["error"]:
            print(f"[{number}/{len(items)}] {item.id} ({item.question_type}) ERROR: {record['error']}")
        else:
            preview = record["answer"][:70].replace("\n", " ")
            print(f"[{number}/{len(items)}] {item.id} ({item.question_type}) "
                  f"chunks={len(record['retrieved'])} "
                  f"retr={record['retrieval_ms']}ms gen={record['generation_ms']}ms | {preview}")
    print()
    return records


def save_results(mode: str, records: list[dict]) -> None:
    """Write results to a timestamped file AND to <mode>_latest.json (what later steps read)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    payload = {
        "mode": mode,
        "created": stamp,
        # Snapshot of the settings, so we remember WHAT we tested
        "settings": {
            "gemini_model": settings.gemini_model,
            "embedding_model": settings.embedding_model_name,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieve_top_k": settings.retrieve_top_k,
            "rerank_top_n": settings.rerank_top_n,
            "min_rerank_score": settings.min_rerank_score,
        },
        "records": records,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    (RESULTS_DIR / f"{mode}_{stamp}.json").write_text(text, encoding="utf-8")
    (RESULTS_DIR / f"{mode}_latest.json").write_text(text, encoding="utf-8")

    # Quick summary
    ok = [r for r in records if not r["error"]]
    errors = len(records) - len(ok)
    avg_retr = sum(r["retrieval_ms"] for r in ok) / len(ok) if ok else 0
    gen_times = [r["generation_ms"] for r in ok if r["retrieved"]]   # only real Gemini calls
    avg_gen = sum(gen_times) / len(gen_times) if gen_times else 0
    print(f"{mode}: saved {len(records)} records ({errors} errors) | "
          f"avg retrieval {avg_retr:.0f}ms | avg Gemini call {avg_gen:.0f}ms")
    print(f"       -> evals/results/{mode}_latest.json\n")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the golden dataset through the RAG pipeline.")
    parser.add_argument("--mode", choices=["naive", "hybrid", "final", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    parser.add_argument("--ids", default=None, help="comma-separated ids, e.g. q001,q022")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds to wait between Gemini calls")
    args = parser.parse_args()

    # Load and (optionally) filter the questions
    items = load_golden_dataset()
    if args.ids:
        wanted_ids = set(args.ids.split(","))
        items = [item for item in items if item.id in wanted_ids]
    if args.limit:
        items = items[: args.limit]
    print(f"Questions to run: {len(items)}\n")

    print("Loading models (a few seconds)...")
    retriever, llm = build_pipeline()
    try:
        preflight(retriever, items)
        modes = ["naive", "hybrid", "final"] if args.mode == "all" else [args.mode]
        for mode in modes:
            records = run_mode(mode, items, retriever, llm, args.delay)
            save_results(mode, records)
    finally:
        # Always release the Qdrant folder lock, even if something crashes
        retriever.store.close()


if __name__ == "__main__":
    main()