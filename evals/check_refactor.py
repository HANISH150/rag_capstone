# Purpose: prove that our app change did NOT silently change retrieval.
# Retrieval is deterministic (no randomness), so the new code must return exactly the same
# chunks as the runs we scored earlier. No Gemini calls, so this is free and takes seconds.
# Stop the FastAPI server first (Qdrant lock).
#
# Run from the project root:   python -m evals.check_refactor

import json
from pathlib import Path

from app.config import settings
from evals.run_pipeline import build_pipeline

RESULTS_DIR = Path("evals/results")


def chunk_ids(chunks: list[dict]) -> list[str]:
    """Just the chunk IDs, in order. Two retrievals are 'identical' if these lists match."""
    return [chunk["chunk_id"] for chunk in chunks]


def main() -> None:
    print("Loading models (a few seconds)...")
    retriever, _llm = build_pipeline()
    try:
        # Each saved mode is compared with the new method that should reproduce it
        checks = {
            "hybrid": lambda q: retriever.hybrid_search(q)[: settings.rerank_top_n],
            "final": lambda q: retriever.retrieve_reranked(q),
        }
        for mode, new_retrieval in checks.items():
            records = json.loads((RESULTS_DIR / f"{mode}_latest.json").read_text(encoding="utf-8"))["records"]
            same = 0
            for record in records:
                old_ids = [c["chunk_id"] for c in record["retrieved"]]    # what we scored earlier
                new_ids = chunk_ids(new_retrieval(record["question"]))    # what the code returns now
                if old_ids == new_ids:
                    same += 1
                else:
                    print(f"  DIFFERENT [{mode}] {record['id']}: was {len(old_ids)} chunks, now {len(new_ids)}")
            print(f"{mode:<7}{same}/{len(records)} questions return identical chunks")

        # Finally: what does the app itself (retrieve) do with the current setting?
        print(f"\nsettings.use_reranker = {settings.use_reranker}  "
              f"(the app's /ask route now runs the {'reranked' if settings.use_reranker else 'hybrid-only'} pipeline)")
    finally:
        retriever.store.close()


if __name__ == "__main__":
    main()