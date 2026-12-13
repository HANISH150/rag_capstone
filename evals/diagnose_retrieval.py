# Purpose: find WHERE in the pipeline the right chunk gets lost.
# For every question we look at each stage (dense, BM25, fused, reranked) and report
# the rank at which the first evidence-containing chunk appears, plus the top rerank
# score and whether the score gate would block the question.
# No Gemini calls, so it is free. Stop the FastAPI server first (Qdrant lock).
#
# Run from the project root:   python -m evals.diagnose_retrieval

import argparse

from app.config import settings
from evals.retrieval_metrics import normalize
from evals.run_pipeline import build_pipeline
from evals.validate_dataset import load_golden_dataset


def first_rank(evidence: list[str], hits: list[dict]) -> int | None:
    """Rank (1 = best) of the first chunk containing ANY evidence phrase, or None if absent."""
    phrases = [normalize(phrase) for phrase in evidence]
    for rank, hit in enumerate(hits, start=1):
        text = normalize(hit["text"])
        if any(phrase in text for phrase in phrases):
            return rank
    return None


def show(rank: int | None) -> str:
    """Turn a rank into a short string for the table ('-' means not found)."""
    return "-" if rank is None else str(rank)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", default=None, help="comma-separated ids, e.g. q010,q017")
    args = parser.parse_args()

    items = load_golden_dataset()
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [item for item in items if item.id in wanted]

    print("Loading models (a few seconds)...")
    retriever, _llm = build_pipeline()      # we don't need the LLM here
    try:
        print(f"\nGate threshold (min_rerank_score) = {settings.min_rerank_score}")
        print("Ranks: '-' = evidence chunk NOT in that stage's list. 'n/a' = unanswerable question.\n")
        print(f"{'id':<6}{'type':<14}{'dense':>6}{'bm25':>6}{'fused':>6}{'rerank':>7}"
              f"{'top_score':>11}  gate")

        answerable_scores, unanswerable_scores = [], []

        for item in items:
            # search_stages returns the results of EACH stage, before the gate is applied
            stages = retriever.search_stages(item.question)
            reranked = stages["reranked"]
            top_score = reranked[0]["rerank_score"] if reranked else 0.0
            blocked = (not reranked) or top_score < settings.min_rerank_score

            if item.question_type == "unanswerable":
                ranks = ["n/a"] * 4
                unanswerable_scores.append((item.id, top_score))
            else:
                ranks = [show(first_rank(item.evidence, stages[name]))
                         for name in ("dense", "sparse", "fused", "reranked")]
                answerable_scores.append((item.id, top_score))

            print(f"{item.id:<6}{item.question_type:<14}{ranks[0]:>6}{ranks[1]:>6}{ranks[2]:>6}"
                  f"{ranks[3]:>7}{top_score:>11.4f}  {'BLOCKED' if blocked else 'ok'}")

        # Do answerable and unanswerable scores overlap? That decides if ANY threshold can separate them.
        print("\nLowest 6 top-scores among ANSWERABLE questions:")
        for qid, score in sorted(answerable_scores, key=lambda pair: pair[1])[:6]:
            print(f"  {qid}  {score:.4f}")
        print("Top-scores of UNANSWERABLE questions:")
        for qid, score in sorted(unanswerable_scores, key=lambda pair: pair[1]):
            print(f"  {qid}  {score:.4f}")
    finally:
        # Release the Qdrant folder lock
        retriever.store.close()


if __name__ == "__main__":
    main()