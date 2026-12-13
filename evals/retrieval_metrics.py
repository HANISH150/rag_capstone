# Purpose: score the RETRIEVAL part of the pipeline (no LLM, no cost).
# For each answerable question we check: did the retrieved chunks contain the
# evidence phrases we wrote in the golden dataset?
#
# Metrics (all between 0 and 1, higher is better):
#   Hit@k    = 1 if at least one evidence phrase appears in the top-k chunks, else 0
#   Recall@k = fraction of the question's evidence phrases found in the top-k chunks
#   MRR      = 1 / (rank of the first chunk containing any evidence phrase), 0 if none
#
# Run from the project root:   python -m evals.retrieval_metrics

import json
import re
import unicodedata
from pathlib import Path

from evals.validate_dataset import load_golden_dataset

RESULTS_DIR = Path("evals/results")
K_VALUES = (1, 3, 5)          # we report the metrics at these cut-offs
MODES = ("naive", "hybrid", "final")


def normalize(text: str) -> str:
    """Make PDF text and evidence phrases comparable.
    Lowercase, fix ligatures (e.g. 'ﬁ' -> 'fi'), drop punctuation, collapse whitespace."""
    # NFKC converts special characters like the 'ﬁ' ligature into plain letters
    text = unicodedata.normalize("NFKC", text).lower()
    # Keep only letters/digits as words, then join with single spaces.
    # This makes "decoder-encoder", "decoder\nencoder" and "decoder encoder" identical.
    return " ".join(re.findall(r"[a-z0-9]+", text))


def score_question(evidence: list[str], retrieved: list[dict]) -> dict:
    """Score ONE answerable question. `retrieved` is the list of chunk dicts, best first."""
    chunk_texts = [normalize(chunk["text"]) for chunk in retrieved]
    phrases = [normalize(phrase) for phrase in evidence]

    # MRR part: find the rank (1 = best) of the first chunk containing ANY evidence phrase
    first_rank = None
    for rank, chunk_text in enumerate(chunk_texts, start=1):
        if any(phrase in chunk_text for phrase in phrases):
            first_rank = rank
            break
    scores = {"mrr": 1.0 / first_rank if first_rank else 0.0}

    # Hit@k and Recall@k: look only at the top-k chunks
    for k in K_VALUES:
        top_k_texts = chunk_texts[:k]
        # a phrase counts as "found" if it appears in ANY of the top-k chunks
        found = [p for p in phrases if any(p in text for text in top_k_texts)]
        scores[f"hit@{k}"] = 1.0 if found else 0.0
        scores[f"recall@{k}"] = len(found) / len(phrases)
    return scores


def compute_scores(items: list, records: list[dict]) -> list[dict]:
    """Score every answerable question in one mode's results. Returns one dict per question."""
    record_by_id = {record["id"]: record for record in records}
    rows = []
    for item in items:
        # Unanswerable questions have nothing to retrieve, so no retrieval score
        if item.question_type == "unanswerable":
            continue
        record = record_by_id.get(item.id)
        if record is None or record["error"]:
            print(f"  (skipping {item.id}: no valid result)")
            continue
        if not item.evidence:
            print(f"  (skipping {item.id}: no evidence phrases in the dataset)")
            continue

        row = score_question(item.evidence, record["retrieved"])
        row.update({
            "id": item.id,
            "question_type": item.question_type,
            "expected_pages": item.source_pages,
            "retrieved_pages": [chunk["page"] for chunk in record["retrieved"]],
        })
        rows.append(row)
    return rows


def average(rows: list[dict], key: str) -> float:
    """Mean of one metric over a list of per-question rows."""
    return sum(row[key] for row in rows) / len(rows) if rows else 0.0


def print_table(mode: str, rows: list[dict]) -> None:
    """Print the averages per question type, plus an ALL row."""
    print(f"===== {mode.upper()} =====")
    print(f"{'type':<14}{'n':>3}  {'Hit@1':>6}{'Hit@3':>7}{'Hit@5':>7}{'Rec@5':>7}{'MRR':>7}")

    groups = sorted({row["question_type"] for row in rows}) + ["ALL"]
    for group in groups:
        subset = rows if group == "ALL" else [r for r in rows if r["question_type"] == group]
        print(f"{group:<14}{len(subset):>3}  "
              f"{average(subset, 'hit@1'):>6.2f}{average(subset, 'hit@3'):>7.2f}"
              f"{average(subset, 'hit@5'):>7.2f}{average(subset, 'recall@5'):>7.2f}"
              f"{average(subset, 'mrr'):>7.2f}")
    print()


def print_misses(mode: str, rows: list[dict]) -> None:
    """List questions where even the top 5 chunks had NO evidence (retrieval failed)."""
    misses = [row for row in rows if row["hit@5"] == 0.0]
    print(f"--- {mode.upper()} retrieval misses (Hit@5 = 0): {len(misses)} ---")
    for row in misses:
        print(f"  {row['id']} ({row['question_type']}) expected pages {row['expected_pages']}, "
              f"retrieved pages {row['retrieved_pages']}")
    print()


def main() -> None:
    items = load_golden_dataset()
    all_rows = {}

    for mode in MODES:
        # Read the file the runner saved
        with open(RESULTS_DIR / f"{mode}_latest.json", encoding="utf-8") as f:
            records = json.load(f)["records"]

        rows = compute_scores(items, records)
        all_rows[mode] = rows
        print_table(mode, rows)
        print_misses(mode, rows)

    # Show the difference of each mode versus naive (averaged over answerable questions)
    print("===== DIFFERENCE vs naive, all answerable questions =====")
    print(f"{'metric':<10}{'hybrid':>9}{'final':>9}")
    for key in ("hit@1", "hit@3", "hit@5", "recall@5", "mrr"):
        base = average(all_rows["naive"], key)
        delta_hybrid = average(all_rows["hybrid"], key) - base
        delta_final = average(all_rows["final"], key) - base
        print(f"{key:<10}{delta_hybrid:>+9.3f}{delta_final:>+9.3f}")

    # Save per-question scores so the final scorecard (Step 6) can reuse them
    out_path = RESULTS_DIR / "retrieval_scores.json"
    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nSaved per-question scores -> {out_path}")


if __name__ == "__main__":
    main()