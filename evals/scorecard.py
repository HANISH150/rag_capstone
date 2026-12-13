# Purpose: ONE command that prints (and saves) the full scorecard for all pipeline modes.
# It only READS the result files made by the earlier steps, so it costs no API calls.
#
# Run from the project root:   python -m evals.scorecard
#
# To refresh the underlying data first (these cost Gemini calls):
#   python -m evals.run_pipeline --mode all
#   python -m evals.score_answers

import json
import statistics
from pathlib import Path

from evals.retrieval_metrics import MODES, average, compute_scores
from evals.validate_dataset import load_golden_dataset

RESULTS_DIR = Path("evals/results")


def mean(values: list):
    """Average of the numbers in a list, ignoring None. Returns None if there is nothing to average."""
    numbers = [v for v in values if v is not None]
    return sum(numbers) / len(numbers) if numbers else None


def build_sections(items: list, results: dict, answer_rows: dict) -> list[dict]:
    """Compute every number in the scorecard. Returns a list of sections, each with rows."""
    modes = [m for m in MODES if m in results]
    n_answerable = sum(1 for item in items if item.question_type != "unanswerable")
    n_unanswerable = len(items) - n_answerable

    # --- Retrieval metrics (computed fresh from the saved chunks + golden evidence) ---
    retrieval = {m: compute_scores(items, results[m]["records"]) for m in modes}

    # --- Answer metrics (read from the judge's saved scores) ---
    answerable = {m: [r for r in answer_rows.get(m, []) if r["question_type"] != "unanswerable"] for m in modes}
    unanswerable = {m: [r for r in answer_rows.get(m, []) if r["question_type"] == "unanswerable"] for m in modes}

    # --- Latency (from the timings the runner saved) ---
    valid = {m: [r for r in results[m]["records"] if not r["error"]] for m in modes}
    # Only records that really called Gemini (empty retrieval skips the call)
    gemini_calls = {m: [r["generation_ms"] for r in valid[m] if r["retrieved"]] for m in modes}

    def per_mode(fn):
        """Apply fn to each mode; a missing/empty result becomes None (shown as n/a)."""
        return {m: fn(m) for m in modes}

    def fixed(decimals):
        return lambda v: f"{v:.{decimals}f}"

    # Each row: (label, {mode: value}, how to display a value, higher_is_better or None for "don't mark a winner")
    retrieval_rows = [
        (name, per_mode(lambda m, k=key: average(retrieval[m], k)), fixed(2), True)
        for name, key in [("Hit@1", "hit@1"), ("Hit@3", "hit@3"), ("Hit@5", "hit@5"),
                          ("Recall@5", "recall@5"), ("MRR", "mrr")]
    ]

    answer_rows_out = [
        ("False refusals", per_mode(lambda m: sum(1 for r in answerable[m] if r["refused"]) if answerable[m] else None),
         lambda v: f"{int(v)}/{n_answerable}", False),
        ("Correctness", per_mode(lambda m: mean([r["correctness"] for r in answerable[m]])), fixed(2), True),
        ("Faithfulness (answered only)", per_mode(lambda m: mean([r["faithfulness"] for r in answerable[m]])), fixed(2), True),
    ]

    unanswerable_rows = [
        ("Safe (no hallucination)", per_mode(lambda m: sum(1 for r in unanswerable[m] if r["safe"]) if unanswerable[m] else None),
         lambda v: f"{int(v)}/{n_unanswerable}", True),
        ("Exact refusal sentence", per_mode(lambda m: sum(1 for r in unanswerable[m] if r["refused"]) if unanswerable[m] else None),
         lambda v: f"{int(v)}/{n_unanswerable}", None),
    ]

    latency_rows = [
        ("Retrieval, mean (ms)", per_mode(lambda m: mean([r["retrieval_ms"] for r in valid[m]])), fixed(0), False),
        ("Retrieval, median (ms)", per_mode(lambda m: statistics.median([r["retrieval_ms"] for r in valid[m]]) if valid[m] else None), fixed(0), False),
        ("Gemini call, mean (ms)", per_mode(lambda m: mean(gemini_calls[m])), fixed(0), None),
        ("Gemini calls made", per_mode(lambda m: len(gemini_calls[m])), lambda v: f"{int(v)}", None),
    ]

    return [
        {"title": f"Retrieval ({n_answerable} answerable questions)", "modes": modes, "rows": retrieval_rows},
        {"title": f"Answer quality ({n_answerable} answerable questions)", "modes": modes, "rows": answer_rows_out},
        {"title": f"Unanswerable questions ({n_unanswerable})", "modes": modes, "rows": unanswerable_rows},
        {"title": "Speed", "modes": modes, "rows": latency_rows},
    ]


def render_markdown(sections: list[dict], header_lines: list[str]) -> str:
    """Turn the computed sections into markdown tables. The best value in a row is **bold**."""
    lines = ["# RAG Scorecard", ""] + header_lines + [""]
    for section in sections:
        modes = section["modes"]
        lines += [f"## {section['title']}", "", "| Metric | " + " | ".join(modes) + " |",
                  "|---|" + "---|" * len(modes)]
        for label, values, display, higher_is_better in section["rows"]:
            cells = []
            present = [round(v, 4) for v in values.values() if v is not None]
            # Only mark a winner if the row has a direction and the modes do not all tie
            mark = higher_is_better is not None and len(set(present)) > 1
            best = (max(present) if higher_is_better else min(present)) if mark else None
            for m in modes:
                v = values[m]
                if v is None:
                    cells.append("n/a")
                    continue
                text = display(v)
                cells.append(f"**{text}**" if mark and round(v, 4) == best else text)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    items = load_golden_dataset()

    # Load the saved results of each mode that exists
    results = {}
    for mode in MODES:
        path = RESULTS_DIR / f"{mode}_latest.json"
        if path.exists():
            results[mode] = json.loads(path.read_text(encoding="utf-8"))
    if not results:
        raise SystemExit("No results found. Run: python -m evals.run_pipeline --mode all")

    # Answer scores are optional (they need the judge); the scorecard still works without them
    answer_path = RESULTS_DIR / "answer_scores.json"
    answer_rows = json.loads(answer_path.read_text(encoding="utf-8")) if answer_path.exists() else {}
    if not answer_rows:
        print("Note: answer_scores.json not found. Run: python -m evals.score_answers\n")

    # Describe what was tested (the runner saved a snapshot of the settings)
    cfg = next(iter(results.values()))["settings"]
    header = [
        f"- Questions: {len(items)} (golden dataset)",
        f"- Generator model: {cfg['gemini_model']} | embeddings: {cfg['embedding_model']}",
        f"- Chunking: {cfg['chunk_size']} chars, {cfg['chunk_overlap']} overlap | "
        f"retrieve top {cfg['retrieve_top_k']}, send top {cfg['rerank_top_n']} to the LLM",
        "- naive = dense only | hybrid = dense + BM25 + RRF | final = hybrid + reranker + score gate",
    ]

    markdown = render_markdown(build_sections(items, results, answer_rows), header)
    print(markdown)

    out_path = RESULTS_DIR / "scorecard.md"
    out_path.write_text(markdown, encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()