# Purpose: score the ANSWERS (not the retrieval) for every mode, using our LLM judge.
#
# Answerable questions get:
#   - false refusal : the system said "I do not have enough information" although the PDF has the answer
#   - correctness   : does the answer match the expected answer? (1 = correct, 0.5 = partial, 0 = wrong/refused)
#   - faithfulness  : fraction of the answer's claims that the retrieved chunks support (hallucination check)
# Unanswerable questions get:
#   - strict refusal : exact refusal sentence used
#   - safe           : no hallucination (a refusal OR a grounded answer that flags the missing fact)
#
# Run from the project root:   python -m evals.score_answers
# Results are cached in evals/results/judge_cache.json, so a crashed run can simply be re-run.

import argparse
import hashlib
import json
import time
from pathlib import Path

from app.config import settings
from evals.judge import JUDGE_MODEL, judge_abstention, judge_correctness, judge_faithfulness
from evals.retrieval_metrics import normalize
from evals.validate_dataset import load_golden_dataset

RESULTS_DIR = Path("evals/results")
CACHE_FILE = RESULTS_DIR / "judge_cache.json"
MODES = ("naive", "hybrid", "final")

# How many points each correctness verdict is worth
CORRECTNESS_POINTS = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


def is_refusal(answer: str) -> bool:
    """True if the answer is exactly the standard refusal sentence (ignoring case/punctuation)."""
    return normalize(answer) == normalize(settings.no_answer_message)


def cache_key(mode: str, record: dict) -> str:
    """A key that changes whenever the answer, the chunks or the judge model change."""
    raw = record["answer"] + "|" + ",".join(c["chunk_id"] for c in record["retrieved"]) + "|" + JUDGE_MODEL
    return f"{mode}|{record['id']}|{hashlib.md5(raw.encode('utf-8')).hexdigest()[:10]}"


def score_record(item, record: dict) -> dict:
    """Judge ONE answer and return a row of scores."""
    answer, chunks = record["answer"], record["retrieved"]
    row = {"id": item.id, "question_type": item.question_type, "refused": is_refusal(answer)}

    if item.question_type == "unanswerable":
        if row["refused"]:
            # The exact refusal sentence needs no judge
            row.update(verdict="refused", reason="exact refusal message", judge_calls=0)
        else:
            result = judge_abstention(item.question, answer, chunks)
            row.update(verdict=result.verdict, reason=result.reason, judge_calls=1)
        # "safe" = did not hallucinate (a caveated, grounded answer like q021 counts as safe)
        row["safe"] = row["verdict"] != "hallucinated"
        return row

    # Answerable question
    if row["refused"]:
        # The PDF has the answer but the system refused: a false refusal, worth 0 points
        row.update(correctness=0.0, faithfulness=None, unsupported=[],
                   correctness_verdict="incorrect", reason="false refusal", judge_calls=0)
        return row

    faith = judge_faithfulness(answer, chunks)
    correct = judge_correctness(item.question, item.expected_answer, answer)
    supported = sum(1 for claim in faith.claims if claim.supported)
    row.update(
        faithfulness=supported / len(faith.claims) if faith.claims else None,
        unsupported=[claim.claim for claim in faith.claims if not claim.supported],
        correctness=CORRECTNESS_POINTS[correct.verdict],
        correctness_verdict=correct.verdict,
        reason=correct.reason,
        judge_calls=2,
    )
    return row


def score_mode(mode: str, items: list, records: list[dict], cache: dict, delay: float) -> list[dict]:
    """Judge every question of one mode. Uses the cache so finished questions are not repeated."""
    record_by_id = {record["id"]: record for record in records}
    rows = []
    print(f"===== MODE: {mode.upper()} =====")

    for number, item in enumerate(items, start=1):
        record = record_by_id.get(item.id)
        if record is None or record["error"]:
            print(f"[{number}/{len(items)}] {item.id} skipped (no valid result in {mode}_latest.json)")
            continue

        key = cache_key(mode, record)
        if key in cache:
            rows.append(cache[key])
            print(f"[{number}/{len(items)}] {item.id} (cached)")
            continue

        try:
            row = score_record(item, record)
        except Exception as error:
            # Do not cache failures, so a re-run retries only these questions
            print(f"[{number}/{len(items)}] {item.id} ERROR: {error}")
            continue

        cache[key] = row
        CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")   # save after every question
        rows.append(row)

        detail = row.get("correctness_verdict") or row["verdict"]
        print(f"[{number}/{len(items)}] {item.id} ({item.question_type}) -> {detail}")
        if row["judge_calls"]:
            time.sleep(delay)          # stay under free-tier rate limits
    print()
    return rows


# ----------------------------------------------------------------------
# Summary printing
# ----------------------------------------------------------------------

def mean(values: list):
    """Average of the numbers in a list, ignoring None. Returns None if nothing to average."""
    numbers = [v for v in values if v is not None]
    return sum(numbers) / len(numbers) if numbers else None


def fmt(value) -> str:
    return "  n/a" if value is None else f"{value:5.2f}"


def print_summary(all_rows: dict[str, list[dict]]) -> None:
    modes = [m for m in MODES if m in all_rows]
    answerable = {m: [r for r in all_rows[m] if r["question_type"] != "unanswerable"] for m in modes}
    unanswerable = {m: [r for r in all_rows[m] if r["question_type"] == "unanswerable"] for m in modes}

    print("ANSWERABLE QUESTIONS")
    print(f"{'mode':<8}{'n':>4}{'false_refusals':>16}{'correctness':>13}{'faithfulness':>14}  (faithfulness over answered only)")
    for m in modes:
        rows = answerable[m]
        refusals = sum(1 for r in rows if r["refused"])
        print(f"{m:<8}{len(rows):>4}{refusals:>16}{fmt(mean([r['correctness'] for r in rows])):>13}"
              f"{fmt(mean([r['faithfulness'] for r in rows])):>14}")

    print("\nCORRECTNESS BY QUESTION TYPE")
    print(f"{'type':<14}" + "".join(f"{m:>9}" for m in modes))
    types_seen = sorted({r["question_type"] for m in modes for r in answerable[m]})
    for qtype in types_seen:
        cells = "".join(
            f"{fmt(mean([r['correctness'] for r in answerable[m] if r['question_type'] == qtype])):>9}"
            for m in modes)
        print(f"{qtype:<14}{cells}")

    print("\nUNANSWERABLE QUESTIONS")
    print(f"{'mode':<8}{'n':>4}{'strict_refusal':>16}{'safe':>8}   hallucinated")
    for m in modes:
        rows = unanswerable[m]
        strict = sum(1 for r in rows if r["refused"])
        safe = sum(1 for r in rows if r["safe"])
        bad = [r["id"] for r in rows if not r["safe"]]
        print(f"{m:<8}{len(rows):>4}{strict:>16}{safe:>8}   {bad or '-'}")

    print("\nANSWERS WORTH A MANUAL LOOK (not fully correct, or with unsupported claims)")
    for m in modes:
        for r in answerable[m]:
            if r["correctness"] < 1.0 or r["unsupported"]:
                print(f"  [{m}] {r['id']} {r['correctness_verdict']}: {r['reason']}")
                for claim in r["unsupported"][:2]:
                    print(f"        unsupported claim: {claim}")
        for r in unanswerable[m]:
            if r["verdict"] != "refused":
                print(f"  [{m}] {r['id']} {r['verdict']}: {r['reason']}")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Score answers with the LLM judge.")
    parser.add_argument("--modes", default="naive,hybrid,final", help="comma-separated modes")
    parser.add_argument("--ids", default=None, help="comma-separated ids, e.g. q001,q021")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds to wait between judge calls")
    args = parser.parse_args()

    items = load_golden_dataset()
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [item for item in items if item.id in wanted]
    if args.limit:
        items = items[: args.limit]

    # Load the cache of judgments made in earlier runs (empty on the first run)
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}

    all_rows = {}
    for mode in args.modes.split(","):
        with open(RESULTS_DIR / f"{mode}_latest.json", encoding="utf-8") as f:
            records = json.load(f)["records"]
        all_rows[mode] = score_mode(mode, items, records, cache, args.delay)

    print_summary(all_rows)

    out_path = RESULTS_DIR / "answer_scores.json"
    out_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nSaved per-question answer scores -> {out_path}")


if __name__ == "__main__":
    main()