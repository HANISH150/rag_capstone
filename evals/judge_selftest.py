# Purpose: check that our judge can actually CATCH mistakes.
# Faithfulness came out as 1.00 everywhere, which is either great news or a lazy judge.
# We find out by deliberately breaking some real answers and seeing whether the scores drop.
#
# Run from the project root:   python -m evals.judge_selftest   (about 13 judge calls)

import json
import re
import time
from pathlib import Path

from evals.judge import judge_correctness, judge_faithfulness
from evals.validate_dataset import load_golden_dataset

RESULTS_DIR = Path("evals/results")

# Questions whose answers contain a concrete number (75 languages, 14 entity types, 128,000 tokens)
TEST_IDS = ["q026", "q027", "q028"]

# A made-up sentence that no source supports
FABRICATION = " Oracle also guarantees 99.999% uptime for this service in every region."

# Matches a number such as 75 or 128,000, but NOT citation markers like [1]
NUMBER = re.compile(r"(?<![\[\d])\d[\d,]*(?![\d\]])")


def swap_first_number(text: str) -> str | None:
    """Replace the first number in the text with 999. Returns None if there is no number."""
    match = NUMBER.search(text)
    if not match:
        return None
    return text[: match.start()] + "999" + text[match.end():]


def main() -> None:
    items = {item.id: item for item in load_golden_dataset()}

    # We use the HYBRID answers and the chunks that were retrieved for them
    with open(RESULTS_DIR / "hybrid_latest.json", encoding="utf-8") as f:
        records = {r["id"]: r for r in json.load(f)["records"]}

    print(f"{'id':<6}{'test':<26}{'result':<22}expected")

    for qid in TEST_IDS:
        item, record = items[qid], records[qid]
        answer, chunks = record["answer"], record["retrieved"]

        # Test 1: the untouched real answer (we expect high faithfulness)
        score = judge_faithfulness(answer, chunks)
        ok = sum(c.supported for c in score.claims) / max(len(score.claims), 1)
        print(f"{qid:<6}{'original answer':<26}{'faithfulness ' + f'{ok:.2f}':<22}close to 1.00")
        time.sleep(3)

        # Test 2: swap the number for a wrong one (faithfulness AND correctness should drop)
        swapped = swap_first_number(answer)
        if swapped:
            score = judge_faithfulness(swapped, chunks)
            ok = sum(c.supported for c in score.claims) / max(len(score.claims), 1)
            print(f"{qid:<6}{'number swapped':<26}{'faithfulness ' + f'{ok:.2f}':<22}below 1.00")
            time.sleep(3)
            verdict = judge_correctness(item.question, item.expected_answer, swapped).verdict
            print(f"{qid:<6}{'number swapped':<26}{'correctness ' + verdict:<22}incorrect / partially_correct")
            time.sleep(3)

        # Test 3: add a made-up sentence (faithfulness should drop)
        score = judge_faithfulness(answer + FABRICATION, chunks)
        ok = sum(c.supported for c in score.claims) / max(len(score.claims), 1)
        print(f"{qid:<6}{'fabricated sentence added':<26}{'faithfulness ' + f'{ok:.2f}':<22}below 1.00")
        time.sleep(3)

    # Test 4: give a question the answer to a DIFFERENT question (correctness must say incorrect)
    wrong_answer = records["q001"]["answer"]            # q001 is about AGI
    verdict = judge_correctness(items["q026"].question, items["q026"].expected_answer, wrong_answer).verdict
    print(f"{'q026':<6}{'answer from another Q':<26}{'correctness ' + verdict:<22}incorrect")


if __name__ == "__main__":
    main()