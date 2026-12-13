# Purpose: a small, cheap experiment BEFORE any full re-run.
#   Part 1: does prompt v2 stop the q025 refusal? Each prompt is tried several times on the SAME
#           chunks, because Gemini is not fully deterministic (one try proves nothing).
#   Part 2: safety check. Does v2 start inventing answers for questions the PDF cannot answer?
# It uses the chunks saved in hybrid_latest.json, so it needs no database (the server can keep running).
#
# Run from the project root:   python -m evals.probe_prompt   (about 13 Gemini calls)

import json
import time
from pathlib import Path

import app.llm as llm_module
from app.config import settings
from app.llm import LLMClient
from evals.prompts import PROMPT_V2

RESULTS_DIR = Path("evals/results")
PROBE_ID = "q025"              # the question that was refused in hybrid mode
RUNS = 5                       # how many times we try each prompt on it
SAFETY_IDS = ["q021", "q022", "q023"]   # unanswerable near-misses: the PDF covers the topic, not the fact
DELAY = 3                      # seconds between calls (free-tier limits)


def load_record(question_id: str) -> dict:
    """Get one question's saved hybrid result (question text + the chunks that were retrieved)."""
    records = json.loads((RESULTS_DIR / "hybrid_latest.json").read_text(encoding="utf-8"))["records"]
    return next(record for record in records if record["id"] == question_id)


def ask(llm: LLMClient, prompt_text: str, record: dict) -> str:
    """Run the question through Gemini with a given system prompt and the saved chunks."""
    # build_prompt/answer read the module-level SYSTEM_INSTRUCTION at call time,
    # so swapping it here changes the prompt for the next call only (the app files are untouched)
    llm_module.SYSTEM_INSTRUCTION = prompt_text
    answer = llm.answer(record["question"], record["retrieved"])
    time.sleep(DELAY)
    return answer


def is_refusal(answer: str) -> bool:
    return answer.strip().rstrip(".").lower() == settings.no_answer_message.rstrip(".").lower()


def main() -> None:
    llm = LLMClient()
    current_prompt = llm_module.SYSTEM_INSTRUCTION      # remember the app's real prompt
    variants = {"current": current_prompt, "v2": PROMPT_V2}

    # ---------------- Part 1: the over-refusal on q025 ----------------
    record = load_record(PROBE_ID)
    print(f"PART 1: {PROBE_ID}: {record['question']}\n")
    for name, prompt_text in variants.items():
        answers = [ask(llm, prompt_text, record) for _ in range(RUNS)]
        refused = sum(is_refusal(a) for a in answers)
        print(f"  prompt {name:<8} refused {refused}/{RUNS}")
        # Show one non-refusal answer (if any) so we can judge its quality by eye
        sample = next((a for a in answers if not is_refusal(a)), None)
        if sample:
            print(f"    sample answer: {sample[:400]}")
    print()

    # ---------------- Part 2: safety on unanswerable questions (v2 only) ----------------
    print("PART 2: prompt v2 on unanswerable questions (read each answer: does it invent anything?)\n")
    for question_id in SAFETY_IDS:
        record = load_record(question_id)
        answer = ask(llm, PROMPT_V2, record)
        print(f"  {question_id}: {record['question']}")
        print(f"    expected: {record['expected_answer']}")
        print(f"    v2 answer: {answer}\n")

    llm_module.SYSTEM_INSTRUCTION = current_prompt      # put the original back


if __name__ == "__main__":
    main()