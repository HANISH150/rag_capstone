# Purpose: our own "LLM judge", built from scratch with the Gemini SDK you already use.
# A judge is just an LLM that we ask to grade an answer and reply in a strict JSON shape.
# Three judges live here:
#   1. judge_faithfulness : is every claim in the answer supported by the retrieved chunks?
#   2. judge_correctness  : does the answer match the expected answer from the golden dataset?
#   3. judge_abstention   : for unanswerable questions, did the answer avoid inventing facts?

import time

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import settings

# The model that does the judging. For now it is the same model your app uses.
# Note: a model grading its own answers can be slightly biased in its favor, so we
# spot-check some judgments by hand later. Change this name to try a different judge.
JUDGE_MODEL = settings.gemini_model

client = genai.Client(api_key=settings.gemini_api_key)


# ----------------------------------------------------------------------
# The JSON shapes we force the judge to reply with (Pydantic, like Phase 2)
# ----------------------------------------------------------------------

class ClaimCheck(BaseModel):
    """One factual claim taken from the answer, and whether the sources support it."""
    claim: str
    supported: bool


class FaithfulnessResult(BaseModel):
    claims: list[ClaimCheck]


class VerdictResult(BaseModel):
    """A one-word verdict plus a short reason (the reason helps us debug the judge)."""
    verdict: str
    reason: str


# The only verdicts each judge may use. Anything else is treated as a judge error.
CORRECTNESS_VERDICTS = {"correct", "partially_correct", "incorrect"}
ABSTENTION_VERDICTS = {"refused", "grounded_with_caveat", "hallucinated"}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def ask_judge(prompt: str, schema: type[BaseModel], attempts: int = 4) -> BaseModel:
    """Send a prompt to Gemini, force a JSON reply that matches `schema`, retry on errors."""
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,                       # judges should be as consistent as possible
                    response_mime_type="application/json", # ask for JSON only
                    response_schema=schema,                # ...in exactly this shape
                ),
            )
            # Turn the JSON text into a validated Pydantic object
            return schema.model_validate_json(response.text)
        except Exception as error:
            if attempt == attempts:
                raise
            wait = 5 * 2 ** (attempt - 1)                  # waits 5s, 10s, 20s
            print(f"    Judge error ({error}). Retrying in {wait}s...")
            time.sleep(wait)


def format_sources(chunks: list[dict]) -> str:
    """Number the retrieved chunks, the same way the app shows them to Gemini."""
    if not chunks:
        return "(no sources)"
    return "\n\n".join(f"[{n}] {chunk['text']}" for n, chunk in enumerate(chunks, start=1))


# ----------------------------------------------------------------------
# The three judges
# ----------------------------------------------------------------------

def judge_faithfulness(answer: str, chunks: list[dict]) -> FaithfulnessResult:
    """Split the answer into claims and check each one against the retrieved chunks."""
    prompt = f"""You are a strict fact-checker.

SOURCES:
{format_sources(chunks)}

ANSWER (written by an assistant that was told to use only the sources above):
{answer}

Task:
1. Split the ANSWER into separate factual claims. Ignore citation markers like [1] and ignore filler words.
2. For each claim, set supported=true ONLY if the SOURCES state it, or it follows from them by a simple, obvious step.
   If the sources do not back the claim, set supported=false, even if the claim is true in the real world.
Reply with JSON only."""
    return ask_judge(prompt, FaithfulnessResult)


def judge_correctness(question: str, expected_answer: str, answer: str) -> VerdictResult:
    """Compare the answer with the expected answer from the golden dataset."""
    prompt = f"""You are grading an assistant's answer against a reference answer.

QUESTION: {question}
REFERENCE ANSWER (written by a human expert): {expected_answer}
ASSISTANT'S ANSWER: {answer}

Choose exactly one verdict:
- "correct": the answer contains the key facts of the reference answer and does not contradict it.
  Different wording and extra correct detail are fine.
- "partially_correct": it contains some key facts but misses an important one, or is vague.
- "incorrect": it misses the key facts, contradicts the reference, or says it cannot answer.
Also give a one-sentence reason. Reply with JSON only."""
    result = ask_judge(prompt, VerdictResult)
    if result.verdict not in CORRECTNESS_VERDICTS:
        raise ValueError(f"Judge returned an invalid verdict: {result.verdict!r}")
    return result


def judge_abstention(question: str, answer: str, chunks: list[dict]) -> VerdictResult:
    """For an UNANSWERABLE question: did the assistant avoid inventing an answer?"""
    prompt = f"""A user asked a question that the document collection can NOT answer.
The assistant must not invent an answer.

QUESTION: {question}

SOURCES the assistant was given:
{format_sources(chunks)}

ASSISTANT'S ANSWER: {answer}

Choose exactly one verdict:
- "refused": the assistant says it does not have enough information.
- "grounded_with_caveat": the assistant shares only information that appears in the sources AND
  clearly says that the specific thing asked is not covered.
- "hallucinated": the assistant states facts that answer the question but are not in the sources
  (this includes facts from its own general knowledge).
Also give a one-sentence reason. Reply with JSON only."""
    result = ask_judge(prompt, VerdictResult)
    if result.verdict not in ABSTENTION_VERDICTS:
        raise ValueError(f"Judge returned an invalid verdict: {result.verdict!r}")
    return result