# Purpose: load golden_dataset.json, check every row is valid,
# and print a summary so we know the dataset is healthy.

import json
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

# Resolves to the exact folder where validate_dataset.py lives (.../capstone_rag/evals)
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


# The only question types we allow. Literal makes Pydantic reject typos like "esay".
QuestionType = Literal["easy", "hard", "multi_chunk", "unanswerable", "inference"]


class GoldenItem(BaseModel):
    """One test question. Pydantic checks every row matches this shape."""
    id: str
    question: str
    expected_answer: str
    question_type: QuestionType
    source_file: Optional[str] = None                        # null for unanswerable questions
    source_pages: list[int] = Field(default_factory=list)    # PDF page numbers (empty if unanswerable)
    evidence: list[str] = Field(default_factory=list)        # phrases copied from the PDF (empty if unanswerable)


def load_golden_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[GoldenItem]:
    """Read the JSON file (a list of questions) and return validated GoldenItem objects."""
    # json.load turns the whole file into a Python list of dicts
    with open(Path(path), encoding="utf-8") as f:
        raw_rows = json.load(f)

    items: list[GoldenItem] = []
    for position, row in enumerate(raw_rows, start=1):
        try:
            items.append(GoldenItem(**row))   # validation happens here
        except ValidationError as e:
            # Tell us exactly which row is broken, then stop
            raise ValueError(f"Problem with row #{position} (id={row.get('id')}): {e}") from e
    return items


if __name__ == "__main__":
    items = load_golden_dataset()
    print(f"Loaded {len(items)} valid questions\n")

    # Count how many questions we have per type
    counts = Counter(item.question_type for item in items)
    for qtype, count in counts.items():
        print(f"  {qtype:<14} {count}")

    # Sanity check 1: IDs must be unique
    ids = [item.id for item in items]
    assert len(ids) == len(set(ids)), "Duplicate IDs found!"

    # Sanity check 2: answerable questions need evidence + a source file,
    # unanswerable questions must have none
    for item in items:
        if item.question_type == "unanswerable":
            if item.evidence or item.source_pages:
                print(f"Warning: {item.id} is unanswerable but has evidence/pages")
        else:
            if not item.evidence:
                print(f"Warning: {item.id} is answerable but has no evidence")
            if not item.source_file:
                print(f"Warning: {item.id} is answerable but has no source_file")

    print("\nDataset looks good.")