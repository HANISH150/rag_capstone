# Pydantic models = the "shapes" of the data flowing through our app.
# FastAPI uses them to validate requests and describe responses.

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """One small piece of a document (a 'note card')."""

    chunk_id: str                 # unique ID for this chunk (we generate it in ingestion.py)
    text: str                     # the actual text content
    source: str                   # file name it came from, e.g. "policy.pdf"
    page: int                     # page number (1-based). Text files count as page 1
    chunk_index: int              # position of this chunk within its file (0, 1, 2, ...)


class IngestResponse(BaseModel):
    """What the /ingest endpoint sends back after processing a file."""

    filename: str
    pages: int                    # how many pages we read
    chunks_created: int           # how many chunks we produced
    message: str


class AskRequest(BaseModel):
    """What the user sends to /ask."""

    # min_length=3 rejects empty or silly questions automatically.
    question: str = Field(..., min_length=3, description="The question to answer")


class Citation(BaseModel):
    """Points to where a piece of the answer came from."""

    source: str                   # file name
    page: int                     # page number
    chunk_id: str                 # which exact chunk
    snippet: str                  # first ~200 characters of the chunk, for preview


class AskResponse(BaseModel):
    """A complete answer plus the sources used."""

    question: str
    answer: str
    citations: list[Citation]