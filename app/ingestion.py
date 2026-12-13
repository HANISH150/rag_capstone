# Reads files, cleans the text, and cuts it into chunks.

import re
import uuid
from pathlib import Path

from pypdf import PdfReader

from app.config import settings
from app.schemas import Chunk


def clean_text(text: str) -> str:
    """Tidy up whitespace so chunks don't contain junk."""
    # Normalize Windows line endings (\r\n) to simple newlines (\n)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs into a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into just 2 (keeps paragraph breaks, removes big gaps)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Remove leading/trailing whitespace
    return text.strip()


def remove_repeated_lines(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """
    Remove header/footer lines that repeat across many pages.
    A line counts as a header/footer if it appears on at least 30% of pages
    (and there are at least 4 pages, otherwise we can't tell).
    """
    if len(pages) < 4:
        return pages

    # Count on how many DIFFERENT pages each line appears
    line_page_count: dict[str, int] = {}
    for _, text in pages:
        # set() so a line repeated twice on one page only counts once
        for line in set(line.strip() for line in text.split("\n")):
            if line:
                line_page_count[line] = line_page_count.get(line, 0) + 1

    threshold = max(3, int(len(pages) * 0.3))
    repeated = {line for line, count in line_page_count.items() if count >= threshold}

    cleaned_pages: list[tuple[int, str]] = []
    for page_number, text in pages:
        # Keep lines that are NOT repeated headers/footers AND are not just a page number
        # (We strip() each line to ignore whitespace-only lines.), We remove lines that are just digits (page numbers) and lines that are in the repeated set.
        kept_lines = [
            line for line in text.split("\n")
            if line.strip() not in repeated and not line.strip().isdigit()
        ]
        new_text = clean_text("\n".join(kept_lines))
        if new_text:
            cleaned_pages.append((page_number, new_text))

    return cleaned_pages


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    """
    Read a file and return a list of (page_number, text) pairs.
    Supports .pdf, .txt and .md files.
    """
    suffix = file_path.suffix.lower()
    pages: list[tuple[int, str]] = []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                pages.append((page_number, text))

        # NEW: strip headers/footers that repeat across pages
        pages = remove_repeated_lines(pages)

    elif suffix in (".txt", ".md"):
        text = clean_text(file_path.read_text(encoding="utf-8", errors="ignore"))
        if text:
            pages.append((1, text))  # plain text has no pages, so we call it page 1

    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt or .md")

    return pages


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Cut one long text into overlapping chunks, preferring natural break points.
    """
    chunks: list[str] = []
    start = 0  # where the current chunk begins

    while start < len(text):
        # The furthest this chunk could reach
        end = min(start + chunk_size, len(text))

        # If we're not at the very end of the text, try to end on a natural break
        if end < len(text):
            window = text[start:end]
            # Try the best kind of break first, then fall back to weaker ones
            for separator in ["\n\n", "\n", ". ", " "]:
                position = window.rfind(separator)  # last occurrence inside the window
                # Only accept the break if it's in the back half of the window,
                # otherwise we'd create tiny chunks
                if position > chunk_size * 0.5:
                    end = start + position + len(separator)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Reached the end of the text? Stop.
        if end >= len(text):
            break

        # Move forward, but step BACK by `overlap` so neighbors share some text.
        # max(..., start + 1) guarantees we always move forward (no infinite loop).
        start = max(end - overlap, start + 1)

    return chunks


def ingest_file(file_path: Path, display_name: str | None = None) -> tuple[int, list[Chunk]]:
    """
    Full ingestion for one file: extract -> clean -> chunk.
    Returns (number_of_pages, list_of_Chunk_objects).
    """
    source = display_name or file_path.name
    pages = extract_pages(file_path)

    all_chunks: list[Chunk] = []
    chunk_index = 0  # counts chunks across the whole file

    for page_number, page_text in pages:
        pieces = split_text(page_text, settings.chunk_size, settings.chunk_overlap)

        for piece in pieces:
            # uuid5 makes a DETERMINISTIC ID: same input -> same ID every time.
            # Qdrant requires IDs to be integers or UUIDs, so we use a UUID.
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{page_number}:{chunk_index}"))

            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=source,
                    page=page_number,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return len(pages), all_chunks