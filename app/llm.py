# Step 9: build the grounded prompt, call Gemini, stream the answer,
# and turn the retrieved chunks into citations.

from collections.abc import Iterator

from google import genai
from google.genai import types

from app.config import settings
from app.schemas import Citation


# The "rules of behaviour" we give Gemini. This is the grounding prompt.
# {no_answer} is filled in below so the refusal text is defined in ONE place.
SYSTEM_INSTRUCTION = """You are a helpful assistant that answers questions using ONLY the numbered sources provided in the user message.

Rules:
1. Base your answer only on the sources. Do not use outside knowledge.
2. You may combine information from several sources and make reasonable, simple inferences from them.
3. After each fact, add the number of the source it came from in square brackets, like [1] or [2][3].
4. If the sources do not contain the information needed, reply with exactly: "{no_answer}"
5. Never invent source numbers. Only use numbers that appear in the sources.
6. Keep the answer clear and concise.""".format(no_answer=settings.no_answer_message)


class LLMClient:
    """Wraps the Gemini client. Create ONE instance and reuse it."""

    def __init__(self) -> None:
        self.client = genai.Client(api_key=settings.gemini_api_key)

    @staticmethod
    def build_prompt(question: str, chunks: list[dict]) -> str:
        """Put the question and the numbered sources into one prompt string."""
        source_blocks = []
        # start=1 so the first source is [1], matching how humans count
        for number, chunk in enumerate(chunks, start=1):
            source_blocks.append(
                f"[{number}] (file: {chunk['source']}, page {chunk['page']})\n{chunk['text']}"
            )
        sources_text = "\n\n".join(source_blocks)

        return f"SOURCES:\n{sources_text}\n\nQUESTION: {question}\n\nANSWER:"

    @staticmethod
    def build_citations(chunks: list[dict]) -> list[Citation]:
        """Convert retrieved chunks into Citation objects (we know them, Gemini doesn't invent them)."""
        return [
            Citation(
                source=chunk["source"],
                page=chunk["page"],
                chunk_id=chunk["chunk_id"],
                snippet=chunk["text"][:200],   # short preview of the chunk
            )
            for chunk in chunks
        ]

    def stream_answer(self, question: str, chunks: list[dict]) -> Iterator[str]:
        """
        Yield the answer in small text pieces as Gemini generates them.
        If there are no chunks, skip Gemini and yield the refusal message.
        """
        # Pizza case: retrieval found nothing relevant -> no need to call the LLM at all
        if not chunks:
            yield settings.no_answer_message
            return

        prompt = self.build_prompt(question, chunks)

        stream = self.client.models.generate_content_stream(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,   # low = focused and consistent (from your Phase 1, Day 6)
            ),
        )

        for piece in stream:
            if piece.text:         # some pieces can be empty, skip those
                yield piece.text

    def answer(self, question: str, chunks: list[dict]) -> str:
        """Non-streaming version: collect all the pieces into one string."""
        return "".join(self.stream_answer(question, chunks))