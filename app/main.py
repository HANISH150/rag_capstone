# Step 10: the FastAPI app. Loads heavy things ONCE (lifespan) and exposes endpoints.

import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.config import settings
from app.ingestion import ingest_file
from app.llm import LLMClient
from app.retrieval import BM25Index, Embedder, HybridRetriever, Reranker, VectorStore
from app.schemas import AskRequest, AskResponse, IngestResponse

# Only these file types are accepted by /ingest
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}

# A lock so two uploads can't update Qdrant and the BM25 index at the same time
ingest_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before `yield`) and once at shutdown (after `yield`)."""
    print("Starting up: loading models (this takes a few seconds)...")

    # Make sure the upload folder exists
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)

    # Load every heavy object exactly ONCE
    embedder = Embedder()                                   # BGE model
    store = VectorStore(dimension=embedder.dimension)       # Qdrant (opens the local folder)
    retriever = HybridRetriever(embedder, store, BM25Index(), Reranker())  # FlashRank loads inside Reranker
    retriever.refresh_bm25()                                # build keyword index from stored chunks

    # app.state is a shared "shelf" where routes can find these objects later
    app.state.retriever = retriever
    app.state.llm = LLMClient()

    print(f"Ready. Chunks in database: {store.count()}")

    yield  # <-- the server runs and handles requests while we are paused here

    # Shutdown: release the Qdrant folder so the next start can open it
    print("Shutting down: closing Qdrant...")
    store.close()


app = FastAPI(title="Capstone RAG", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    """Quick check that the server is alive and how much data it holds."""
    retriever: HybridRetriever = request.app.state.retriever
    return {"status": "ok", "chunks_in_database": retriever.store.count()}


@app.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile, request: Request) -> IngestResponse:
    """Upload a file -> extract -> chunk -> embed -> store -> refresh keyword index."""
    retriever: HybridRetriever = request.app.state.retriever

    # Path(...).name strips any folders from the name, so a malicious name
    # like "../../x.pdf" can't write outside our upload folder
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="No file name provided.")

    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="Unsupported type. Use .pdf, .txt or .md")

    # Save the uploaded bytes to disk
    save_path = Path(settings.upload_dir) / filename
    with save_path.open("wb") as out_file:
        shutil.copyfileobj(file.file, out_file)

    # Extract + clean + chunk (corrupt files raise errors, so we catch them)
    try:
        pages, chunks = ingest_file(save_path, display_name=filename)
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"Could not read the file: {error}")

    if not chunks:
        raise HTTPException(status_code=422, detail="No text found (maybe a scanned PDF?).")

    # Embed OUTSIDE the lock (slow part), so other uploads aren't blocked while we wait
    vectors = retriever.embedder.embed_documents([chunk.text for chunk in chunks])

    # Update storage INSIDE the lock (fast part): replace old copy, add new, rebuild BM25
    with ingest_lock:
        retriever.store.delete_source(filename)
        retriever.store.add_chunks(chunks, vectors)
        retriever.refresh_bm25()

    return IngestResponse(
        filename=filename,
        pages=pages,
        chunks_created=len(chunks),
        message="File ingested successfully.",
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    """Ask a question and get the full answer + citations as JSON."""
    retriever: HybridRetriever = request.app.state.retriever
    llm: LLMClient = request.app.state.llm

    # Hybrid search + rerank. Empty list means "the documents don't cover this".
    chunks = retriever.retrieve(body.question)

    try:
        answer = llm.answer(body.question, chunks)
    except Exception as error:
        # 502 = "the service we depend on (Gemini) failed"
        raise HTTPException(status_code=502, detail=f"LLM call failed: {error}")

    return AskResponse(
        question=body.question,
        answer=answer,
        citations=llm.build_citations(chunks),
    )


@app.post("/ask/stream")
def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
    """Ask a question and receive the answer word by word, with sources at the end."""
    retriever: HybridRetriever = request.app.state.retriever
    llm: LLMClient = request.app.state.llm

    # Retrieval happens BEFORE streaming starts (it is fast: well under a second)
    chunks = retriever.retrieve(body.question)

    def token_stream():
        """A generator: each `yield` sends one piece to the user immediately."""
        try:
            # Send the answer pieces as Gemini produces them
            yield from llm.stream_answer(body.question, chunks)
        except Exception as error:
            # Headers are already sent, so we can't change the status code. Report in the text.
            yield f"\n\n[Error while generating the answer: {error}]"
            return

        # After the answer, list the sources (same numbering as the [1], [2] in the text)
        if chunks:
            yield "\n\nSOURCES:\n"
            for number, citation in enumerate(llm.build_citations(chunks), start=1):
                yield f"[{number}] {citation.source}, page {citation.page}\n"

    return StreamingResponse(token_stream(), media_type="text/plain")