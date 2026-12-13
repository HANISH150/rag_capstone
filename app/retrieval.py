# Step 7: turn text into vectors (Embedder) and store/search them (VectorStore).
# Step 8 will add BM25, rank fusion and reranking to this same file.

import re

from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import Chunk


class Embedder:
    """Wraps the BGE model. Create ONE instance and reuse it (loading is slow)."""

    def __init__(self) -> None:
        # Loads the model into memory (a few seconds). We only want to do this once.
        self.model = SentenceTransformer(settings.embedding_model_name)
        # Ask the model how long its vectors are (384 for bge-small)
        self.dimension: int = self.model.get_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks. NO prefix here, chunks stay as they are."""
        vectors = self.model.encode(
            texts,
            batch_size=32,                # process 32 chunks at a time
            normalize_embeddings=True,    # scale each vector to length 1 (good for cosine)
            show_progress_bar=False,
        )
        # Convert numpy arrays to plain Python lists, which Qdrant accepts
        return vectors.tolist()

    def embed_query(self, question: str) -> list[float]:
        """Embed a user question. The BGE prefix goes on QUESTIONS only."""
        vector = self.model.encode(
            settings.bge_query_prefix + question,
            normalize_embeddings=True,
        )
        return vector.tolist()


class VectorStore:
    """Wraps Qdrant. Stores chunk vectors + metadata, and searches them."""

    def __init__(self, dimension: int) -> None:
        # path=... means Qdrant runs INSIDE our program and saves to a local folder.
        # No Docker or server needed. Data survives restarts.
        self.client = QdrantClient(path=settings.qdrant_path)
        self.collection = settings.collection_name
        self._ensure_collection(dimension)

    def _ensure_collection(self, dimension: int) -> None:
        """Create the collection (like a table) if it doesn't exist yet."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=dimension,                  # must match the embedding size (384)
                    distance=models.Distance.COSINE, # how "closeness" is measured
                ),
            )

    def delete_source(self, source: str) -> None:
        """Delete every chunk that came from one file (used before re-ingesting it)."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source),
                        )
                    ]
                )
            ),
        )

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks together with their vectors."""
        points = [
            models.PointStruct(
                id=chunk.chunk_id,        # our deterministic UUID
                vector=vector,            # the 384 numbers
                payload={                 # extra info saved alongside the vector
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        # upsert = insert new, or overwrite if the same ID already exists
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: list[float], top_k: int) -> list[dict]:
        """Return the top_k closest chunks as plain dictionaries."""
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,   # also return text/source/page, not just IDs
        )
        # Each hit has .score (similarity) and .payload (our saved info)
        return [{**hit.payload, "score": hit.score} for hit in result.points]

    def get_all_chunks(self) -> list[dict]:
        """Read every stored chunk (text + metadata) back out of Qdrant."""
        chunks: list[dict] = []
        offset = None  # "bookmark" that tells scroll() where to continue from

        while True:
            # scroll() returns one batch of points plus a bookmark for the next batch
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,            # batch size
                offset=offset,
                with_payload=True,    # we need the text and metadata
                with_vectors=False,   # we don't need the 384 numbers here
            )
            chunks.extend(point.payload for point in points)

            # No bookmark means we've read everything
            if offset is None:
                break

        return chunks

    def count(self) -> int:
        """How many chunks are stored in total."""
        return self.client.count(collection_name=self.collection, exact=True).count

    def close(self) -> None:
        """Release the local database folder (important, see the note below)."""
        self.client.close()

# ----------------------------------------------------------------------
# Step 8 additions: BM25 (keyword search), RRF (merging), reranking
# ----------------------------------------------------------------------

# Very common words that carry no meaning for keyword search.
# Without this, BM25 would waste effort matching "the", "is", "of"...
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in", "on",
    "for", "and", "or", "it", "this", "that", "what", "why", "how", "do", "does",
    "can", "we", "i", "you", "with", "as", "at", "by", "from",
}


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into simple words (letters and digits only)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


class BM25Index:
    """Keyword search over all chunks. Lives in memory, rebuilt after each ingest."""

    def __init__(self) -> None:
        self.chunks: list[dict] = []     # the chunk dictionaries, in the same order as the index
        self.bm25: BM25Okapi | None = None

    def build(self, chunks: list[dict]) -> None:
        """(Re)build the keyword index from a list of chunk dictionaries."""
        if not chunks:
            # Nothing to index: swap in an empty state
            self.chunks, self.bm25 = [], None
            return

        # Build the NEW index in local variables first (takes a moment)...
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
        new_bm25 = BM25Okapi(tokenized_corpus)

        # ...then swap both in together, so a search never sees half-old, half-new data
        self.chunks, self.bm25 = chunks, new_bm25

    def search(self, query: str, top_k: int) -> list[dict]:
        """Return the top_k chunks that best match the query's words."""
        if self.bm25 is None:
            return []

        # One score per chunk: higher = more query words found (rare words count more)
        scores = self.bm25.get_scores(tokenize(query))

        # Sort chunk positions from best score to worst, keep the top_k
        best_positions = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        # Drop chunks with score 0 or less: they share no useful words with the query
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in best_positions
            if scores[i] > 0
        ]


def reciprocal_rank_fusion(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """
    Merge several ranked lists into one using Reciprocal Rank Fusion.
    Each chunk earns 1 / (k + rank) points from every list it appears in.
    """
    fused_scores: dict[str, float] = {}   # chunk_id -> total points
    chunk_by_id: dict[str, dict] = {}     # chunk_id -> chunk data

    for ranking in rankings:
        # enumerate(start=1) so the best chunk has rank 1 (not 0)
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit["chunk_id"]
            # Remove the old per-system "score": it isn't comparable across systems
            chunk_by_id[chunk_id] = {key: value for key, value in hit.items() if key != "score"}
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    # Highest total points first
    ordered_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return [{**chunk_by_id[cid], "rrf_score": fused_scores[cid]} for cid in ordered_ids]


class Reranker:
    """
    Wraps FlashRank. The model is loaded ONCE here in __init__ and reused,
    because loading it on every request would add big, avoidable latency.
    """

    def __init__(self) -> None:
        self.ranker = Ranker()   # downloads/loads a small model that runs on CPU

    def rerank(self, question: str, hits: list[dict], top_n: int) -> list[dict]:
        """Re-score hits by reading question + chunk together; return the best top_n."""
        if not hits:
            return []

        # FlashRank expects a list of {"id": ..., "text": ...} dictionaries
        passages = [{"id": hit["chunk_id"], "text": hit["text"]} for hit in hits]
        results = self.ranker.rerank(RerankRequest(query=question, passages=passages))

        # Map IDs back to our full chunk data (source, page...)
        hit_by_id = {hit["chunk_id"]: hit for hit in hits}

        # FlashRank returns results sorted best-first; keep only the top_n
        return [
            {**hit_by_id[result["id"]], "rerank_score": float(result["score"])}
            for result in results[:top_n]
        ]


class HybridRetriever:
    """Runs the whole retrieval pipeline: dense + BM25 -> RRF -> rerank."""

    def __init__(self, embedder: Embedder, store: VectorStore,
                 bm25: BM25Index, reranker: Reranker) -> None:
        self.embedder = embedder
        self.store = store
        self.bm25 = bm25
        self.reranker = reranker

    def refresh_bm25(self) -> None:
        """Rebuild the keyword index from whatever is currently in Qdrant."""
        self.bm25.build(self.store.get_all_chunks())

    def search_stages(self, question: str) -> dict[str, list[dict]]:
        """Run the pipeline and return the results of EACH stage (handy for debugging)."""
        top_k = settings.retrieve_top_k     # 20 candidates
        top_n = settings.rerank_top_n       # 5 survivors

        # Stage 1a: dense search (meaning). The BGE prefix is added inside embed_query.
        dense_hits = self.store.search(self.embedder.embed_query(question), top_k)

        # Stage 1b: BM25 search (exact words)
        sparse_hits = self.bm25.search(question, top_k)

        # Stage 1c: merge both lists with RRF and keep the best top_k
        fused_hits = reciprocal_rank_fusion([dense_hits, sparse_hits])[:top_k]

        # Stage 2: rerank. We pass the RAW question (no BGE prefix: that's only for BGE).
        reranked_hits = self.reranker.rerank(question, fused_hits, top_n)

        return {
            "dense": dense_hits,
            "sparse": sparse_hits,
            "fused": fused_hits,
            "reranked": reranked_hits,
        }

    def hybrid_search(self, question: str) -> list[dict]:
        """Dense + BM25 merged with RRF. No reranker. Returns up to retrieve_top_k chunks, best first."""
        top_k = settings.retrieve_top_k

        # Dense search (meaning) and BM25 search (exact words)
        dense_hits = self.store.search(self.embedder.embed_query(question), top_k)
        sparse_hits = self.bm25.search(question, top_k)

        # Merge both lists with Reciprocal Rank Fusion
        return reciprocal_rank_fusion([dense_hits, sparse_hits])[:top_k]

    def retrieve_reranked(self, question: str) -> list[dict]:
        """The original Day 32 pipeline: hybrid -> rerank -> score gate."""
        reranked = self.search_stages(question)["reranked"]

        # No results, or even the best chunk looks irrelevant -> return nothing.
        # An empty list becomes "I do not have enough information" in llm.py.
        if not reranked or reranked[0]["rerank_score"] < settings.min_rerank_score:
            return []

        return reranked

    def retrieve(self, question: str) -> list[dict]:
        """The answer-ready chunks that Gemini receives. The pipeline depends on settings.use_reranker."""
        if settings.use_reranker:
            return self.retrieve_reranked(question)

        # Default: hybrid search only. Keep the top 5, same number the reranker would keep.
        return self.hybrid_search(question)[: settings.rerank_top_n]