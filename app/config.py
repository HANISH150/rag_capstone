# Central place for ALL settings. Other files import `settings` from here.

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # Tell pydantic-settings to read values from the .env file.
    # extra="ignore" means unknown lines in .env won't cause errors.
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # --- Secrets (no default: the app refuses to start if the key is missing) ---
    gemini_api_key: str

    # --- LLM settings ---
    # Model names change over time. If this one errors later,
    # check Google AI Studio for the current model name and update it here.
    gemini_model: str = "gemini-3.5-flash-lite"

    # --- Embedding model (runs locally on your computer) ---
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    # BGE recommends this prefix on QUESTIONS only (not on document chunks)
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # --- Vector database (Qdrant stores its files in this local folder) ---
    qdrant_path: str = str(BASE_DIR / "qdrant_data")
    collection_name: str = "documents"

    # --- Chunking settings ---
    chunk_size: int = 800        # max characters per chunk
    chunk_overlap: int = 150     # characters shared between neighboring chunks

    # --- Retrieval settings ---
    retrieve_top_k: int = 20     # how many candidates to fetch cheaply
    rerank_top_n: int = 5        # how many survive reranking and go to Gemini

    # If the BEST reranked chunk scores below this, we treat the question as
    # "not covered by the documents" and send no context to Gemini.
    # Chosen from real data: real questions scored 0.69+, pizza scored 0.0000.
    min_rerank_score: float = 0.01
    
    # Should the reranker + score gate run? Our Day 33 evals showed they caused false
    # refusals (3 of 26 answerable questions) without improving answers, so the default
    # is False: hybrid search only (dense + BM25 + RRF). Set USE_RERANKER=true in .env
    # to switch the original Day 32 behaviour back on.
    use_reranker: bool = False

    # --- File storage ---
    upload_dir: str = str(BASE_DIR / "data" / "uploads")

    # The exact message returned when the documents don't contain the answer.
    # Kept in config so the prompt, the code, and our evals all use the SAME text.
    no_answer_message: str = "I do not have enough information to answer."


# Create ONE settings object that the whole app shares.
settings = Settings()