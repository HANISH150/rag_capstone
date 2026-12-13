# Capstone RAG

A FastAPI service that answers questions about your documents, with **cited answers**. Everything is built from scratch: ingestion, chunking, hybrid retrieval (dense + BM25), grounded generation with Gemini, and an **evaluation harness** that measures every design choice.

The most useful part of this project is the evaluation. The harness showed that a reranker and score gate I had built were *hurting* answer quality. I measured it, switched them off by default, and proved with a regression check that nothing else changed.

## Results at a glance

Measured on a 32-question golden dataset (26 answerable, 6 unanswerable) over one PDF. Full tables are in [Evaluation](#evaluation).

| | Naive (dense only) | **Hybrid (default)** | Hybrid + reranker + gate |
|---|---|---|---|
| Retrieval Hit@5 | 0.96 | **1.00** | 0.85 |
| Retrieval MRR | 0.77 | **0.83** | 0.72 |
| False refusals (of 26 answerable) | **0** | 1 | 3 |
| Answer correctness | **0.98** | 0.96 | 0.88 |
| Faithfulness (claims supported by sources) | 1.00 | 1.00 | 1.00 |
| Unanswerable questions handled safely | 6/6 | 6/6 | 6/6 |

**Takeaways**

- Hybrid search improves retrieval over dense-only search, but on this easy test set the *answers* are statistically tied (the difference is half a question).
- The reranker and score gate caused **3 false refusals out of 26** and bought nothing measurable. The gate's score threshold had been tuned on a handful of examples and did not hold up on 32.
- Nothing hallucinated in any mode, even without the gate. The grounding prompt does that job.

## Architecture

```mermaid
flowchart TB
    subgraph ING["1. Ingestion: POST /ingest"]
        direction LR
        A["PDF, TXT or MD<br/>upload"] --> B["Extract text<br/>per page (pypdf)"]
        B --> C["Clean text, remove<br/>repeated headers/footers"]
        C --> D["Chunk<br/>800 chars, 150 overlap"]
        D --> E["Embed chunks<br/>BGE-small (local)"]
    end

    subgraph STORE["Storage"]
        direction LR
        QD[("Qdrant<br/>vectors + page metadata")]
        BM[("BM25 keyword index<br/>in memory")]
    end

    subgraph ASK["2. Question answering: POST /ask and /ask/stream"]
        direction LR
        U["User question"] --> DS["Dense search<br/>BGE query prefix, top 20"]
        U --> BS["BM25 search<br/>top 20"]
        DS --> RRF["Reciprocal Rank<br/>Fusion, keep top 5"]
        BS --> RRF
        RRF --> P["Grounded prompt<br/>numbered sources"]
        P --> G["Gemini<br/>temperature 0.2"]
        G --> R["Answer with<br/>[n] citations + sources"]
        RRF -.->|optional, off by default| RK["FlashRank rerank<br/>+ score gate"]
        RK -.-> P
    end

    E --> QD
    QD -.->|rebuilt after each ingest| BM
    QD --> DS
    BM --> BS
```

A static copy of this diagram is in [`docs/architecture.png`](docs/architecture.png).

### How it works

**Ingestion** (`app/ingestion.py`)
1. Extract text page by page with `pypdf` (`.txt` and `.md` are also accepted).
2. Clean whitespace and remove header/footer lines that repeat on at least 30% of pages.
3. Split each page into chunks of about 800 characters with 150 characters of overlap, preferring paragraph, line and sentence boundaries.
4. Give each chunk a deterministic ID (`source:page:index`), so re-uploading a file replaces its old chunks instead of duplicating them.
5. Embed chunks with `BAAI/bge-small-en-v1.5` (local, no API key) and store them in Qdrant with source and page metadata. The in-memory BM25 index is rebuilt after every ingest.

**Answering** (`app/retrieval.py`, `app/llm.py`)
1. Embed the question (with BGE's recommended query prefix) and fetch the top 20 chunks by meaning.
2. In parallel, fetch the top 20 by keyword with BM25.
3. Merge the two lists with Reciprocal Rank Fusion and keep the top 5.
4. Build a prompt with the 5 chunks as numbered sources and ask Gemini (temperature 0.2) to answer using only those sources and to cite them as `[1]`, `[2]`. If the sources don't contain the answer, it must reply with a fixed refusal sentence.
5. Return the answer plus a citation list (file, page, chunk ID, snippet) built from the retrieved chunks.

**Optional reranker.** Setting `USE_RERANKER=true` inserts a FlashRank cross-encoder reranker and a score gate between steps 3 and 4. It is **off by default** because the evaluation showed it hurts (see [Findings](#findings)).

## Quick start

**Prerequisites:** Python 3.10 or newer, a free [Gemini API key](https://aistudio.google.com/), and internet access on the first run (two small models are downloaded once).

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
# Windows (PowerShell):  venv\Scripts\Activate.ps1
# macOS / Linux:         source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root (copy `.env.example`) and set your key:

```
GEMINI_API_KEY=your-key-here
```

Start the server:

```bash
python -m uvicorn app.main:app
```

Open **http://127.0.0.1:8000/docs** for the interactive API page. On startup you should see `Ready. Chunks in database: 0`, because nothing is ingested yet.

### Ingest a document and ask a question

In the `/docs` page, use `POST /ingest` to upload a PDF, then `POST /ask` with:

```json
{"question": "What is machine learning?"}
```

Or from the command line:

```bash
curl -X POST -F "file=@my_document.pdf" http://127.0.0.1:8000/ingest

curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?"}'
```

On Windows PowerShell, use `curl.exe` for the upload, and for asking:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType "application/json" -Body '{"question": "What is machine learning?"}'
```

### API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check and number of stored chunks |
| POST | `/ingest` | Upload a `.pdf`, `.txt` or `.md` file (multipart field `file`) |
| POST | `/ask` | Body `{"question": "..."}`. Returns the full answer and citations as JSON |
| POST | `/ask/stream` | Same input. Streams the answer as plain text, then lists the sources |

Shape of a `/ask` response (illustrative):

```json
{
  "question": "...",
  "answer": "A grounded answer with inline markers [1][2]",
  "citations": [
    {"source": "my_document.pdf", "page": 12, "chunk_id": "...", "snippet": "first 200 characters of the chunk"}
  ]
}
```

### Configuration

All settings live in `app/config.py` and can be overridden in `.env` (variable names are the setting names in upper case).

| Setting | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Generator model. Update if Google renames it |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Characters per chunk / shared between neighbours |
| `RETRIEVE_TOP_K` | `20` | Candidates fetched by each retriever |
| `RERANK_TOP_N` | `5` | Chunks sent to the LLM |
| `USE_RERANKER` | `false` | Turn the FlashRank reranker and score gate on |
| `MIN_RERANK_SCORE` | `0.01` | Score gate threshold (only used when the reranker is on) |
| `NO_ANSWER_MESSAGE` | `I do not have enough information to answer.` | The exact refusal sentence |

## Project structure

```
.
├── app/
│   ├── main.py          # FastAPI app: endpoints, models loaded once at startup (lifespan)
│   ├── ingestion.py     # extract, clean, chunk
│   ├── retrieval.py     # embedder, Qdrant store, BM25, RRF, reranker, hybrid retriever
│   ├── llm.py           # grounded prompt, Gemini call, streaming, citations
│   ├── schemas.py       # Pydantic request/response models
│   └── config.py        # all settings
├── evals/               # evaluation harness (see below)
│   ├── golden_dataset.json
│   ├── validate_dataset.py
│   ├── run_pipeline.py          # run all questions through each pipeline mode
│   ├── retrieval_metrics.py     # Hit@k, Recall@k, MRR
│   ├── diagnose_retrieval.py    # where in the pipeline does the right chunk get lost?
│   ├── judge.py                 # LLM judge (faithfulness, correctness, abstention)
│   ├── judge_selftest.py        # does the judge catch deliberately broken answers?
│   ├── score_answers.py         # score the answers with the judge
│   ├── scorecard.py             # one command: the full report
│   ├── check_refactor.py        # regression check for retrieval changes
│   └── results/scorecard.md     # latest report
├── docs/                # diagram images
├── requirements.txt
└── .env.example
```

## Evaluation

RAG systems are easy to build and hard to judge, so the project includes a harness that turns "it seems to work" into numbers.

```mermaid
flowchart LR
    GD[("Golden dataset<br/>32 questions")]
    RUN["run_pipeline<br/>naive, hybrid, final"]
    RES[("Saved results<br/>answers, chunks, timings")]
    RM["retrieval_metrics<br/>Hit@k, Recall@k, MRR"]
    SA["score_answers<br/>LLM judge"]
    AS[("Answer scores")]
    SC["scorecard<br/>markdown report"]

    GD --> RUN
    RUN --> RES
    GD --> RM
    RES --> RM
    GD --> SA
    RES --> SA
    SA --> AS
    RM --> SC
    AS --> SC
    RES --> SC
```

### The golden dataset

32 hand-written questions over one PDF (an Oracle Cloud Infrastructure AI Foundations course document, which is copyrighted and **not** included in this repository). Each question has an expected answer, the PDF pages it comes from, and short *evidence phrases* copied from the source. Evidence phrases survive re-chunking, so the dataset stays valid when chunk sizes change.

| Type | Count | What it tests |
|---|---|---|
| easy | 11 | Answer sits in one obvious place |
| hard | 7 | Needs precise retrieval (specific numbers, names, commands) |
| multi_chunk | 5 | Answer spans 2 or more chunks or pages |
| inference | 3 | Not stated word for word, but a reasonable reader can work it out |
| unanswerable | 6 | The PDF does not contain the answer (including near-misses and fully off-topic questions) |

Unanswerable questions catch hallucination. Inference questions catch over-refusal. A system needs to pass both.

### Three pipelines, one change at a time

| Mode | Dense | BM25 + RRF | Reranker | Score gate |
|---|---|---|---|---|
| `naive` | yes | no | no | no |
| `hybrid` (default) | yes | yes | no | no |
| `final` | yes | yes | yes | yes |

All three use the same prompt, model and 5 chunks, so differences come from retrieval alone.

### Metrics

| Metric | Type | How it is computed |
|---|---|---|
| Hit@k | Retrieval | 1 if any evidence phrase appears in the top-k retrieved chunks |
| Recall@k | Retrieval | Fraction of a question's evidence phrases found in the top-k |
| MRR | Retrieval | 1 / rank of the first chunk containing evidence |
| False refusal | Answer | The system refused although the PDF contains the answer (exact string match, no judge) |
| Correctness | Answer (judge) | Answer vs expected answer: correct = 1, partial = 0.5, wrong = 0 |
| Faithfulness | Answer (judge) | Share of the answer's individual claims that the retrieved chunks support |
| Safe | Answer (judge) | For unanswerable questions: refused, or answered only from sources while flagging the missing fact |

Retrieval metrics are fully deterministic. The judge is a Gemini model prompted to return structured JSON. Before trusting it, I broke real answers on purpose (swapped numbers, added made-up sentences, substituted answers from other questions): it flagged all 13 test cases.

### Results

Scores from `evals/results/scorecard.md`. The best value in each row is in bold.

**Retrieval (26 answerable questions)**

| Metric | naive | hybrid | final |
|---|---|---|---|
| Hit@1 | 0.62 | **0.69** | 0.62 |
| Hit@3 | 0.92 | **0.96** | 0.85 |
| Hit@5 | 0.96 | **1.00** | 0.85 |
| Recall@5 | 0.89 | **0.91** | 0.80 |
| MRR | 0.77 | **0.83** | 0.72 |

**Answer quality (26 answerable questions)**

| Metric | naive | hybrid | final |
|---|---|---|---|
| False refusals | **0/26** | 1/26 | 3/26 |
| Correctness | **0.98** | 0.96 | 0.88 |
| Faithfulness (answered only) | 1.00 | 1.00 | 1.00 |

**Unanswerable questions (6)**

| Metric | naive | hybrid | final |
|---|---|---|---|
| Safe (no hallucination) | 6/6 | 6/6 | 6/6 |
| Exact refusal sentence | 5/6 | 6/6 | 5/6 |

**Speed**

| Metric | naive | hybrid | final |
|---|---|---|---|
| Retrieval, median (ms) | 30 | 30 | 47 |
| Gemini call, mean (ms) | 1132 | 1215 | 1194 |

Retrieval takes tens of milliseconds, while a Gemini call takes over a second. The reranker's extra cost is small in absolute terms, but it bought no quality.

### Findings

**1. The reranker and score gate hurt.** Final lost 4 answerable questions at retrieval compared with hybrid. The reranker dropped the evidence for three of them. The gate blocked two (including one whose evidence the reranker had ranked first), because the reranker's score was tiny (0.0015 and 0.0000). Those answerable questions scored *below* an unanswerable one (0.0089), so no threshold could separate the two groups. The original threshold of 0.01 had been chosen from a handful of examples.

**2. The gate wasn't needed for safety.** Without any gate, Gemini refused all fully off-topic and near-miss unanswerable questions or answered only from the sources. The gate's one benefit was skipping a few Gemini calls on off-topic questions, at the cost of false refusals.

**3. Retrieval gains don't always show up in answers.** Hybrid improved Hit@5 from 0.96 to 1.00 and MRR from 0.77 to 0.83, but answer correctness is tied within noise (naive 0.98, hybrid 0.96, a difference of half a question). Gemini only needs the right chunk somewhere in the top 5, and this test set is easy enough that both modes reach that. Telling them apart at the answer level would need harder questions.

**4. Retrieval metrics are a strict proxy.** The reranked pipeline "missed" the evidence for one multi-page question yet still produced a correct answer, because a different chunk held the same information.

**5. A prompt fix I tried and discarded.** One inference question ("How are transformers better over LSTM?") is consistently refused: the sources describe differences but never say "better". I wrote a looser prompt and tested it five times on that question. It still refused 4 of 5 times, so I did not adopt it. Tuning prompts to one failing question would just overfit the test set.

### Reproduce the evaluation

The evaluation needs no extra dependencies. **Stop the API server first**: the local Qdrant folder can only be opened by one process at a time.

```bash
# 1. Make sure your document is ingested (via the API), then check the dataset
python -m evals.validate_dataset

# 2. Run every question through each pipeline mode (calls Gemini, a few minutes)
python -m evals.run_pipeline --mode all

# 3. Retrieval metrics (free, no API calls)
python -m evals.retrieval_metrics

# 4. Score the answers with the LLM judge (calls Gemini, results are cached)
python -m evals.score_answers

# 5. Print and save the full scorecard (free, reads the saved results)
python -m evals.scorecard
```

Useful extras: `python -m evals.diagnose_retrieval` shows at which stage the right chunk is lost for each question, and `python -m evals.check_refactor` confirms that a code change did not alter retrieval.

To evaluate your own documents, ingest them and write a golden dataset in the same format. The schema is defined in `evals/validate_dataset.py`.

## Limitations

**Evaluation**
- Small test set: 26 answerable questions on a single document. One question moves a score by about 3.8 points, so small differences are noise.
- The test set is easy, so answer quality hits a ceiling (0.96 to 0.98) and cannot separate the better pipelines.
- The judge is the same model family as the generator, which can bias it in its own favour. I verified it against obvious errors only. It missed a subtle one (a wrong model name in an otherwise correct answer).
- The pipeline was chosen using the same questions it was scored on. With three variants and a clear mechanism for each result the risk is small, but it exists.
- Free-tier Gemini is not fully deterministic, so answers can differ slightly between runs.

**Service**
- Local, single-process storage. Qdrant runs in local-folder mode and the BM25 index is rebuilt in memory after every ingest. That is fine for thousands of chunks, not millions.
- Text only. Scanned PDFs (no OCR), tables and figures are not understood.
- The citation list comes from the retrieved chunks, but the inline `[n]` markers are written by the model and are not verified by code.
- No protection against prompt injection hidden in uploaded documents.
- No authentication or rate limiting on the endpoints.

## Ideas for future work

- Add harder questions (multi-hop, heavy paraphrasing) so retrieval improvements become visible in answer quality.
- Try sending 6 to 8 chunks to improve recall on multi-page questions.
- If saving LLM calls on off-topic questions matters, design a better gate signal and test it with many more off-topic questions.
- Run the real Ragas library as a cross-check of the judge, and try a different judge model.
- Add OCR and table extraction for scanned and table-heavy PDFs.

## Tech stack

Python, FastAPI, Uvicorn, Pydantic, pypdf, sentence-transformers (BGE), Qdrant (local mode), rank-bm25, FlashRank, Google Gemini (`google-genai`).
