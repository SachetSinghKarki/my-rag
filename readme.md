# Insurance Policy RAG Q&A

A Retrieval-Augmented Generation (RAG) system that answers questions about an insurance policy PDF, with answers grounded in the actual document text.

**Live demo:** [https://my-rag-1-0.onrender.com/docs](https://my-rag-1-0.onrender.com/docs)  
**Source code:** [github.com/SachetSinghKarki/my-rag](https://github.com/SachetSinghKarki/my-rag)

## What it does

- Reads a 21-page insurance policy PDF
- Splits it into chunks
- Converts each chunk into a vector using a local embedding model
- Stores chunks and vectors in a persistent vector database (Chroma)
- Retrieves the most relevant chunks for a user question
- Generates an answer using Gemini, restricted to the retrieved content

## Stack

- **PDF extraction:** `pypdf`
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensions, local, no API cost)
- **Vector database:** Chroma (`PersistentClient`, saved to `./chroma_db`)
- **LLM:** Gemini (`gemini-3.5-flash-lite`) via `google-genai`
- **Backend:** FastAPI, Pydantic
- **Deployment:** Docker (CPU-only PyTorch, `linux/amd64`) + Render

## Pipeline

1. **Read** — extract text from all PDF pages, join with newlines
2. **Chunk** — split into 500-character chunks with 100-character overlap
3. **Embed** — convert each chunk to a 384-dimensional vector
4. **Store** — persist chunks + vectors in Chroma
5. **Query** — embed the question with the same model, retrieve top-3 chunks
6. **Generate** — prompt Gemini to answer **only** from retrieved chunks, with a fallback ("Not found in the documents") if the answer is absent

## Architecture

The project is split into three files, each with one job:

| File | Responsibility | Runs when |
|------|----------------|-----------|
| `ingest.py` | Read PDF, chunk, embed, store in Chroma | Once, or when the PDF changes |
| `rag.py` | Load collection, embed question, retrieve, generate | Imported by `main.py` |
| `main.py` | FastAPI endpoint, request validation | Every server start / request |

This separation means ingestion (slow, expensive) is decoupled from querying (fast, constant). The API never re-ingests; it only queries the existing collection.

## Key engineering decisions

### Chunk size: 500 characters, 100 overlap

I tested two configurations on the same 21-page policy:

| Config | Chunks | Result |
|--------|--------|--------|
| 500/100 | 139 | Coherent clauses; answers were complete and detailed |
| 200/40 | 347 | Fragmented clauses; retrieval returned a table-of-contents chunk and partial sentences; answers were shorter and missed context |

**Decision:** 500/100. Legal policy clauses are long; smaller chunks break them apart. Smaller chunks are not "more precise"—they are more fragmented.

### Persistent storage, and its trap

Chroma is configured with `PersistentClient(path="./chroma_db")`. On first run, the system reads the PDF, chunks, embeds, and stores. On subsequent runs, it loads the collection from disk and **skips ingestion**.

**Critical lesson:** If you change `CHUNK_SIZE`, `CHUNK_OVERLAP`, the PDF, or the embedding model, you **must delete `chroma_db/`** before running. Otherwise, the system silently queries stale data—no error, just wrong assumptions. In production, this would be automated with a document hash.

### Grounded generation

The prompt instructs the model to answer **only** from the retrieved materials and to say "Not found in the documents" if the answer is absent. This reduces hallucination. The model is not allowed to use its training knowledge.

### Docker and CPU-only PyTorch

The Docker image uses `python:3.13-slim` and installs PyTorch from the CPU-only index **before** the rest of the dependencies. This avoids downloading the ~2 GB CUDA stack, which Render cannot use (no GPU). The image is built for `linux/amd64` because Render's servers run on x86_64, not ARM64.

## Known limitations

- **Table of contents pollution:** With smaller chunks, the table of contents can be retrieved as a relevant chunk, even though it contains no answer. Evaluation is needed to catch this.
- **No evaluation yet:** Ragas metrics (faithfulness, answer relevancy) are planned. Numbers will be added here once measured.
- **Single document:** The system currently handles one PDF. Multi-document ingestion is future work.
- **No reranking:** Retrieval is pure vector similarity. Hybrid search + cross-encoder reranking are planned.
- **Local embedding model:** `all-MiniLM-L6-v2` is fast and free, but may not capture insurance-specific jargon as well as a domain-tuned model.
- **Render free tier:** The service sleeps after inactivity. The first request may take 30–60 seconds to wake the container.

## How to run locally

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Add your Gemini API key to .env
echo "GEMINI_API_KEY=your_key_here" > .env

# Build the vector store (once)
python3 ingest.py

# Start the API
uvicorn main:app --reload


## Evaluation Results (Ragas)

Evaluated on 10 manually written question-answer pairs about the policy.

| Metric | Score | What it means |
|--------|-------|---------------|
| **Faithfulness** | 0.80 | 80% of answer claims are grounded in retrieved chunks |
| **Answer Relevancy** | 0.44 | Answers often miss the question due to retrieval failures |

**Known issues found during evaluation:**
- Questions about the cover page (policy number, policyholder) returned "Not found" because the retrieval did not surface the cover-page chunks.
- This is a **retrieval problem**, not a generation problem. The answer was in the PDF but not in the top-3 retrieved chunks.

**Planned fixes (next iteration):**
- Hybrid search (BM25 + vector) to catch exact terms like policy numbers.
- Cross-encoder reranking to improve retrieval quality.
- Smaller chunk size or parent-child retrieval for cover-page facts.