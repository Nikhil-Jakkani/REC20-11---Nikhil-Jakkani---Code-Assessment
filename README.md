# Plain-Vanilla RAG Pipeline

A clean, grounded Retrieval-Augmented Generation (RAG) pipeline built to answer natural-language questions over a defence procurement policy document. This system provides explicit citations to the source chunks used and handles unanswerable questions without hallucinating.

Built for the *Defence RAG Procurement Policy Reasoning Challenge*.

---

## What it does

1. **Ingest & index** -> Extracts text from the source document, chunks it, builds a TF-IDF inverted index, and persists it to disk.
2. **Retrieve** -> For a given question, retrieves the top-k most relevant passages.
3. **Generate** -> Sends only those passages to an LLM with a strict grounding prompt; the LLM answers and cites its sources.
4. **Unanswerable** -> If retrieval is too weak *or* the LLM determines the context is insufficient, the system reports that it cannot answer rather than guessing.

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup environment variables
cp .env.example .env
# Set OPENCODE_API_KEY (default) or GEMINI_API_KEY + LLM_PROVIDER=gemini

# 3. Build the index from the document (run once)
python main.py ingest

# 4. Ask a question
python main.py ask "What authority level handles procurement approval?"

# 5. Evaluate retrieval metrics
python main.py eval --retrieval-only

# 6. Evaluate end-to-end on a sample 
python main.py eval --sample 10
