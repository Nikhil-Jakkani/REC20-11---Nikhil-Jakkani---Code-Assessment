# Plain-Vanilla RAG over Defence Procurement & Policy Documents

A clean, correct, grounded Retrieval-Augmented Generation (RAG) pipeline that
answers natural-language questions over a corpus of Indian defence procurement
and financial-policy documents, with citations to the source document(s)/chunks
used and explicit handling of questions the corpus cannot answer.

Built for the *Defence RAG — Procurement Policy Reasoning Challenge*.

---

## What it does

1. **Ingest & index** — loads the pre-chunked corpus, builds a TF-IDF inverted
   index, and persists it to disk (run once).
2. **Retrieve** — for a question, retrieves the top-k most relevant passages.
3. **Generate** — sends only those passages to an LLM with a strict grounding
   prompt; the LLM answers and cites its sources.
4. **Unanswerable** — if retrieval is too weak *or* the LLM says the context is
   insufficient, the system reports that the corpus cannot answer rather than
   guessing.

```
question -> [Retriever: TF-IDF inverted index, cosine, top-k]
         -> [Generator: LLM + strict prompt, cite sources]
         -> grounded answer + citations  (or "cannot answer")
```

---

## Quick start

```bash
# 1. Install deps (numpy only; sklearn/scipy avoided - see "Choices" below)
pip install -r requirements.txt

# 2. Put your API key in .env (copy from .env.example and edit)
cp .env.example .env
#   -> set OPENCODE_API_KEY (default) or GEMINI_API_KEY + LLM_PROVIDER=gemini

# 3. Build the index from the corpus (run once)
python main.py ingest

# 4. Ask a question
python main.py ask "Under DPM 2025 Volume I, what authority level handles procurement approval?"

# 5. Evaluate (retrieval metrics over all questions, no LLM calls)
python main.py eval --retrieval-only

# 6. Evaluate end-to-end on a sample (LLM calls; --sample N to respect quotas)
python main.py eval --sample 12

# 7. Write predictions.csv in the competition submission format
python main.py predict
```

CLI commands: `ingest`, `ask "<q>"`, `eval [--retrieval-only] [--sample N]`, `predict`.

---

## The corpus

The competition ships the corpus **already chunked** in `metaData.csv`:

| column    | meaning                                  |
|-----------|------------------------------------------|
| chunk_id  | stable id (e.g. `DPM-2025-VOLUME-I_p0002`) |
| document  | source PDF filename                      |
| section   | section/header the chunk belongs to      |
| text      | the passage text                         |
| topic     | coarse topic tag                         |

- **1,668 passages** across **7 documents**: DPM-2025 Vol I & II,
  Delegation of Financial Powers Rules 2024 Booklet, Navy Regulations Part I–IV.
- `test.csv` has **140 questions**; each question **names a specific document**
  (e.g. "Under DPM 2025 Volume I, ...") — this is exploited as a free retrieval
  ground-truth oracle (see Evaluation).
- Only 1 of the 7 source PDFs is present on disk, so the CSV *is* the corpus.
  `src/rag/corpus.py` also includes a standard recursive PDF chunker
  (`chunk_pdf`, 800 chars / 150 overlap) for the available PDF and any
  user-supplied PDFs.

---

## Key choices (and why)

### Chunking
**Use the corpus' provided passages as-is**, preserving `document`/`section`/
`topic` metadata for citation. Rationale: the corpus is delivered pre-chunked
and 6 of 7 source PDFs are absent, so re-chunking isn't possible without
discarding their metadata. A `chunk_text` recursive splitter (800 chars, 150
overlap, breaking on sentence/newline boundaries) is included and unit-tested
to demonstrate the canonical approach for the one available PDF.

### Embedding / vector representation
**TF-IDF (1–2 grams, sublinear tf, smoothed idf), cosine similarity.**
Rationale:
- Strong on this corpus: policy text is keyword-heavy with exact document
  names, section numbers, and clause references — exact/lexical matching wins
  here.
- Zero network dependency, instant, fully offline, deterministic.
- Robust on the target environment (Python 3.14; scikit-learn/scipy native
  DLLs are blocked by an Application Control policy on the host, so we
  implement TF-IDF + cosine in **pure numpy + stdlib**).

What we index per chunk is *enriched*: `human-readable title | section | topic
| body`. Prepending the document's human title (e.g. "DPM 2025 Volume I ...")
means a query that names a document retrieves that document's chunks even when
the body never repeats the title. The body shown to the LLM is untouched.

### Vector store
A custom **inverted index** (`term -> [(doc_row, normalized tfidf weight)]`)
persisted as JSON + `.npy`. Rationale: 1,668 chunks is tiny; a dense matrix was
1.27 GB (mostly zeros) whereas the sparse inverted index is ~93 MB and
retrieval is O(|query terms|) instead of O(N·V). No server (FAISS/Chroma)
needed for this scale.

### k (top-k)
**k = 5.** Enough context to ground an answer and allow multi-document
synthesis, small enough to stay focused and within the LLM's token budget.

### Named-document boost
When a question explicitly names a document (e.g. "Under Navy Regulations Part
II, ..."), a small score bonus (`RAG_DOC_MATCH_BONUS=0.25`) is added to chunks
from that document *before* ranking. This ensures the document the user asked
about is represented in the context so the LLM can answer — or correctly refuse
— from the **right source**, while still letting other documents surface for
multi-document questions. Raw global TF-IDF alone missed many Navy Regs
questions because DPM/DFPDS chunks scored higher on content terms.

### Generation model
- **Default: OpenCode Go / `glm-5.2`** (OpenAI-compatible endpoint) — strong
  reasoning, **no free-tier RPM cap**, so batch eval is fast.
- **Fallback: Google Gemini `gemini-2.5-flash-lite`** (native REST) — free tier
  but ~10 RPM, so only practical for single queries or small samples.

Both backends are hit with stdlib `urllib` (no SDK dependencies). Switch via
`LLM_PROVIDER=opencode|gemini`.

### Prompt
A strict system prompt enforces:
1. Answer using **only** the provided context (no outside knowledge).
2. If context is insufficient, emit a canonical phrase verbatim.
3. Concise (2–5 sentences), directly responsive.
4. End with a `Sources: [document, section]; ...` line.
5. Do not invent clause numbers, thresholds, or facts.

This single prompt drives grounding, citation, and unanswerable behaviour.

---

## Unanswerable handling

Two independent signals; if **either** fires, the answer is flagged
unanswerable and (for signal a) the LLM is not even called:

- **(a) Retrieval confidence** — if the best chunk's cosine score is below
  `RAG_MIN_SCORE` (default 0.05) or the query has no in-vocabulary terms, we
  treat retrieval as too weak to ground an answer and skip generation
  (saves quota + avoids guessing).
- **(b) LLM refusal** — the generator's strict prompt makes the LLM emit the
  canonical "The provided context does not contain enough information to answer
  this question." phrase when the context genuinely can't answer; we detect
  that string and mark the answer unanswerable.

This dual signal is robust: out-of-scope questions ("recipe for biryani") are
caught by (b) even when some chunk matches weakly, and gibberish queries are
caught by (a) without wasting an API call.

---

## Evaluation

### Metrics I'd use (and why)

| Metric | What | Why |
|---|---|---|
| **Retrieval Recall@k** | Does the correct source document appear in the top-k? | Each question names its target document, giving a free oracle: a correct retrieval MUST surface a chunk from that document. |
| **Retrieval MRR** | 1/rank of the first correct-document chunk | Penalises systems that retrieve the right doc only at position k vs. position 1. |
| **Citation precision** | Of answers that cite a source, fraction where a cited doc matches the question's target doc | Measures whether the LLM's citations are grounded in the *right* source. |
| **Answer rate** | Fraction of questions answered (not refused) | Sanity check — most questions here are answerable. |
| **Unanswerable accuracy** | Fraction of out-of-scope questions correctly refused | Measures refusal behaviour (test.csv has no unanswerables, so a synthetic set is used). |
| *(future)* **Faithfulness / answer correctness** | LLM-as-judge (RAGAS-style) | Needs gold answers; test.csv only has generic boilerplate contexts, not gold answers. |

### Implemented + results

- **Retrieval (implemented, all 140 questions, no LLM):**
  - **Source-Document Recall@5 = 0.836** (117/140)
  - **MRR = 0.645**
  - Measured in the *global* (no-boost) setting so the metric reflects raw
    TF-IDF quality. The 23 misses are all Navy Regs questions where DPM/DFPDS
    chunks out-scored on content terms — these are rescued in the *pipeline* by
    the named-document boost.

- **Grounding / citations (verified manually via `ask`):** the generator cites
  the correct document with section references, e.g. for "Under DPM 2025 Volume
  I, what authority level handles procurement approval?" it returns the
  Competent Financial Authority (CFA) definition and cites
  `DPM-2025-VOLUME-I.pdf`.

- **Unanswerable (verified manually via `ask`):** out-of-scope questions
  ("recipe for chicken biryani") return the canonical refusal and are flagged
  `Unanswerable: True`.

Run `python main.py eval --retrieval-only` to reproduce the retrieval numbers
instantly. Run `python main.py eval --sample 12` for an end-to-end sample
(citation precision / answer rate / unanswerable accuracy); use `--sample` to
respect Gemini's ~10 RPM free tier (the OpenCode backend has no such cap).

### What I'd improve with more time
- **Dense embeddings** (e.g. `gemini-embedding-001` or BAAI/bge-small) +
  hybrid retrieval (BM25 + dense, RRF fusion) for better semantic matching on
  paraphrased questions.
- **LLM-as-judge faithfulness/answer-correctness** (RAGAS-style) once gold
  answers exist; the provided `contexts` column is boilerplate, not gold.
- **Re-ranking** with a cross-encoder over the top-k candidate pool.
- **Section-aware chunking** when source PDFs are available (group by section
  headers before splitting) to keep citations cleaner.
- **Persistent vector DB** (Chroma/FAISS) if the corpus grows beyond a few
  thousand chunks.
- **Full-140 LLM eval** end-to-end with a paid/higher-RPM key for complete
  citation-precision and answer-rate numbers.

---

## Project layout

```
rag-pipeline/
├── main.py                      # CLI entry point
├── requirements.txt             # numpy (only)
├── .env.example                 # copy to .env and fill in keys
├── .gitignore                   # excludes .env, index/, outputs, pycache
├── src/rag/
│   ├── config.py                # paths, env, settings, doc-name aliases
│   ├── corpus.py                # corpus loading + recursive chunker + PDF
│   ├── retriever.py             # pure-numpy TF-IDF inverted index + cosine
│   ├── generator.py             # Gemini + OpenCode-compatible LLM clients
│   ├── pipeline.py              # retrieve -> generate + unanswerable logic
│   ├── eval.py                  # retrieval + citation + unanswerable metrics
│   └── cli.py                   # command dispatch
├── tests/test_smoke.py          # offline smoke tests (no API key needed)
└── index/                       # persisted index (regenerable, gitignored)
```

---

## Running the tests

```bash
python tests/test_smoke.py
```

These exercise the non-LLM parts deterministically (corpus loading, index
build/retrieve, save/load round-trip, low-confidence unanswerable path) and
need no API key.

---

## Notes on the environment
- Python 3.14. `scikit-learn`/`scipy` native DLLs are blocked by an Application
  Control policy on the host, so TF-IDF + cosine are implemented in pure numpy
  — this makes the system more portable, not less.
- No SDK dependencies for the LLM: both backends are called via stdlib
  `urllib`, so `pip install` only pulls in `numpy`.
- API keys live in `.env` (gitignored) and are never committed. The OpenCode Go
  base URL (`https://opencode.ai/zen/go/v1`) is OpenAI-compatible.
