"""TF-IDF retriever using an inverted index (pure numpy + stdlib).

scikit-learn is intentionally avoided (its scipy native DLLs are blocked by an
Application Control policy on the target Windows host). This is a small, correct
implementation using an **inverted index**:

  * Tokenize on word boundaries (\\w+), lowercased.
  * 1-2 gram bag of words.
  * sublinear tf: 1 + log(count).
  * Smoothed idf: log((1 + N) / (1 + df)) + 1.
  * L2-normalized document vectors; cosine similarity computed via an inverted
    index (term -> [(doc_row, weight), ...]) so retrieval is O(|query terms|),
    not O(N*V). Storage is sparse (~MB, not GB).

The index is persisted to disk (inverted index json + idf + chunk metadata) so
ingest runs once and queries are instant.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .corpus import Chunk
from .config import Settings, FILENAME_TO_TITLE, parse_target_document

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def ngrams(tokens: Sequence[str], n: int = 2) -> list[str]:
    out: list[str] = list(tokens)
    for i in range(len(tokens) - n + 1):
        out.append(" ".join(tokens[i:i + n]))
    return out


def indexable_text(chunk: Chunk) -> str:
    """Text used for the TF-IDF index: human title + section + topic + body.

    Prepending the document's human-readable title means a query that names a
    document (e.g. "Under DPM 2025 Volume I, ...") will retrieve chunks from
    that document even if the body never repeats the title. The body text shown
    to the LLM is untouched (we only enrich what we index).
    """
    title = FILENAME_TO_TITLE.get(chunk.document, chunk.document)
    return " | ".join(p for p in (title, chunk.section, chunk.topic, chunk.text) if p)


@dataclass
class Index:
    """Sparse TF-IDF index: inverted index + idf + per-doc L2 norms baked in."""
    chunks: list[Chunk]
    vocab: dict[str, int]
    idf: np.ndarray
    # term_id -> list of (doc_row, normalized_tfidf_weight)
    inverted: dict[int, list[tuple[int, float]]]
    doc_norms: np.ndarray  # raw L2 norms before normalization (for reference)

    @property
    def n_docs(self) -> int:
        return len(self.chunks)


def build_index(chunks: list[Chunk]) -> Index:
    """Build the inverted TF-IDF index."""
    docs_tokens = [ngrams(tokenize(indexable_text(c))) for c in chunks]
    N = len(docs_tokens)
    df: Counter[str] = Counter()
    for toks in docs_tokens:
        for term in set(toks):
            df[term] += 1

    vocab = {term: i for i, term in enumerate(sorted(df))}
    V = len(vocab)

    idf = np.zeros(V, dtype=np.float32)
    for term, col in vocab.items():
        idf[col] = math.log((1 + N) / (1 + df[term])) + 1.0

    # Build inverted index with L2-normalized weights per document.
    inverted: dict[int, list[tuple[int, float]]] = {}
    doc_norms = np.zeros(N, dtype=np.float32)
    for r, toks in enumerate(docs_tokens):
        counts = Counter(toks)
        weights = {}
        for term, cnt in counts.items():
            col = vocab[term]
            w = (1.0 + math.log(cnt)) * float(idf[col])
            weights[col] = w
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        doc_norms[r] = norm
        for col, w in weights.items():
            inverted.setdefault(col, []).append((r, w / norm))

    return Index(chunks=chunks, vocab=vocab, idf=idf, inverted=inverted,
                 doc_norms=doc_norms)


class Retriever:
    def __init__(self, index: Index, settings: Settings):
        self.index = index
        self.settings = settings

    @property
    def chunks(self) -> list[Chunk]:
        return self.index.chunks

    def _query_vector(self, text: str) -> dict[int, float]:
        """Return {term_id: normalized tfidf weight} for the query."""
        toks = ngrams(tokenize(text))
        counts = Counter(toks)
        weights = {}
        for term, cnt in counts.items():
            col = self.index.vocab.get(term)
            if col is not None:
                weights[col] = (1.0 + math.log(cnt)) * float(self.index.idf[col])
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return {}
        return {col: w / norm for col, w in weights.items()}

    def retrieve(self, question: str, top_k: int | None = None,
                 boost_named_doc: bool = True) -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, cosine_score) pairs, best first.

        Named-document boost: if the question names a specific document (e.g.
        "Under DPM 2025 Volume I, ..."), we retrieve a larger candidate pool and
        add `doc_match_bonus` to the score of chunks belonging to that document,
        then re-rank. This ensures the document the user explicitly asked about
        is represented in the context so the LLM can answer -- or correctly
        refuse -- from the *right* source, while still allowing other documents
        to surface for multi-document questions. Set `boost_named_doc=False` to
        get the raw global TF-IDF ranking (used by the evaluator as a
        retrieval-quality diagnostic).
        """
        k = top_k or self.settings.top_k
        if self.index.n_docs == 0:
            return []
        qv = self._query_vector(question)
        if not qv:
            return []  # no in-vocab terms -> unanswerable path

        scores: dict[int, float] = {}
        for col, qw in qv.items():
            postings = self.index.inverted.get(col)
            if not postings:
                continue
            for doc_row, dw in postings:
                scores[doc_row] = scores.get(doc_row, 0.0) + qw * dw

        if not scores:
            return []

        target_doc = parse_target_document(question) if boost_named_doc else None
        if target_doc:
            # Apply the named-document bonus to every scored chunk BEFORE ranking,
            # so chunks from the named doc (which may only match the title terms
            # and thus have a low raw score) are not truncated away.
            bonus = self.settings.doc_match_bonus
            boosted = [
                (r, s + (bonus if self.index.chunks[r].document == target_doc else 0.0))
                for r, s in scores.items()
            ]
            ranked = sorted(boosted, key=lambda kv: kv[1], reverse=True)[:k]
        else:
            k_eff = min(k, len(scores))
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k_eff]

        return [(self.index.chunks[r], float(s)) for r, s in ranked]


def save_index(index: Index, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "idf.npy", index.idf)
    with open(index_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(index.vocab, f, ensure_ascii=False)
    with open(index_dir / "inverted.json", "w", encoding="utf-8") as f:
        # keys must be str in json; convert int->str
        inv = {str(k): v for k, v in index.inverted.items()}
        json.dump(inv, f)
    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump([c.as_dict() for c in index.chunks], f, ensure_ascii=False)


def load_index(index_dir: Path, settings: Settings) -> Retriever:
    idf = np.load(index_dir / "idf.npy")
    with open(index_dir / "vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(index_dir / "inverted.json", encoding="utf-8") as f:
        inv_raw = json.load(f)
    inverted = {int(k): [tuple(p) for p in v] for k, v in inv_raw.items()}
    with open(index_dir / "chunks.json", encoding="utf-8") as f:
        raw = json.load(f)
    chunks = [Chunk(**r) for r in raw]
    idx = Index(chunks=chunks, vocab=vocab, idf=idf, inverted=inverted,
                doc_norms=np.ones(len(chunks), dtype=np.float32))
    return Retriever(idx, settings)
