"""Configuration: paths, env vars, and tunable defaults.

All values can be overridden via environment variables (loaded from a .env file
if present) so the system is runnable without editing code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    _env = ROOT / ".env"
    if _env.exists():
        for _line in _env.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip())

DATA_DIR = ROOT / "defence-rag-procurement-policy-reasoning-challenge"
CORPUS_CSV = DATA_DIR / "metaData.csv"
QUESTIONS_CSV = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION = DATA_DIR / "sample_submission.csv"

INDEX_DIR = ROOT / "index"
INDEX_MATRIX = INDEX_DIR / "tfidf_matrix.npz"
INDEX_VOCAB = INDEX_DIR / "vocab.json"
INDEX_IDF = INDEX_DIR / "idf.npy"
INDEX_CHUNKS = INDEX_DIR / "chunks.json"

PREDICTIONS_CSV = ROOT / "predictions.csv"
EVAL_RESULTS = ROOT / "eval_results.json"


@dataclass(frozen=True)
class Settings:
    llm_provider: str          # "gemini" or "opencode"
    gemini_api_key: str
    gemini_model: str
    opencode_api_key: str
    opencode_base_url: str
    opencode_model: str
    top_k: int
    min_score: float
    doc_match_bonus: float

    @classmethod
    def load(cls) -> "Settings":
        return cls(
            llm_provider=os.environ.get("LLM_PROVIDER", "opencode").lower(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite"),
            opencode_api_key=os.environ.get("OPENCODE_API_KEY", ""),
            opencode_base_url=os.environ.get(
                "OPENCODE_BASE_URL", "https://opencode.ai/zen/go/v1"),
            opencode_model=os.environ.get("OPENCODE_MODEL", "glm-5.2"),
            top_k=int(os.environ.get("RAG_TOP_K", "5")),
            min_score=float(os.environ.get("RAG_MIN_SCORE", "0.05")),
            doc_match_bonus=float(os.environ.get("RAG_DOC_MATCH_BONUS", "0.25")),
        )

    @property
    def has_llm_key(self) -> bool:
        if self.llm_provider == "opencode":
            return bool(self.opencode_api_key)
        return bool(self.gemini_api_key)


# Canonical mapping from human-readable document names (as they appear in the
# questions, e.g. "DPM 2025 Volume I") to the filenames used in metaData.csv.
# This is the ground-truth oracle used by the retrieval-evaluation metric and
# also lets the generator cite sources consistently.
DOC_NAME_ALIASES = {
    "dpm 2025 volume i": "DPM-2025-VOLUME-I.pdf",
    "dpm 2025 volume ii": "DPM-2025-VOLUME-II.pdf",
    "dfpds booklet 2024": "Delegation_of_Financial_Powers_Rules_2024_Booklet.pdf",
    "delegation of financial powers rules 2024": "Delegation_of_Financial_Powers_Rules_2024_Booklet.pdf",
    "navy regulations part i": "RegsNavyI.pdf",
    "navy regulations part ii": "RegsNavyII.pdf",
    "navy regulations part iii": "RegsNavyIII.pdf",
    "navy regulations part iv": "RegsNavyIV.pdf",
}

# Reverse map: filename -> human-readable title. Prepended to a chunk's indexed
# text so a query that names a document (e.g. "Under DPM 2025 Volume I, ...")
# retrieves chunks from that document even when the title phrase does not appear
# in the chunk body. The original body text is still what we show the LLM.
FILENAME_TO_TITLE = {
    "DPM-2025-VOLUME-I.pdf": "DPM 2025 Volume I Defence Procurement Manual",
    "DPM-2025-VOLUME-II.pdf": "DPM 2025 Volume II Defence Procurement Manual",
    "Delegation_of_Financial_Powers_Rules_2024_Booklet.pdf": "DFPDS Booklet 2024 Delegation of Financial Powers Rules",
    "RegsNavyI.pdf": "Navy Regulations Part I",
    "RegsNavyII.pdf": "Navy Regulations Part II",
    "RegsNavyIII.pdf": "Navy Regulations Part III",
    "RegsNavyIV.pdf": "Navy Regulations Part IV",
}

# Phrase the generator emits when the corpus cannot answer. Kept stable so the
# pipeline can detect it programmatically.
UNANSWERABLE_PHRASES = (
    "the provided context does not contain",
    "not enough information",
    "insufficient information",
    "cannot answer",
    "the corpus does not contain",
    "no relevant information",
)


def parse_target_document(question: str) -> str | None:
    """Find the canonical corpus filename the question is about, if any.

    Shared by the retriever (named-document boost) and the evaluator
    (ground-truth oracle). Kept here to avoid a retriever<->eval import cycle.
    """
    q = question.lower()
    # Match the longest alias first so "navy regulations part ii" wins over a
    # shorter substring if aliases ever overlap.
    for alias in sorted(DOC_NAME_ALIASES, key=len, reverse=True):
        if alias in q:
            return DOC_NAME_ALIASES[alias]
    return None
