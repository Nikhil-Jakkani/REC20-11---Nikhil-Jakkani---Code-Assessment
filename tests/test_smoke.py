"""Smoke tests (run with: python tests/test_smoke.py).

These exercise the non-LLM parts of the pipeline deterministically:
  - corpus loading
  - TF-IDF index build + retrieve
  - index save/load round-trip
  - unanswerable low-confidence path (no API key needed)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.config import Settings, CORPUS_CSV, INDEX_DIR
from src.rag.corpus import load_corpus, chunk_text
from src.rag.retriever import build_index, save_index, load_index, Retriever, Index
from src.rag.pipeline import RagPipeline


def test_chunk_text():
    out = chunk_text("a. b. c. " * 200, chunk_size=80, overlap=20)
    assert len(out) > 1
    assert all(len(c) <= 80 for c in out)
    print("ok chunk_text")


def test_corpus_loads():
    chunks = load_corpus(CORPUS_CSV)
    assert len(chunks) > 100
    assert chunks[0].text
    print(f"ok corpus_loads ({len(chunks)} chunks)")


def test_index_build_and_retrieve():
    chunks = load_corpus(CORPUS_CSV)
    index = build_index(chunks)
    assert index.n_docs == len(chunks)
    settings = Settings.load()
    r = Retriever(index, settings)
    res = r.retrieve("delegated financial powers procurement approval", top_k=5)
    assert len(res) == 5
    assert res[0][1] >= res[1][1]  # sorted descending
    print(f"ok retrieve (top score {res[0][1]:.4f} from {res[0][0].document})")


def test_index_roundtrip(tmp_path):
    chunks = load_corpus(CORPUS_CSV)[:50]
    index = build_index(chunks)
    save_index(index, tmp_path)
    settings = Settings.load()
    r = load_index(tmp_path, settings)
    assert len(r.chunks) == 50
    res = r.retrieve("procurement", top_k=3)
    assert len(res) == 3
    print("ok index_roundtrip")


def test_low_confidence_unanswerable():
    # Out-of-vocab / nonsensical query should yield no retrieval -> unanswerable
    # without ever calling the LLM.
    chunks = load_corpus(CORPUS_CSV)
    index = build_index(chunks)
    settings = Settings.load()
    r = Retriever(index, settings)
    pipe = RagPipeline(r, generator=None, settings=settings)
    ans = pipe.answer("zzzz qqqq nonsense gibberish 12345")
    assert ans.is_unanswerable
    assert ans.low_confidence
    print("ok low_confidence_unanswerable")


if __name__ == "__main__":
    import tempfile
    test_chunk_text()
    test_corpus_loads()
    test_index_build_and_retrieve()
    with tempfile.TemporaryDirectory() as d:
        test_index_roundtrip(Path(d))
    test_low_confidence_unanswerable()
    print("\nALL SMOKE TESTS PASSED")
