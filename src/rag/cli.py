"""Command-line interface.

Usage:
    python main.py ingest            # build the TF-IDF index from the corpus
    python main.py ask "question"    # answer a single question
    python main.py eval              # run evaluation over all questions
    python main.py eval --retrieval-only   # retrieval metrics only (no LLM)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Settings, CORPUS_CSV, QUESTIONS_CSV, INDEX_DIR, PREDICTIONS_CSV
from .corpus import load_corpus, iter_questions
from .retriever import build_index, save_index, load_index
from .generator import Generator
from .pipeline import RagPipeline
from .eval import evaluate, run_retrieval_only_eval


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if not CORPUS_CSV.exists():
        print(f"ERROR: corpus not found at {CORPUS_CSV}", file=sys.stderr)
        return 2
    print(f"Loading corpus from {CORPUS_CSV} ...")
    chunks = load_corpus(CORPUS_CSV)
    print(f"Loaded {len(chunks)} passages from {len({c.document for c in chunks})} documents.")
    print("Building TF-IDF index ...")
    index = build_index(chunks)
    n_postings = sum(len(v) for v in index.inverted.values())
    print(f"Vocab size: {len(index.vocab)} | postings: {n_postings} | docs: {index.n_docs}")
    save_index(index, INDEX_DIR)
    print(f"Index saved to {INDEX_DIR}")
    return 0


def _load_pipeline(settings: Settings, allow_generator: bool = True) -> RagPipeline:
    if not (INDEX_DIR / "inverted.json").exists():
        raise SystemExit(
            "Index not found. Run `python main.py ingest` first."
        )
    retriever = load_index(INDEX_DIR, settings)
    generator = None
    if allow_generator:
        try:
            generator = Generator(settings)
        except RuntimeError as e:
            print(f"WARNING: {e} (running in retrieval-only mode)", file=sys.stderr)
    return RagPipeline(retriever, generator, settings)


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.load()
    pipeline = _load_pipeline(settings)
    ans = pipeline.answer(args.question)
    print(f"\nQ: {args.question}\n")
    print(f"A: {ans.answer}\n")
    print(f"Unanswerable: {ans.is_unanswerable} | Low confidence: {ans.low_confidence} | Top score: {ans.top_score:.4f}")
    if ans.cited_documents:
        print(f"Cited: {', '.join(ans.cited_documents)}")
    print("\nRetrieved chunks:")
    for r in ans.retrieved:
        print(f"  [{r['score']:.4f}] {r['document']} :: {r['section'][:60]} ({r['chunk_id']})")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if args.retrieval_only:
        from .retriever import load_index
        retriever = load_index(INDEX_DIR, settings)
        report = run_retrieval_only_eval(retriever, QUESTIONS_CSV, settings)
    else:
        pipeline = _load_pipeline(settings)
        # opencode-go has no free-tier RPM cap; gemini free tier is ~10 RPM.
        sleep = 0.4 if settings.llm_provider == "opencode" else 6.5
        report = evaluate(pipeline, QUESTIONS_CSV, settings,
                          sleep_between=sleep, sample_n=args.sample)
    print("\n=== Evaluation ===")
    print(f"Questions:              {report.n_questions} (with target doc: {report.n_with_target_doc})")
    print(f"Global Recall@k:        {report.global_recall_at_k:.4f}")
    print(f"Global MRR:             {report.global_mrr:.4f}")
    print(f"Citation precision:     {report.citation_precision:.4f}")
    print(f"Citation coverage:      {report.citation_coverage:.4f}")
    print(f"Answer rate:            {report.answer_rate:.4f}")
    print(f"Unanswerable accuracy:  {report.unanswerable_accuracy:.4f}")
    print(f"\nFull per-question results written to {Path('eval_results.json').resolve()}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Produce a predictions.csv in the sample_submission format."""
    import csv
    settings = Settings.load()
    pipeline = _load_pipeline(settings)
    rows = []
    for row in iter_questions(QUESTIONS_CSV):
        ans = pipeline.answer(row["question"])
        first_doc = ans.cited_documents[0] if ans.cited_documents else (
            ans.retrieved[0]["document"] if ans.retrieved else "")
        first_section = ""
        if ans.retrieved:
            first_section = ans.retrieved[0]["section"]
        rows.append({
            "id": row["id"],
            "prediction": ans.answer,
            "pred_source": first_doc,
            "pred_section": first_section,
        })
    with open(PREDICTIONS_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prediction", "pred_source", "pred_section"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} predictions to {PREDICTIONS_CSV}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag", description="Plain-vanilla RAG over a procurement-policy corpus.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Build the TF-IDF index from metaData.csv.").set_defaults(func=cmd_ingest)
    a = sub.add_parser("ask", help="Answer a single question.")
    a.add_argument("question", help="The question to ask.")
    a.set_defaults(func=cmd_ask)
    e = sub.add_parser("eval", help="Evaluate retrieval + grounding over all questions.")
    e.add_argument("--retrieval-only", action="store_true", help="Skip the LLM; score retrieval only.")
    e.add_argument("--sample", type=int, default=0, help="Evaluate only N evenly-spaced questions (respects free-tier RPM). 0 = all.")
    e.set_defaults(func=cmd_eval)
    sub.add_parser("predict", help="Write predictions.csv for all test questions.").set_defaults(func=cmd_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
