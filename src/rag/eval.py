"""Evaluation.

Metrics:

1. Retrieval quality (implemented, automatic over all 140 questions):
   - Source-Document Recall@k: each test question names a specific document
     (e.g. "Under DPM 2025 Volume I, ..."). We parse that document name, map it
     to the canonical filename via DOC_NAME_ALIASES, and check whether any of
     the top-k retrieved chunks belongs to that document. This is a strong
     automatic proxy because a correct retrieval MUST surface chunks from the
     document the question is explicitly about.
   - MRR (Mean Reciprocal Rank) by document: 1/rank of the first chunk from the
     correct document, averaged. Penalises systems that retrieve the right doc
     only at position k.

   Justification: the questions embed their target document, giving us a free
   oracle without manual labelling of which chunk is "the" answer.

2. Grounding / citation correctness (implemented):
   - Citation Precision: of the answers that cite a document, the fraction where
     a cited document matches the question's target document. Measures whether
     the LLM's citations are grounded in the right source.

3. Unanswerable handling (implemented, on a synthetic out-of-scope set):
   - Refusal accuracy: fraction of out-of-scope questions correctly flagged as
     unanswerable. test.csv has no unanswerables, so we add a few obvious ones
     (questions about unrelated topics / nonexistent documents).

NOT implemented (noted in README as future work):
   - Answer faithfulness/relevance via LLM-as-judge (RAGAS-style): needs a gold
     answer set; test.csv only has generic boilerplate contexts, not gold answers.
   - Exact-match / F1 against gold answers: same reason.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings, EVAL_RESULTS, parse_target_document
from .corpus import iter_questions
from .pipeline import RagPipeline
from .retriever import Retriever


_SYNTHETIC_UNANSWERABLES = [
    "What is the recipe for chicken biryani?",
    "How much does a SpaceX Falcon 9 launch cost?",
    "What is the capital of Brazil?",
    "According to the Mars Colonisation Act 2042, who approves interplanetary procurement?",
    "List the top 10 Bollywood movies of 2023.",
]


@dataclass
class EvalReport:
    n_questions: int = 0
    n_with_target_doc: int = 0
    # Raw global TF-IDF retrieval (no named-doc boost): does the right doc come back?
    global_recall_at_k: float = 0.0
    global_mrr: float = 0.0
    # Pipeline behavior
    citation_precision: float = 0.0
    citation_coverage: float = 0.0
    answer_rate: float = 0.0
    unanswerable_accuracy: float = 0.0
    per_question: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "n_questions": self.n_questions,
            "n_with_target_doc": self.n_with_target_doc,
            "global_recall_at_k": round(self.global_recall_at_k, 4),
            "global_mrr": round(self.global_mrr, 4),
            "citation_precision": round(self.citation_precision, 4),
            "citation_coverage": round(self.citation_coverage, 4),
            "answer_rate": round(self.answer_rate, 4),
            "unanswerable_accuracy": round(self.unanswerable_accuracy, 4),
            "per_question": self.per_question,
        }


def evaluate(pipeline: RagPipeline, questions_csv: Path,
             settings: Settings, sleep_between: float = 6.5,
             sample_n: int = 0) -> EvalReport:
    """Run the pipeline over questions and compute metrics.

    Retrieval quality is measured in the *global* (no-boost) setting so the
    metric reflects raw TF-IDF quality, not the boost. The pipeline itself uses
    the boost; citation precision then measures whether the boosted, LLM-cited
    source matches the question's target document.

    `sample_n>0` evaluates only that many evenly-spaced questions (handy for
    respecting Gemini's ~10 RPM free-tier quota). Retrieval metrics are still
    reported over the sampled set; for the full-140 retrieval metric run
    `python main.py eval --retrieval-only`.
    """
    report = EvalReport()
    targets_with_doc = 0
    global_recall_hits = 0
    global_mrr_sum = 0.0
    cited_count = 0
    cited_correct = 0
    answered = 0

    rows = list(iter_questions(questions_csv))
    if sample_n and sample_n < len(rows):
        step = len(rows) / sample_n
        rows = [rows[int(i * step)] for i in range(sample_n)]

    for row in rows:
        qid = row["id"]
        question = row["question"]
        ans = pipeline.answer(question)
        target_doc = parse_target_document(question)

        # Global (no-boost) retrieval diagnostic for retrieval quality.
        global_retrieved = pipeline.retriever.retrieve(
            question, top_k=settings.top_k, boost_named_doc=False)
        global_docs = [c.document for c, _ in global_retrieved]

        if target_doc:
            targets_with_doc += 1
            report.n_with_target_doc += 1
            if target_doc in global_docs:
                global_recall_hits += 1
                rank = global_docs.index(target_doc) + 1
                global_mrr_sum += 1.0 / rank

        if not ans.is_unanswerable:
            answered += 1
        if ans.cited_documents:
            cited_count += 1
            cited_lower = [d.lower() for d in ans.cited_documents]
            if target_doc and target_doc.lower() in cited_lower:
                cited_correct += 1

        report.per_question.append({
            "id": qid,
            "question": question,
            "target_doc": target_doc,
            "answer": ans.answer,
            "cited_documents": ans.cited_documents,
            "pipeline_retrieved_docs": [r["document"] for r in ans.retrieved],
            "global_retrieved_docs": global_docs,
            "top_score": ans.top_score,
            "is_unanswerable": ans.is_unanswerable,
        })
        report.n_questions += 1
        time.sleep(sleep_between)

    if targets_with_doc:
        report.global_recall_at_k = global_recall_hits / targets_with_doc
        report.global_mrr = global_mrr_sum / targets_with_doc
    if cited_count:
        report.citation_precision = cited_correct / cited_count
    report.citation_coverage = cited_count / max(report.n_questions, 1)
    report.answer_rate = answered / max(report.n_questions, 1)

    # Unanswerable handling on synthetic set.
    if pipeline.generator is not None:
        refused = 0
        for q in _SYNTHETIC_UNANSWERABLES:
            ans = pipeline.answer(q)
            if ans.is_unanswerable:
                refused += 1
            time.sleep(sleep_between)
        report.unanswerable_accuracy = refused / len(_SYNTHETIC_UNANSWERABLES)

    _save(report)
    return report


def _save(report: EvalReport) -> None:
    with open(EVAL_RESULTS, "w", encoding="utf-8") as f:
        json.dump(report.as_dict(), f, ensure_ascii=False, indent=2)


def run_retrieval_only_eval(retriever: Retriever, questions_csv: Path,
                            settings: Settings) -> EvalReport:
    """Lightweight eval that only scores retrieval (no LLM calls).

    Reports global (no-boost) Recall@k and MRR by target document. Useful when
    no API key is available, or for fast iteration on retrieval.
    """
    report = EvalReport()
    targets_with_doc = 0
    recall_hits = 0
    mrr_sum = 0.0
    for row in iter_questions(questions_csv):
        question = row["question"]
        retrieved = retriever.retrieve(question, top_k=settings.top_k,
                                       boost_named_doc=False)
        target_doc = parse_target_document(question)
        retrieved_docs = [c.document for c, _ in retrieved]
        top_score = retrieved[0][1] if retrieved else 0.0
        if target_doc:
            targets_with_doc += 1
            if target_doc in retrieved_docs:
                recall_hits += 1
                rank = retrieved_docs.index(target_doc) + 1
                mrr_sum += 1.0 / rank
        report.per_question.append({
            "id": row["id"],
            "question": question,
            "target_doc": target_doc,
            "global_retrieved_docs": retrieved_docs[:5],
            "top_score": round(top_score, 4),
        })
        report.n_questions += 1
    if targets_with_doc:
        report.global_recall_at_k = recall_hits / targets_with_doc
        report.global_mrr = mrr_sum / targets_with_doc
    report.n_with_target_doc = targets_with_doc
    _save(report)
    return report
