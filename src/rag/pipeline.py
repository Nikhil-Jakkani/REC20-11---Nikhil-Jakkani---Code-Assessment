"""The RAG pipeline: retrieve -> generate, with unanswerable handling.

Unanswerable detection is a dual signal:
  (a) Retrieval confidence: if the best chunk's cosine score is below
      `min_score`, OR the query had no in-vocabulary terms, we treat retrieval
      as too weak to ground an answer.
  (b) LLM refusal: the generator emits a canonical "insufficient information"
      phrase when the context genuinely can't answer; we detect that string.

If EITHER signal fires we mark the answer as low-confidence/unanswerable, and
when (a) fires we skip the LLM call entirely (saves quota + avoids guessing).
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .corpus import Chunk
from .retriever import Retriever
from .generator import Generator, GenerationResult


@dataclass
class Answer:
    question: str
    answer: str
    cited_documents: list[str]
    retrieved: list[dict]
    is_unanswerable: bool
    low_confidence: bool
    top_score: float

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "cited_documents": self.cited_documents,
            "retrieved": self.retrieved,
            "is_unanswerable": self.is_unanswerable,
            "low_confidence": self.low_confidence,
            "top_score": self.top_score,
        }


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator | None,
                 settings: Settings):
        self.retriever = retriever
        self.generator = generator
        self.settings = settings

    def answer(self, question: str) -> Answer:
        retrieved = self.retriever.retrieve(question)
        top_score = retrieved[0][1] if retrieved else 0.0
        retrieved_meta = [
            {"chunk_id": c.chunk_id, "document": c.document,
             "section": c.section, "score": round(s, 4)}
            for c, s in retrieved
        ]

        # Unanswerable signal (a): retrieval too weak -> don't call the LLM.
        low_conf = top_score < self.settings.min_score or not retrieved
        if low_conf or self.generator is None:
            return Answer(
                question=question,
                answer=("The provided context does not contain enough "
                        "information to answer this question."),
                cited_documents=[],
                retrieved=retrieved_meta,
                is_unanswerable=True,
                low_confidence=True,
                top_score=top_score,
            )

        # Generate with the retrieved chunks only.
        chunks = [c for c, _ in retrieved]
        gen: GenerationResult = self.generator.generate(question, chunks)
        return Answer(
            question=question,
            answer=gen.text,
            cited_documents=gen.cited_documents,
            retrieved=retrieved_meta,
            is_unanswerable=gen.is_unanswerable,
            low_confidence=False,
            top_score=top_score,
        )
