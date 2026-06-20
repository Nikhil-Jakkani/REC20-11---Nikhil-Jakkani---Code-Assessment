"""Corpus loading and lightweight chunking.

The competition ships the corpus already chunked in metaData.csv
(chunk_id, document, section, text, topic). We treat each row as a passage and
keep its metadata for citation. Only 1 of the 7 source PDFs is actually present
in the Dataset/ folder, so re-chunking the PDFs is not generally possible;
however we include a `chunk_pdf` helper that demonstrates the standard
recursive character-splitter (800 chars, 150 overlap) for the one available PDF
and for any PDFs the user drops in later.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class Chunk:
    chunk_id: str
    document: str
    section: str
    text: str
    topic: str

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document": self.document,
            "section": self.section,
            "text": self.text,
            "topic": self.topic,
        }


def load_corpus(csv_path: Path) -> list[Chunk]:
    """Load the pre-chunked corpus from metaData.csv."""
    chunks: list[Chunk] = []
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    document=row["document"],
                    section=(row.get("section") or "").strip(),
                    text=text,
                    topic=(row.get("topic") or "").strip(),
                )
            )
    return chunks


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Recursive character splitter: cut on paragraph/line boundaries, then by
    length, with `overlap` chars of overlap between adjacent chunks.

    This is the canonical plain-vanilla chunker. It tries to break on natural
    boundaries (newlines, sentence ends) so chunks don't slice through words.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    # Sentence-ish boundaries, longest first preference.
    boundaries = re.compile(r"(?<=[\n.!?]) ")
    pieces = boundaries.split(text)
    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = (buf + " " + piece).strip() if buf else piece
        if len(candidate) <= chunk_size:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
        # If a single piece is longer than chunk_size, hard-split it.
        while len(piece) > chunk_size:
            chunks.append(piece[:chunk_size])
            piece = piece[chunk_size - overlap:]
        buf = piece
    if buf:
        chunks.append(buf)
    return chunks


def chunk_pdf(pdf_path: Path, chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Extract text from a PDF and split it into chunks.

    Uses PyMuPDF (fitz) if available, else pypdf, else pdfminer. Returns Chunk
    objects with synthetic ids. Used for the one available source PDF and any
    user-supplied PDFs.
    """
    text = _extract_pdf_text(pdf_path)
    pieces = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    stem = pdf_path.stem
    return [
        Chunk(
            chunk_id=f"{stem}_c{idx:04d}",
            document=pdf_path.name,
            section="",
            text=p,
            topic="",
        )
        for idx, p in enumerate(pieces)
    ]


def _extract_pdf_text(pdf_path: Path) -> str:
    for impl in ("fitz", "pypdf", "pdfminer.high_level"):
        try:
            if impl == "fitz":
                import fitz
                doc = fitz.open(str(pdf_path))
                return "\n".join(page.get_text() for page in doc)
            if impl == "pypdf":
                from pypdf import PdfReader
                reader = PdfReader(str(pdf_path))
                return "\n".join((page.extract_text() or "") for page in reader.pages)
            if impl == "pdfminer.high_level":
                from pdfminer.high_level import extract_text
                return extract_text(str(pdf_path))
        except Exception:
            continue
    raise RuntimeError(
        f"Could not extract text from {pdf_path}. Install pymupdf or pypdf."
    )


def iter_questions(csv_path: Path) -> Iterator[dict]:
    """Yield question rows from test.csv (id, question, contexts)."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            yield row
