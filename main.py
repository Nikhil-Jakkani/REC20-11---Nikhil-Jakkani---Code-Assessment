"""Entry point for the plain-vanilla RAG pipeline.

Examples:
    python main.py ingest
    python main.py ask "Under DPM 2025 Volume I, what authority level handles procurement approval?"
    python main.py eval
    python main.py eval --retrieval-only
    python main.py predict
"""
from __future__ import annotations

import sys

sys.path.insert(0, ".")

from src.rag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
