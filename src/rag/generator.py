"""Generator: produces grounded answers from retrieved chunks.

Two backends, picked by `LLM_PROVIDER`:
  * "opencode" (default): OpenAI-compatible endpoint (opencode-go / glm-5.2).
    Strong reasoning model, no free-tier 10-RPM cap -> good for batch eval.
  * "gemini": native Google generativelanguage REST (gemini-2.5-flash-lite).

Both use the SAME strict prompt (below) so grounding + citation + unanswerable
behaviour is identical regardless of backend. No SDK dependencies: we hit the
HTTP endpoints directly with stdlib urllib.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .corpus import Chunk
from .config import Settings, UNANSWERABLE_PHRASES

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant over a corpus of Indian "
    "defence procurement and financial-policy documents. You must follow these "
    "rules exactly:\n"
    "1. Answer using ONLY the information present in the provided context "
    "passages. Do not use outside knowledge.\n"
    "2. If the context does not contain enough information to answer, respond "
    "with exactly: 'The provided context does not contain enough information to "
    "answer this question.' and nothing else.\n"
    "3. Keep the answer concise (2-5 sentences) and directly responsive.\n"
    "4. After the answer, list the sources you used on a new line as "
    "'Sources: [document, section]; [document, section]; ...'. Use the document "
    "filename and section header exactly as given in the context.\n"
    "5. Do not invent clause numbers, thresholds, or facts not stated in the "
    "context."
)


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(
            f"[Context {i}] document={c.document} | section={c.section or 'n/a'}\n"
            f"{c.text}"
        )
    context = "\n\n".join(parts)
    return (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer the question using only the context above. If the context is "
        f"insufficient, say so using the exact phrase from the instructions. "
        f"End with a 'Sources:' line."
    )


@dataclass
class GenerationResult:
    text: str
    cited_documents: list[str]
    is_unanswerable: bool
    raw: dict


def _extract_cited_documents(text: str) -> list[str]:
    """Parse the 'Sources:' line for document filenames, deduped, in order."""
    lower = text.lower()
    marker = lower.find("sources:")
    if marker == -1:
        return []
    src_line = text[marker + len("sources:"):].strip()
    docs: list[str] = []
    for piece in re.findall(r"\[([^\]]+)\]", src_line):
        first = piece.split(",")[0].strip()
        if first and first.lower() not in ("n/a", "na", ""):
            docs.append(first)
    if not docs:
        for m in re.findall(r"[\w\-.]+\.pdf", src_line, re.IGNORECASE):
            if m not in docs:
                docs.append(m)
    seen = set()
    uniq = []
    for d in docs:
        if d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
    return uniq


def is_unanswerable(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in UNANSWERABLE_PHRASES)


class Generator:
    """Backend-agnostic generator. Builds the prompt, dispatches to one client."""

    def __init__(self, settings: Settings):
        self.settings = settings
        if settings.llm_provider == "opencode":
            if not settings.opencode_api_key:
                raise RuntimeError(
                    "OPENCODE_API_KEY is not set. Put it in .env or an env var. "
                    "See .env.example (or set LLM_PROVIDER=gemini).")
            self._call = self._call_opencode
        else:
            if not settings.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Put it in .env or an env var. "
                    "See .env.example (or set LLM_PROVIDER=opencode).")
            self._call = self._call_gemini

    def generate(self, question: str, chunks: list[Chunk]) -> GenerationResult:
        user_prompt = build_user_prompt(question, chunks)
        text = self._call(user_prompt)
        return GenerationResult(
            text=text,
            cited_documents=_extract_cited_documents(text),
            is_unanswerable=is_unanswerable(text),
            raw={"provider": self.settings.llm_provider},
        )

    # ---- OpenAI-compatible (opencode-go / glm-5.2) ----
    def _call_opencode(self, user_prompt: str) -> str:
        url = self.settings.opencode_base_url.rstrip("/") + "/chat/completions"
        body = json.dumps({
            "model": self.settings.opencode_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
        }).encode("utf-8")
        last_err = None
        for attempt in range(5):
            req = urllib.request.Request(url, data=body, headers={
                "Authorization": f"Bearer {self.settings.opencode_api_key}",
                "Content-Type": "application/json",
                "User-Agent": "rag-pipeline/1.0",
            })
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                last_err = e
                detail = e.read().decode("utf-8", "ignore")
                if e.code in (429, 500, 502, 503):
                    wait = _parse_retry_seconds(detail, fallback=2 ** attempt)
                    time.sleep(min(max(wait, 1.5), 30.0))
                    continue
                raise RuntimeError(f"opencode API error {e.code}: {detail[:400]}") from e
            except urllib.error.URLError as e:
                last_err = e
                time.sleep(2 ** attempt)
                continue
        raise RuntimeError(f"opencode API failed after retries: {last_err}")

    # ---- Gemini native REST ----
    def _call_gemini(self, user_prompt: str) -> str:
        url = f"{_GEMINI_BASE}/{self.settings.gemini_model}:generateContent"
        body = json.dumps({
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "generationConfig": {
                "maxOutputTokens": 512,
                "temperature": 0.0,
                "topP": 0.95,
            },
        }).encode("utf-8")
        params = f"?key={self.settings.gemini_api_key}"
        last_err = None
        for attempt in range(6):
            req = urllib.request.Request(
                url + params, data=body,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return _extract_gemini_text(data)
            except urllib.error.HTTPError as e:
                last_err = e
                detail = e.read().decode("utf-8", "ignore")
                if e.code == 429:
                    wait = _parse_retry_seconds(detail, fallback=2 ** attempt)
                    time.sleep(min(max(wait, 2.0), 65.0))
                    continue
                if e.code in (500, 503):
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"Gemini API error {e.code}: {detail[:400]}") from e
            except urllib.error.URLError as e:
                last_err = e
                time.sleep(2 ** attempt)
                continue
        raise RuntimeError(f"Gemini API failed after retries: {last_err}")


def _extract_gemini_text(data: dict) -> str:
    cands = data.get("candidates") or []
    if not cands:
        return "The provided context does not contain enough information to answer this question."
    parts = cands[0].get("content", {}).get("parts", []) or []
    return "".join(p.get("text", "") for p in parts).strip()


def _parse_retry_seconds(detail: str, fallback: float) -> float:
    m = re.search(r"retry in ([\d.]+)s", detail, re.IGNORECASE)
    return float(m.group(1)) if m else fallback
