"""
Vercel Python Serverless Function: POST /api/chat

Lightweight, zero-dependency RAG endpoint powering Julie on Telugu Chandra Sekhar's
portfolio. Loads the pre-indexed 81 chunks (PDF + portfolio HTML) from api/chunks.json,
retrieves top-k context with Okapi BM25, and calls Groq (openai/gpt-oss-120b) via HTTPS.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict, List, Optional

CHUNKS_PATH = Path(__file__).resolve().parent / "chunks.json"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "to",
    "in", "on", "at", "by", "with", "from", "as", "is", "am", "are", "was", "were",
    "be", "been", "being", "do", "does", "did", "have", "has", "had", "can", "could",
    "will", "would", "shall", "should", "may", "might", "this", "that", "these",
    "those", "it", "its", "he", "him", "his", "she", "her", "you", "your", "yours",
    "i", "me", "my", "mine", "we", "our", "they", "them", "their", "what", "which",
    "who", "whom", "whose", "where", "when", "why", "how", "about", "tell", "give",
    "know", "please", "also", "any", "some", "very", "just", "all",
}


def _stem(token: str) -> str:
    """Lightweight suffix normalization so plurals/gerunds match cleanly."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    return token


def _tokenize(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [_stem(t) for t in raw if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


SYNONYMS = {
    "technologie": ["skill", "stack", "tool", "framework", "language"],
    "technology": ["skill", "stack", "tool", "framework", "language"],
    "skill": ["technolog", "stack", "python", "tool"],
    "contact": ["email", "phone", "linkedin", "github", "leetcode", "reach"],
    "project": ["built", "platform", "assistant", "optimizer", "pipeline"],
    "experienc": ["intern", "internship", "eduqra", "elevate"],
    "experience": ["intern", "internship", "eduqra", "elevate"],
    "educat": ["college", "btech", "degree", "nri", "study"],
    "education": ["college", "btech", "degree", "nri", "study"],
    "chandu": ["chandra", "sekhar", "telugu"],
}


def _strip_markdown(text: str) -> str:
    """Ensure clean plain text inside chat bubbles even if the LLM emits stray markdown."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\w)\*([^\s*][^*]*?)\*(?!\w)", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = text.replace("`", "")
    return text.strip()


class BM25Index:
    """Compact pure-Python Okapi BM25 retriever cached across warm invocations."""

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()

        for chunk in chunks:
            tokens = _tokenize(chunk.get("text", ""))
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        self.n_docs = len(chunks)
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.chunks:
            return []
        base_tokens = _tokenize(query)
        if not base_tokens:
            return self.chunks[:top_k]

        expanded: Dict[str, float] = {t: 1.0 for t in base_tokens}
        for t in base_tokens:
            for syn in SYNONYMS.get(t, []):
                stem_syn = _stem(syn)
                if stem_syn not in expanded:
                    expanded[stem_syn] = 0.45

        scores = []
        for idx, tf in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term, weight in expanded.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += weight * idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((score, idx))

        scores.sort(key=lambda item: item[0], reverse=True)
        if not scores:
            return self.chunks[:top_k]
        return [self.chunks[idx] for _, idx in scores[:top_k]]


def _load_index() -> BM25Index:
    if not CHUNKS_PATH.is_file():
        return BM25Index([])
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    return BM25Index(chunks)


_INDEX = _load_index()


def _format_sources(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sources: List[Dict[str, Any]] = []
    seen = set()
    for doc in docs:
        meta = doc.get("meta") or {}
        source_type = str(meta.get("source_type") or "portfolio")
        label = str(
            meta.get("source_label")
            or ("Personal Profile PDF" if source_type == "pdf" else "Portfolio Website")
        )
        raw_page = meta.get("page")
        page = int(raw_page) + 1 if isinstance(raw_page, int) else None
        url = str(meta.get("url")) if meta.get("url") else None

        key = (label, source_type, page, url)
        if key in seen:
            continue
        seen.add(key)

        snippet = " ".join((doc.get("text") or "").split())
        if len(snippet) > 140:
            snippet = snippet[:137].rstrip() + "..."
        sources.append(
            {
                "label": label,
                "type": source_type,
                "page": page,
                "url": url,
                "excerpt": snippet,
            }
        )
    return sources


def _build_prompt(
    question: str,
    context: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> str:
    history_block = ""
    if isinstance(history, list) and history:
        recent = history[-4:]
        lines = []
        for item in recent:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = str(item.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                speaker = "Visitor" if role == "user" else "Julie"
                lines.append(f"{speaker}: {content[:500]}")
        if lines:
            history_block = "Recent Conversation:\n" + "\n".join(lines) + "\n\n"

    return (
        "You are Julie, the friendly AI assistant for Telugu Chandra Sekhar (Chandu) on his portfolio.\n"
        "Use ONLY the context below to answer the visitor's question clearly and concisely.\n"
        "If the context does not contain the answer, politely say you don't have that detail "
        "and invite them to reach out at teluguchandrasekhar04@gmail.com.\n"
        "Keep responses friendly, factual, and easy to read in a compact chat window.\n"
        "Write in clean plain text (do not use markdown symbols like **, *, or #).\n\n"
        f"Context:\n{context}\n\n"
        f"{history_block}"
        f"Question: {question}\n"
        "Answer:"
    )


def _call_groq(prompt: str, api_key: str, model: str, temperature: float) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        GROQ_API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "JuliePortfolioRAG/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Groq returned no completion choices.")
    content = (choices[0].get("message") or {}).get("content") or ""
    return str(content).strip()


def _allowed_origin(req_origin: str) -> str:
    raw = os.environ.get("ALLOWED_ORIGINS", "*")
    allowed = [o.strip() for o in raw.split(",") if o.strip()]
    if not allowed or "*" in allowed:
        return "*"
    if req_origin in allowed:
        return req_origin
    return allowed[0]


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        raw_body = self.rfile.read(min(length, 32768)) if length > 0 else b""
        try:
            payload = json.loads(raw_body.decode("utf-8") or "{}")
        except Exception:
            self._send_json(400, {"detail": "Invalid JSON body."})
            return

        question = str(payload.get("question") or "").strip()
        if not question:
            self._send_json(400, {"detail": "Question cannot be empty."})
            return
        if len(question) > 1000:
            self._send_json(400, {"detail": "Question is too long (max 1000 characters)."})
            return

        if not _INDEX.chunks:
            self._send_json(503, {"detail": "Knowledge base (api/chunks.json) is missing or empty."})
            return

        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            self._send_json(503, {"detail": "GROQ_API_KEY is not configured on the server."})
            return

        model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
        try:
            temperature = float(os.environ.get("GROQ_TEMPERATURE", "0"))
        except ValueError:
            temperature = 0.0
        try:
            top_k = max(1, min(8, int(os.environ.get("TOP_K", "4"))))
        except ValueError:
            top_k = 4

        retrieved = _INDEX.search(question, top_k=top_k)
        context = "\n\n".join(doc.get("text", "") for doc in retrieved if doc.get("text"))
        if not context.strip():
            self._send_json(
                200,
                {
                    "answer": "I couldn't find relevant details for that in Chandra's portfolio documents.",
                    "sources": [],
                    "model": model,
                },
            )
            return

        prompt = _build_prompt(question=question, context=context, history=payload.get("history"))
        try:
            answer = _strip_markdown(
                _call_groq(prompt=prompt, api_key=api_key, model=model, temperature=temperature)
            )
        except urllib.error.HTTPError as exc:
            self._send_json(502, {"detail": f"Groq API error (HTTP {exc.code}). Check GROQ_API_KEY and model."})
            return
        except Exception:
            self._send_json(500, {"detail": "Failed to generate a response from Julie."})
            return

        self._send_json(
            200,
            {
                "answer": answer,
                "sources": _format_sources(retrieved),
                "model": model,
            },
        )
