"""
Vercel Python Serverless Function: GET /api/health
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Dict

CHUNKS_PATH = Path(__file__).resolve().parent / "chunks.json"


def _allowed_origin(req_origin: str) -> str:
    raw = os.environ.get("ALLOWED_ORIGINS", "*")
    allowed = [o.strip() for o in raw.split(",") if o.strip()]
    if not allowed or "*" in allowed:
        return "*"
    if req_origin in allowed:
        return req_origin
    return allowed[0]


def _chunk_count() -> int:
    try:
        data = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        return len(data) if isinstance(data, list) else 0
    except Exception:
        return 0


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self) -> None:
        count = _chunk_count()
        has_groq = bool(os.environ.get("GROQ_API_KEY", "").strip())
        has_smtp = bool(
            os.environ.get("SMTP_USER", "").strip()
            and os.environ.get("SMTP_PASSWORD", "").strip()
        )
        model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
        try:
            top_k = max(1, min(8, int(os.environ.get("TOP_K", "4"))))
        except ValueError:
            top_k = 4

        self._send_json(
            200,
            {
                "status": "ok" if (count > 0 and has_groq) else "degraded",
                "runtime": "vercel-python",
                "retrieval": "bm25",
                "vectorstore_ready": count > 0,
                "chunk_count": count,
                "groq_key_configured": has_groq,
                "smtp_configured": has_smtp,
                "model": model,
                "top_k": top_k,
                "error": None if count > 0 else "api/chunks.json missing or empty",
            },
        )
