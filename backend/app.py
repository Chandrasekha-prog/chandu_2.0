"""
FastAPI Backend for Telugu Chandra Sekhar's Portfolio RAG Assistant.

Wraps the user's LangChain + Chroma + HuggingFace (all-MiniLM-L6-v2) + Groq RAG pipeline
behind REST endpoints with CORS, startup caching, source citations, and graceful errors.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import logging
import os
import re
import smtplib
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("portfolio-rag.api")

CHROMA_DIR = os.environ.get("CHROMA_DIR", str(BACKEND_DIR / "chroma"))
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "portfolio_rag")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
TOP_K = int(os.environ.get("TOP_K", "4"))
TEMPERATURE = float(os.environ.get("GROQ_TEMPERATURE", "0"))
ALLOWED_ORIGINS_RAW = os.environ.get("ALLOWED_ORIGINS", "*")
ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS_RAW.split(",") if o.strip()]
AUTO_INGEST = os.environ.get("AUTO_INGEST", "true").lower() in ("1", "true", "yes")
PORTFOLIO_HTML_PATH = PROJECT_ROOT / "index.html"
CONTACT_TO_EMAIL = os.environ.get("CONTACT_TO_EMAIL", "teluguchandrasekhar04@gmail.com")
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "").strip()
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "").strip()
MESSAGES_FILE = BACKEND_DIR / "data" / "messages.jsonl"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class HistoryItem(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: Optional[List[HistoryItem]] = Field(default=None, max_length=8)


class SourceItem(BaseModel):
    label: str
    type: str
    page: Optional[int] = None
    url: Optional[str] = None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    model: str


class RAGService:
    """Caches embeddings, Chroma vectorstore, retriever, and Groq LLM client."""

    def __init__(self) -> None:
        self.embeddings = None
        self.vectorstore = None
        self.retriever = None
        self.llm = None
        self.chunk_count: int = 0
        self.init_error: Optional[str] = None

    @property
    def has_api_key(self) -> bool:
        return bool(os.environ.get("GROQ_API_KEY", "").strip())

    @property
    def is_ready(self) -> bool:
        return self.retriever is not None and self.chunk_count > 0

    def initialize(self) -> None:
        """Load Chroma DB and embedding model once on startup."""
        try:
            chroma_path = Path(CHROMA_DIR)
            if (not chroma_path.exists() or not any(chroma_path.iterdir())) and AUTO_INGEST:
                logger.info("Chroma store missing or empty — running initial ingestion...")
                from ingest import build_vectorstore

                local_html = str(PORTFOLIO_HTML_PATH) if PORTFOLIO_HTML_PATH.is_file() else ""
                build_vectorstore(
                    chroma_dir=CHROMA_DIR,
                    local_html=local_html,
                    collection_name=CHROMA_COLLECTION,
                    embedding_model=EMBEDDING_MODEL,
                )

            if not chroma_path.exists() or not any(chroma_path.iterdir()):
                self.init_error = "Vector store is not built yet. Run `python backend/ingest.py`."
                logger.warning(self.init_error)
                return

            from langchain_chroma import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings

            logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
            self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
            self.vectorstore = Chroma(
                persist_directory=str(chroma_path),
                embedding_function=self.embeddings,
                collection_name=CHROMA_COLLECTION,
            )
            try:
                self.chunk_count = self.vectorstore._collection.count()
            except Exception:
                self.chunk_count = 0

            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": TOP_K})
            self.init_error = None
            logger.info("RAG retriever ready (%d chunks, top_k=%d).", self.chunk_count, TOP_K)
        except Exception as exc:
            self.init_error = f"Failed to initialize RAG store: {exc}"
            logger.exception("RAG initialization error")

    def get_llm(self):
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="GROQ_API_KEY is not configured on the backend server.",
            )
        if self.llm is None:
            from langchain_groq import ChatGroq

            self.llm = ChatGroq(
                model=GROQ_MODEL,
                api_key=api_key,
                temperature=TEMPERATURE,
            )
        return self.llm

    def _format_sources(self, docs: List[Any]) -> List[SourceItem]:
        sources: List[SourceItem] = []
        seen = set()
        for doc in docs:
            meta = doc.metadata or {}
            source_type = str(meta.get("source_type") or "portfolio")
            label = str(meta.get("source_label") or ("Personal Profile PDF" if source_type == "pdf" else "Portfolio Website"))
            raw_page = meta.get("page")
            page = int(raw_page) + 1 if isinstance(raw_page, int) else None
            url = str(meta.get("url")) if meta.get("url") else None

            key = (label, source_type, page, url)
            if key in seen:
                continue
            seen.add(key)

            snippet = " ".join((doc.page_content or "").split())
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."

            sources.append(
                SourceItem(
                    label=label,
                    type=source_type,
                    page=page,
                    url=url,
                    excerpt=snippet,
                )
            )
        return sources

    def _build_prompt(
        self,
        question: str,
        context: str,
        history: Optional[List[HistoryItem]] = None,
    ) -> str:
        history_block = ""
        if history:
            recent = history[-4:]
            formatted = [
                f"{'Visitor' if item.role == 'user' else 'Assistant'}: {item.content.strip()}"
                for item in recent
            ]
            history_block = "Recent Conversation:\n" + "\n".join(formatted) + "\n\n"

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

    def answer(
        self,
        question: str,
        history: Optional[List[HistoryItem]] = None,
    ) -> ChatResponse:
        if not self.is_ready:
            raise HTTPException(
                status_code=503,
                detail=self.init_error or "Knowledge base is not initialized yet.",
            )

        llm = self.get_llm()
        retrieved_docs = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in retrieved_docs if doc.page_content)

        if not context.strip():
            return ChatResponse(
                answer=(
                    "I couldn't find relevant details for that in Chandra's portfolio documents. "
                    "Feel free to ask about his skills, projects, internships, education, or contact details!"
                ),
                sources=[],
                model=GROQ_MODEL,
            )

        prompt = self._build_prompt(question=question, context=context, history=history)
        response = llm.invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)

        return ChatResponse(
            answer=content.strip(),
            sources=self._format_sources(retrieved_docs),
            model=GROQ_MODEL,
        )


rag_service = RAGService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    rag_service.initialize()
    yield


app = FastAPI(
    title="Telugu Chandra Sekhar — Portfolio RAG API",
    version="1.0.0",
    description="Retrieval-Augmented Generation API powering the Portfolio Assistant chat widget.",
    lifespan=lifespan,
)

allow_credentials = "*" not in ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS else ["*"],
    allow_credentials=allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok" if (rag_service.is_ready and rag_service.has_api_key) else "degraded",
        "vectorstore_ready": rag_service.is_ready,
        "chunk_count": rag_service.chunk_count,
        "groq_key_configured": rag_service.has_api_key,
        "smtp_configured": bool(SMTP_USER and SMTP_PASSWORD),
        "model": GROQ_MODEL,
        "top_k": TOP_K,
        "error": rag_service.init_error,
    }


class ContactRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=200)
    message: str = Field(..., min_length=1, max_length=4000)


def _send_contact_email(name: str, sender_email: str, body_text: str) -> None:
    msg = EmailMessage()
    msg["Subject"] = f"Portfolio message from {name}"
    msg["From"] = SMTP_USER
    msg["To"] = CONTACT_TO_EMAIL
    msg["Reply-To"] = sender_email
    msg.set_content(f"From: {name} <{sender_email}>\n\n{body_text}")

    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=15) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.send_message(msg)


@app.post("/api/contact")
def contact(payload: ContactRequest) -> Dict[str, Any]:
    name = payload.name.strip()
    sender_email = payload.email.strip()
    message = payload.message.strip()

    if not name or not message or not EMAIL_PATTERN.match(sender_email):
        raise HTTPException(status_code=400, detail="Please enter a valid name, email address, and message.")

    subject = quote(f"Portfolio enquiry from {name}")
    body = quote(f"From: {name} ({sender_email})\n\n{message}")
    mailto_url = f"mailto:{CONTACT_TO_EMAIL}?subject={subject}&body={body}"

    email_sent = False
    smtp_error: Optional[str] = None
    if SMTP_USER and SMTP_PASSWORD:
        try:
            _send_contact_email(name, sender_email, message)
            email_sent = True
        except Exception as exc:
            logger.exception("SMTP email delivery failed")
            smtp_error = str(exc)

    MESSAGES_FILE.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "email": sender_email,
        "message": message,
        "email_sent": email_sent,
    }
    with MESSAGES_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    if email_sent:
        return {
            "ok": True,
            "email_sent": True,
            "saved": True,
            "mailto_url": mailto_url,
            "message": f"Thanks {name}! Your message has been sent to {CONTACT_TO_EMAIL}.",
        }

    detail = (
        f"Thanks {name}! Your message has been saved. "
        + (
            "Email delivery failed right now — you can also click 'Open in Email App' below."
            if smtp_error
            else f"Direct email delivery will activate once SMTP credentials are added to backend/.env — you can also send via your email app below to {CONTACT_TO_EMAIL}."
        )
    )
    return {
        "ok": True,
        "email_sent": False,
        "saved": True,
        "mailto_url": mailto_url,
        "message": detail,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return rag_service.answer(question=question, history=payload.history)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error while answering chat query")
        raise HTTPException(
            status_code=500,
            detail="Failed to generate a response from Julie.",
        ) from exc


@app.get("/", include_in_schema=False)
def serve_portfolio():
    """Serve the integrated portfolio HTML when running locally."""
    if PORTFOLIO_HTML_PATH.is_file():
        return FileResponse(PORTFOLIO_HTML_PATH)
    return {
        "message": "Portfolio RAG API is running.",
        "health": "/api/health",
        "chat": "POST /api/chat",
        "contact": "POST /api/contact",
    }
