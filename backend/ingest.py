"""
RAG Knowledge Base Ingestion Script for Telugu Chandra Sekhar's Portfolio.

Refactored from the original Colab notebook script:
- Loads PDF (optional/configurable via PDF_PATH) using PyPDFLoader
- Loads portfolio website (WEB_URL or LOCAL_HTML_PATH) using DoclingLoader
  with a lightweight BeautifulSoup fallback that strips base64 images/scripts
- Splits with RecursiveCharacterTextSplitter (chunk_size=500, chunk_overlap=100)
- Embeds with HuggingFaceEmbeddings ("all-MiniLM-L6-v2")
- Persists to Chroma vector store (CHROMA_DIR)

Usage:
    python backend/ingest.py
    python backend/ingest.py --rebuild
    python backend/ingest.py --pdf ./data/the_person_behind_the_conversations_final.pdf --html ./index.html
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
from pathlib import Path
from typing import List

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args, **_kwargs):
        return False

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("portfolio-rag.ingest")

DEFAULT_BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = os.environ.get(
    "PDF_PATH",
    str(DEFAULT_BACKEND_DIR / "data" / "the_person_behind_the_conversations_final.pdf"),
)
DEFAULT_WEB_URL = os.environ.get("WEB_URL", "https://chandu-six.vercel.app/")
DEFAULT_LOCAL_HTML = os.environ.get("LOCAL_HTML_PATH", "")
DEFAULT_CHROMA_DIR = os.environ.get("CHROMA_DIR", str(DEFAULT_BACKEND_DIR / "chroma"))
DEFAULT_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_COLLECTION = os.environ.get("CHROMA_COLLECTION", "portfolio_rag")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))


def _clean_text(text: str) -> str:
    """Normalize whitespace and drop empty noise lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_html_text(html: str) -> str:
    """Extract readable text from portfolio HTML, skipping scripts, styles, and base64 blobs."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    # Drop chat widget placeholder text so we don't index UI chrome
    for chat_el in soup.select(".chat-container"):
        chat_el.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return _clean_text("\n".join(lines))


def load_pdf_documents(pdf_path: str) -> List[Document]:
    """Load pages from the configured PDF if it exists."""
    path = Path(pdf_path)
    if not path.is_file():
        logger.warning("PDF file not found at %s — skipping PDF ingestion.", path)
        return []

    from langchain_community.document_loaders import PyPDFLoader

    logger.info("Loading PDF: %s", path.name)
    docs = PyPDFLoader(str(path)).load()
    for doc in docs:
        doc.metadata["source_type"] = "pdf"
        doc.metadata["source_label"] = "Personal Profile PDF"
        # Avoid leaking full local filesystem paths in API responses
        doc.metadata["source_name"] = path.name
    logger.info("Loaded %d PDF page(s).", len(docs))
    return docs


def load_portfolio_documents(
    web_url: str = "",
    local_html: str = "",
    use_docling: bool = True,
) -> List[Document]:
    """
    Load the portfolio webpage content.

    Uses DoclingLoader (matching the original notebook) when enabled and installed,
    and automatically falls back to clean BeautifulSoup extraction for fast,
    base64-safe HTML indexing.
    """
    if local_html:
        html_path = Path(local_html)
        if html_path.is_file():
            logger.info("Loading local portfolio HTML: %s", html_path.name)
            text = _extract_html_text(html_path.read_text(encoding="utf-8", errors="ignore"))
            if text:
                return [
                    Document(
                        page_content=text,
                        metadata={
                            "source_type": "portfolio",
                            "source_label": "Portfolio Website",
                            "source_name": web_url or html_path.name,
                            "url": web_url or "",
                        },
                    )
                ]
        else:
            logger.warning("Local HTML path not found: %s", html_path)

    if not web_url:
        return []

    if use_docling:
        try:
            from langchain_docling.loader import DoclingLoader

            logger.info("Loading portfolio URL with DoclingLoader: %s", web_url)
            docs = DoclingLoader(file_path=web_url).load()
            for doc in docs:
                doc.metadata["source_type"] = "portfolio"
                doc.metadata["source_label"] = "Portfolio Website"
                doc.metadata["source_name"] = web_url
                doc.metadata["url"] = web_url
            if docs:
                logger.info("Loaded %d document(s) via DoclingLoader.", len(docs))
                return docs
        except Exception as exc:
            logger.warning(
                "DoclingLoader unavailable or failed (%s). Falling back to BeautifulSoup HTML extraction.",
                exc,
            )

    import urllib.request

    logger.info("Fetching portfolio URL for HTML extraction: %s", web_url)
    req = urllib.request.Request(
        web_url,
        headers={"User-Agent": "PortfolioRAG-Ingest/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    text = _extract_html_text(html)
    if not text:
        return []

    logger.info("Extracted %d characters from portfolio HTML.", len(text))
    return [
        Document(
            page_content=text,
            metadata={
                "source_type": "portfolio",
                "source_label": "Portfolio Website",
                "source_name": web_url,
                "url": web_url,
            },
        )
    ]


def split_documents(
    docs: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split documents into overlapping chunks for dense retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content and c.page_content.strip()]


def build_vectorstore(
    pdf_path: str = DEFAULT_PDF_PATH,
    web_url: str = DEFAULT_WEB_URL,
    local_html: str = DEFAULT_LOCAL_HTML,
    chroma_dir: str = DEFAULT_CHROMA_DIR,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION,
    rebuild: bool = False,
    use_docling: bool = True,
) -> int:
    """Run full ingestion pipeline and return the number of indexed chunks."""
    docs: List[Document] = []
    docs.extend(load_pdf_documents(pdf_path))
    docs.extend(load_portfolio_documents(web_url=web_url, local_html=local_html, use_docling=use_docling))

    if not docs:
        raise RuntimeError(
            "No documents were loaded. Provide a valid PDF_PATH, LOCAL_HTML_PATH, or WEB_URL."
        )

    logger.info("Loaded %d source document(s) total.", len(docs))
    chunks = split_documents(docs)
    logger.info("Created %d chunks (size=%d, overlap=%d).", len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)

    chroma_path = Path(chroma_dir)
    if rebuild and chroma_path.exists():
        logger.info("Clearing existing Chroma directory for rebuild: %s", chroma_path)
        shutil.rmtree(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)

    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Initializing embeddings model: %s", embedding_model)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(chroma_path),
        collection_name=collection_name,
    )

    try:
        count = vectorstore._collection.count()
    except Exception:
        count = len(chunks)

    logger.info("Chroma vector store ready at %s (%d total chunks).", chroma_path, count)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Chroma vector store for Portfolio RAG.")
    parser.add_argument("--pdf", default=DEFAULT_PDF_PATH, help="Path to personal profile PDF.")
    parser.add_argument("--url", default=DEFAULT_WEB_URL, help="Live portfolio URL to index.")
    parser.add_argument("--html", default=DEFAULT_LOCAL_HTML, help="Optional local index.html path.")
    parser.add_argument("--chroma-dir", default=DEFAULT_CHROMA_DIR, help="Chroma persistence directory.")
    parser.add_argument("--rebuild", action="store_true", help="Delete and rebuild Chroma DB from scratch.")
    parser.add_argument(
        "--no-docling",
        action="store_true",
        help="Skip DoclingLoader and use BeautifulSoup HTML extraction directly.",
    )
    args = parser.parse_args()

    build_vectorstore(
        pdf_path=args.pdf,
        web_url=args.url,
        local_html=args.html,
        chroma_dir=args.chroma_dir,
        rebuild=args.rebuild,
        use_docling=not args.no_docling,
    )


if __name__ == "__main__":
    main()
