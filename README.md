# Portfolio + RAG Assistant (Minimal Integration)

Your exact portfolio UI (`index.html`) wired directly to your **LangChain + Chroma + HuggingFace (`all-MiniLM-L6-v2`) + Groq (`openai/gpt-oss-120b`)** RAG backend (`backend/`).

## Project Structure

```text
portfolio-rag/
├── index.html                  # Your original portfolio — design/layout unchanged, chat JS wired to /api/chat
├── index.original.html         # Unmodified backup fetched from https://chandu-six.vercel.app/
├── Dockerfile                  # Container build for deploying backend + frontend together
├── README.md
└── backend/
    ├── app.py                  # FastAPI server (GET /, GET /api/health, POST /api/chat)
    ├── ingest.py               # Refactored Colab ingestion script (PDF + portfolio HTML -> Chroma DB)
    ├── requirements.txt        # Python dependencies
    ├── .env.example            # Environment variable template
    └── .gitignore
```

## Exact Changes Made to `index.html`

1. Fixed the missing `px` unit in `.chat-toggle` (`box-shadow: 0 5px 20 rgba(...)` → `20px`).
2. Replaced only the hardcoded regex `answers` array inside `<script>` with a `fetch()` call to `POST /api/chat` (sending `question` + last 6 messages of `history`), displaying `"Thinking..."` while waiting and rendering responses safely with `textContent`.

Nothing else in your portfolio (colors, layout, images, fonts, quick-question buttons, or welcome message) was changed.

## Running Locally

```bash
cd portfolio-rag/backend
source .venv/bin/activate

# Optional: add your PDF to index alongside your portfolio website
mkdir -p data
cp /path/to/the_person_behind_the_conversations_final.pdf data/

# Build/rebuild the Chroma vector store
python ingest.py --rebuild --html ../index.html --no-docling

# Set GROQ_API_KEY in backend/.env (copy from .env.example), then run:
uvicorn app:app --host 0.0.0.0 --port 8000
```

- Portfolio UI: `http://localhost:8000/`
- Health check: `http://localhost:8000/api/health`
- Chat API: `POST http://localhost:8000/api/chat`

## Deploying Separately (Vercel Frontend + Cloud Backend)

If you host `index.html` on Vercel (`https://chandu-six.vercel.app`) and `backend/` on Render / Railway / Hugging Face Spaces / Cloud Run:
1. Set `GROQ_API_KEY` and `ALLOWED_ORIGINS=https://chandu-six.vercel.app` on the backend host.
2. Change `RAG_API_URL` in `index.html` to `'https://your-rag-backend-url/api/chat'`.
