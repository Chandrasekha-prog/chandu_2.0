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

## Deploying Everything on Vercel (Recommended)

Zero-dependency Python serverless functions in `api/` run **Julie RAG** (all **81 chunks** from `api/chunks.json`: 68 PDF + 13 portfolio HTML, retrieved with Okapi BM25 + Groq `openai/gpt-oss-120b`) and the **Gmail SMTP contact form** right alongside `index.html` on a single Vercel URL — no `torch` or `chromadb` required at runtime.

1. Go to https://vercel.com/new and import **`Chandrasekha-prog/chandu_2.0`** (Framework Preset: **Other**).
2. Add these **Environment Variables** in Vercel:
   - `GROQ_API_KEY` — your Groq API key
   - `SMTP_USER` — `teluguchandrasekhar04@gmail.com`
   - `SMTP_PASSWORD` — your Google App Password
   - *(Optional)* `CONTACT_TO_EMAIL=teluguchandrasekhar04@gmail.com`, `GROQ_MODEL=openai/gpt-oss-120b`, `TOP_K=4`
3. Click **Deploy**.
   - Portfolio UI: `https://<your-project>.vercel.app/`
   - Health check: `https://<your-project>.vercel.app/api/health`
   - Julie Chat API: `POST /api/chat`
   - Contact Form API: `POST /api/contact`

*(The full `torch` + `Chroma` + `all-MiniLM-L6-v2` backend remains intact inside `backend/` if you also want to run locally or deploy on Render via `render.yaml`.)*
