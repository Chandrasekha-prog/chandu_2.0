FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch first to keep the Render image small and fast
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r backend/requirements.txt

# Pre-cache the embedding model so Render cold starts don't hit HF download delays
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY backend/ ./backend/
COPY index.html ./index.html

WORKDIR /app/backend

ENV HOST=0.0.0.0
ENV PORT=10000
ENV AUTO_INGEST=true
ENV LOCAL_HTML_PATH=/app/index.html

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host ${HOST} --port ${PORT}"]
