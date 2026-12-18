# --- Grounded RAG Workbench · production image --------------------------
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY rag/ rag/
COPY eval/ eval/
COPY data/ data/

# Corpus lives in the image by default; upload more via the UI or mount a
# volume at /app/data. The SQLite DB goes to /app/var (ephemeral on free hosts).
ENV RAG_DATA_DIR=/app/data \
    RAG_DB_PATH=/app/var/rag.sqlite3 \
    RAG_PORT=7860 \
    RAG_AUTO_INGEST=1 \
    RAG_MOCK=0

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('RAG_PORT','7860') + '/api/health', timeout=4)"

# RAG_PORT first (our default), then $PORT (Render/Fly convention), then 7860 (Hugging Face).
CMD ["sh", "-c", "exec uvicorn rag.api:app --host 0.0.0.0 --port ${RAG_PORT:-${PORT:-7860}}"]
