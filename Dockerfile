FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# Hugging Face runs containers as user 1000, so /app has to belong to that user.
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY --chown=app rag/ rag/
COPY --chown=app eval/ eval/
COPY --chown=app data/ data/
RUN mkdir var && chown app /app var
USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD ["python", "-c", \
  "import os, urllib.request as r; r.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\") or 7860}/api/health', timeout=4)"]

# Hosts such as Render set PORT. The proxy headers let the app see that visitors use https.
CMD ["sh", "-c", "exec uvicorn --factory rag.api:create_app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
