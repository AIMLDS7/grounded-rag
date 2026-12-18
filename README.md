---
title: Grounded RAG Workbench
emoji: "🔎"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Grounded RAG Workbench

A production-style retrieval-augmented generation service with a single-page UI,
built for the **Codex Community Build: Linz** (Science Park 1, 18 Dec 2026).

The pitch: **answers you can verify.** Every claim carries a clickable citation
that opens the exact source chunk with the relevant terms highlighted,
out-of-scope questions are *refused* instead of hallucinated, and a built-in
eval harness proves the pipeline works — live.

```
PDF/MD/TXT → parse (pymupdf) → chunk (500 tok, overlap) → embed → SQLite
                                        │
question → hybrid retrieval (BM25 + cosine, RRF fusion) → top-k context
         → grounded generation (streamed, cite [n])    → citation verification
         → UI: answer + source panel + support badge + eval harness
```

## Quickstart

```bash
cd grounded-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# optional sample corpus (markdown docs already live in data/)
python scripts/make_sample_pdf.py

uvicorn rag.api:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

- **No API key needed to start locally:** the service auto-detects a missing
  `OPENAI_API_KEY` and runs in **mock mode** (offline embeddings + deterministic
  answers) so the pipeline can be tested without credentials. Mock mode is a
  demo only; the production Docker image requires a real API key so a public
  deployment never silently behaves like a chatbot.
- **With a key** (or the credits provided on site):

```bash
export OPENAI_API_KEY=sk-...
uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

## Usage

1. Drop your PDFs / Markdown / TXT files into `data/` (or use **⬆ Upload**).
2. Press **↻ Rescan** — chunks appear in the header pill.
3. Ask questions. Click `[1]` chips to open the source with highlights.
4. Open the **Eval harness** tab → **▶ Run eval** to score retrieval hit-rate,
   answer accuracy and refusal accuracy from `eval/questions.json`.

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | – | enables real mode; unset ⇒ mock mode |
| `OPENAI_BASE_URL` | – | alternate API endpoint (proxies/gateways) |
| `RAG_CHAT_MODEL` | `gpt-4o-mini` | answer model |
| `RAG_EMBED_MODEL` | `text-embedding-3-small` | embedding model |
| `RAG_MOCK` | auto | `1` forces offline mode, `0` requires a key |
| `RAG_TOP_K` | `5` | retrieval depth |
| `RAG_CHUNK_CHARS` | `2000` | chunk budget (~500 tokens) |
| `RAG_CHUNK_OVERLAP` | `300` | boundary overlap between chunks |
| `RAG_DATA_DIR` | `data` | corpus directory (scanned recursively) |
| `RAG_DB_PATH` | `var/rag.sqlite3` | SQLite database (vectors stored inline) |
| `RAG_EVAL_PATH` | `eval/questions.json` | eval question set |
| `RAG_ACCESS_TOKEN` | – | when set: login page / `?token=` / `X-RAG-Token` required |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/status` | corpus stats, model info, index readiness |
| `POST` | `/api/ingest` | rescan `data/` and index new content |
| `POST` | `/api/upload` | upload a single file, then ingest it |
| `POST` | `/api/chat` | SSE stream: `retrieval` → `token`* → `done` |
| `GET` | `/api/chunks/{id}` | full chunk text (source viewer) |
| `POST` | `/api/eval/run` | SSE stream of eval rows + summary |
| `POST` | `/api/feedback` | 👍/👎 log (`up`/`down`) |
| `GET` | `/api/health` | liveness probe |

Interactive docs at `/docs`.

## Design decisions

- **Hybrid retrieval (BM25 + dense) fused with Reciprocal Rank Fusion** —
  no score calibration needed, strong on both keyword and semantic queries.
- **Vectors live in SQLite as float32 blobs**, not a sidecar array file —
  one source of truth, crash-safe, no desynchronisation possible.
- **Citation verification** parses every `[n]` in the answer, checks it maps to
  a real context block, and measures content-word overlap with the source to
  classify the answer `fully_supported` / `partially_supported` / `uncited`.
- **Abstention contract:** the system prompt forces a `NOT_IN_DOCS:` prefix
  when context is insufficient; the UI renders it as a refusal card instead of
  showing raw model output.
- **Mock mode** (feature-hashing embeddings + rule-based answers) keeps tests
  hermetic and lets you demo the full flow before any credits arrive.

## Going live (public URL)

The repo ships everything a host needs: `Dockerfile`, `.dockerignore`,
`render.yaml`, a GitHub → Hugging Face sync workflow, and optional
access-token auth (`RAG_ACCESS_TOKEN`).

> **Step-by-step, click-by-click path for this repo → see [`DEPLOY.md`](DEPLOY.md).**

**Always set `RAG_ACCESS_TOKEN`** on a public host — without it anyone with the
link can upload files and spend your OpenAI credits. Share the login-skipping
link: `https://<your-host>/?token=<RAG_ACCESS_TOKEN>`.

### Option A — Hugging Face Spaces (free)

1. Create a repo on GitHub with this project (or use the HF web editor).
2. On huggingface.co → **New Space** → SDK **Docker** → point it at the repo.
3. Space → **Settings → Variables and secrets**:
   - `RAG_ACCESS_TOKEN` = a long random string (secret)
   - `OPENAI_API_KEY` = your key (secret, required for the production image)
4. Push. The build starts automatically; the app is served on
   `https://<user>-<space>.hf.space` on port **7860** (the Dockerfile default).

Corpus: commit files into `data/` in the repo, or upload through the UI after
deploy (re-uploads are lost when the Space rebuilds).

### Option B — Render (free tier)

1. Push the repo to GitHub → render.com → **New → Blueprint** → select the repo.
2. Render reads `render.yaml`: Docker runtime, `/api/health` check, generated
   `RAG_ACCESS_TOKEN`.
3. Add `OPENAI_API_KEY` in the dashboard (secret) when you want real answers.
4. Your app lands on `https://<name>.onrender.com`. Free instances spin down
   after inactivity — first wake-up takes ~30 s.

### Local backup at the event

```bash
./start.sh          # one command: venv + deps + server + browser
```

If the public host is down at the venue, run this on your laptop and share
`http://<your-ip>:8000` with people on the same network.

## Tests

```bash
pytest
```

Covers chunking/overlap/dedupe, citation parsing & support verification,
hybrid retrieval fusion, config resolution, and the HTTP surface end-to-end
(SSE chat, eval, ingest idempotency, upload validation).

## Event-day checklist

- [ ] `pip install -r requirements.txt` done, tests green *before* the event
- [ ] Real corpus dropped into `data/`, `eval/questions.json` rewritten for it
- [ ] `OPENAI_API_KEY` exported (or rely on on-site credits)
- [ ] Server started, **↻ Rescan** once, eval run once — baseline numbers known
- [ ] Demo path rehearsed: hard question → click citation → refusal → eval

## Repo layout

```
grounded-rag/
├── rag/
│   ├── api.py        # FastAPI routes + SSE + static mount
│   ├── service.py    # orchestration: ingest / search / chat / eval
│   ├── retrieval.py  # BM25 + cosine + RRF fusion
│   ├── generate.py   # grounded prompts, citations, support verification
│   ├── embed.py      # OpenAI embedder + offline mock embedder
│   ├── ingest.py     # PDF/MD/TXT parsing
│   ├── chunking.py   # overlap chunking, hashing, content words
│   ├── db.py         # SQLite (chunks + vectors + feedback + meta)
│   ├── config.py     # env-driven settings
│   └── static/index.html  # chat UI, source viewer, eval panel
├── eval/questions.json    # 7 answerable + 3 must-refuse questions
├── data/                  # your corpus (markdown sample included)
├── scripts/make_sample_pdf.py
└── tests/                 # chunking, citations, retrieval, API, config
```
