<div align="center">

<img src="docs/banner.svg" width="100%" alt="Grounded RAG Workbench. Ask your documents. See the exact sentence behind every answer.">

<h1>Grounded RAG Workbench</h1>

[![Live demo](https://img.shields.io/badge/Live_demo-open-ffe25a?labelColor=1a2140)](https://aimlds7.github.io/grounded-rag/)
[![CI](https://github.com/AIMLDS7/grounded-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AIMLDS7/grounded-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](#docker)
[![License: MIT](https://img.shields.io/badge/License-MIT-1a2140)](LICENSE)

[Live demo](https://aimlds7.github.io/grounded-rag/) · [Run it](#run-it) · [How it works](#how-it-works) · [Design decisions](#design-decisions) · [Evaluation](#evaluation) · [Put it online](#put-it-online) · [API](#api) · [Limits](#limits)

</div>

Ask questions about your own PDF, Markdown and text files. Every answer cites its sources, and one click shows the exact sentence in the document. If the documents don't contain the answer, the app says so.

Language models write fluent answers whether or not the facts are there. This app checks each sentence of an answer against the passage it cites, shows you both side by side, and measures how often it gets things right.

**[Try it in your browser](https://aimlds7.github.io/grounded-rag/).** There is nothing to install, and files you add stay on your computer. The demo quotes your documents word for word; written answers need the full app and an API key.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ask-dark.png">
  <img src="docs/ask-light.png" alt="A question about who can clear a red alarm, answered with a citation. The source passage is open beside it with the supporting sentence marked in yellow. An earlier question about building cost was refused because the documents don't cover it.">
</picture>

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/AIMLDS7/grounded-rag.git
cd grounded-rag
python start.py
```

`start.py` creates a virtual environment, installs what is needed, starts the server and opens your browser. It is the same command on Windows, macOS and Linux (where Python may be called `python3`).

The app starts without an API key, in offline mode: it finds the right passage and quotes the sentence that fits best. For written answers, copy `.env.example` to `.env`, add your `OPENAI_API_KEY` and start again. From then on, your questions and the text of your documents are sent to OpenAI.

The `data` folder comes with four sample documents about an invented battery storage site. Swap them for your own files, or add files on the Documents page. The index follows the folder: changed files are read again when the app starts or when you press Rescan, and deleted files disappear from the answers.

## How it works

```mermaid
flowchart LR
    F[Files] --> P[Passages with page and heading]
    P --> K[(Keyword index)]
    P --> V[(Embeddings)]
    Q[Question] --> S[Search both, merge by rank]
    K --> S
    V --> S
    S --> A[Answer with citations]
    A --> C[Check each sentence against its source]
    C --> U[Answer beside the marked source]
```

Search uses two methods because they fail differently. Keywords (BM25) find names, codes and numbers. Embeddings find the same idea in other words. Reciprocal Rank Fusion merges the two lists.

After the answer is written, each sentence is checked on its own. Does it cite a source that exists? Do all its numbers appear in that source, and at least half of its content words? A sentence that fails gets a dashed underline and a note saying what is missing.

The check compares words and figures, so it catches an invented number or a citation that points to the wrong place. It can't catch a sentence that uses the right words to say the opposite, and it may flag a correct answer written in another language than its source. That is why the source is always one click away.

Everything is stored in one SQLite file: text, keyword index, embeddings and feedback. Embeddings are saved per passage, so editing one paragraph of a long file pays for one new embedding.

## Design decisions

**Why check answers with word and number matching, when a second model could judge them?** It costs nothing, takes milliseconds, and gives the same result every time. It can also point to the exact characters in the source, which is what the yellow marking shows. The price is that it can't follow meaning.

**Why SQLite, when there are vector databases?** The text, the keyword index and the embeddings have to stay in step when a file changes. In one file they do, because they are updated together. Installing the app also stays a single command.

**Why refuse so readily?** A wrong answer that looks sourced does more harm than a refusal. The offline threshold was picked on the development questions as the setting with no wrong answers there, at the cost of refusing some it could have answered.

**Why hold questions back?** Scores on questions you tuned against say little about new ones. CI runs both groups and fails when the overall score or the refusals fall below a set minimum.

**Why plain JavaScript?** The interface is one page. Without a framework there is no build step, and nothing to upgrade.

## Evaluation

`eval/questions.json` holds 48 questions with known answers. Fifteen of them can't be answered from the documents and must be refused. Run them on the Evaluation page or in a terminal:

```bash
python -m rag eval
```

These are the offline scores for the sample documents:

| Questions | Correct | Answers right | Refusals right | Source found |
|---|---:|---:|---:|---:|
| Development (30) | 70% | 57% | 100% | 100% |
| Held out (18) | 67% | 58% | 83% | 100% |

The held-out questions were written before the last round of tuning and scored once after it. Search found a right document for every question. Most of the misses are refusals: offline mode only matches words, so a paraphrase or a question in German defeats it, and it is tuned to refuse sooner than guess. The model path is tested against a stand-in server but has not been scored with a real model yet. Add a key and run the same command to get your own numbers.

For your own documents, replace the questions. Every entry in `expect_contains` has to appear in the answer, and a nested list accepts any one of its items:

```json
[
  {"id": "q1", "question": "Who can clear a red alarm?", "expect_file": "operator_handbook.pdf", "expect_contains": ["Jonas Reuter"]},
  {"id": "q2", "question": "What is the site manager's email address?", "should_refuse": true}
]
```

Answers that people mark as wrong can become test questions too. `python -m rag feedback` prints them in this format, ready for you to fill in the right answer.

## Settings

Set these in `.env` or as environment variables. All of them are optional.

<details>
<summary>All settings</summary>

| Variable | Default | What it does |
|---|---|---|
| `OPENAI_API_KEY` | | Turns on written answers and real embeddings |
| `OPENAI_BASE_URL` | | Another OpenAI-compatible server, for example a local one |
| `RAG_CHAT_MODEL` | `gpt-6-luna` | Model that writes the answers |
| `RAG_EMBED_MODEL` | `text-embedding-3-small` | Model for embeddings; the index updates itself when you change it |
| `RAG_REASONING_EFFORT` | `none` for `gpt-6-luna` | Passed to the model when set |
| `RAG_TEMPERATURE` | `0` without reasoning | Passed to the model when set |
| `RAG_MOCK` | | `1` forces offline mode even with a key |
| `RAG_ACCESS_TOKEN` | | Requires a login |
| `RAG_DATA_DIR` | `data` | Folder with your documents, including subfolders |
| `RAG_DB_PATH` | `var/rag.sqlite3` | Where the index is stored |
| `RAG_EVAL_PATH` | `eval/questions.json` | Evaluation questions |
| `RAG_AUTO_INGEST` | `1` | Updates the index at startup |
| `RAG_TOP_K` | `5` | Passages given to each answer |
| `RAG_CHUNK_CHARS` | `1200` | Longest passage, in characters |
| `RAG_CHUNK_OVERLAP` | `200` | Text repeated between neighbouring passages |
| `RAG_MAX_HISTORY` | `8` | Earlier messages the model sees |
| `RAG_MAX_UPLOAD_MB` | `25` | Largest upload |
| `RAG_HOST`, `RAG_PORT` | `127.0.0.1`, `8000` | Address of the local server |

</details>

## Put it online

| Option | Cost | Written answers | Keeps uploads | Good for |
|---|---|---|---|---|
| [GitHub Pages](#github-pages) | Free | No | No | A public demo |
| [Render](#render) | Free plan | Yes, with your key | No | A private app to share |
| [Docker](#docker) | Your server | Yes, with your key | Yes, with volumes | Daily use |

### GitHub Pages

The offline mode can run without any server. `demo/build.py` packs the same Python code and the same interface into a static site, and [Pyodide](https://pyodide.org) runs it inside the visitor's browser. Files a visitor adds stay on their computer and are gone after a reload. This repository's demo is at [aimlds7.github.io/grounded-rag](https://aimlds7.github.io/grounded-rag/).

In your fork, open Settings, then Pages, and choose GitHub Actions as the source. Then run the Demo workflow on the Actions tab. After that it updates with every push to `main`. To try it on your own computer:

```bash
python demo/build.py
python -m http.server --directory _site
```

Then open http://localhost:8000.

### Before you run a public server

Set `RAG_ACCESS_TOKEN` first. Without it, anyone who finds the address can upload files and spend your API credit. To let someone in without typing the token, send them `https://your-address/?token=YOUR_TOKEN`.

### Docker

```bash
docker build -t grounded-rag .
docker run -p 7860:7860 -e RAG_ACCESS_TOKEN=choose-a-long-one -e OPENAI_API_KEY=sk-... grounded-rag
```

Uploads and the index live inside the container. Mount volumes at `/app/data` and `/app/var` to keep them, and make both writable for user 1000.

### Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/AIMLDS7/grounded-rag)

The button opens Render with this repository filled in. `render.yaml` does the rest and generates an access token, which you'll find under Environment. Free instances sleep after 15 minutes without visitors and take about a minute to wake. They also lose uploaded files when they restart, so commit the documents you want to keep to `data`.

### Hugging Face Spaces

The image runs there as a Docker Space, which needed a paid plan in December 2026. Put this at the very top of the README in the Space:

```yaml
---
title: Grounded RAG Workbench
sdk: docker
app_port: 7860
---
```

## API

| Method and path | What it does |
|---|---|
| `POST /api/chat` | Answers a question as an event stream: `retrieval`, `token`, then `done` or `error` |
| `POST /api/eval/run` | Runs the evaluation as an event stream |
| `POST /api/upload` | Adds one file |
| `POST /api/ingest` | Brings the index up to date with the folder |
| `GET /api/documents` | Lists the indexed files |
| `GET /api/chunks/{id}` | Returns one passage |
| `POST /api/feedback` | Saves `up` or `down` for an answer |
| `GET /api/status` | Counts, model and mode |
| `GET /api/health` | For uptime checks; never needs a token |

With an access token set, send it in the `X-RAG-Token` header. Full request formats are at `/docs` while the app is running.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
python -m rag ask "Who can clear a red alarm?"
```

CI runs the tests on Linux and Windows, checks the offline scores and builds the Docker image.

```
rag/
  config.py      settings
  documents.py   reads files and splits them into passages
  store.py       SQLite: passages, keyword index, embeddings, feedback
  embed.py       embeddings, online and offline
  retrieval.py   search and rank fusion
  generate.py    writes answers with a model, or by quoting
  verify.py      checks each sentence against its source
  evaluate.py    scores the evaluation questions
  service.py     ties these together
  api.py         HTTP, login, uploads
  __main__.py    command line
  static/        web interface: plain HTML, CSS and JavaScript, no build step
demo/            packs the app into a static site that runs in the browser
eval/            questions with known answers
data/            your documents; the samples describe an invented site
tests/           69 tests, including a stand-in for the model server
start.py         one-command setup and launch
```

## Limits

- Scanned PDFs need OCR first. The app tells you when a file has no text.
- Tables and columns in PDFs come out as plain lines, so check figures from tables against the original.
- Search keeps all embeddings in memory. In a test with 20,000 passages in offline mode, a search took about 11 ms on two CPU cores. Far beyond that, use a vector database.
- There is one shared set of documents and one shared token. It has no user accounts.

## Next steps

- [ ] Score the model path with a real model and publish the numbers beside the offline ones
- [ ] Read scanned PDFs with OCR
- [ ] Keep the rows and columns of tables in PDFs
- [ ] Judge meaning as well as words, as an optional second check

Ideas and bug reports are welcome as [issues](https://github.com/AIMLDS7/grounded-rag/issues). For a wrong answer, please include the question and the passage it should have found.

## License

[MIT](LICENSE). The fonts, Atkinson Hyperlegible Next and Literata, are included under the SIL Open Font License.
