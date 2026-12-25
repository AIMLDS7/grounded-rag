"""Command line: python -m rag [serve | index | ask | eval | feedback]"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict

from pydantic import ValidationError

from .config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="run the web app (default)")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    commands.add_parser("index", help="bring the index up to date with the data folder")
    ask = commands.add_parser("ask", help="answer one question in the terminal")
    ask.add_argument("question")
    score = commands.add_parser("eval", help="score the pipeline on the evaluation questions")
    score.add_argument("--split", help="only run questions from this split")
    score.add_argument("--min-correct", type=float, default=0.0, help="fail below this share")
    score.add_argument("--min-refusals", type=float, default=0.0, help="the same for refusals")
    export = commands.add_parser("feedback", help="print answers marked wrong as eval questions")
    export.add_argument("--all", action="store_true", help="include answers marked helpful")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):  # Windows consoles often default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    serving = args.command in (None, "serve")
    logging.basicConfig(
        level=logging.INFO if serving else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        settings = Settings()
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in exc.errors()
        )
        print(f"Configuration problem. {problems}", file=sys.stderr)
        return 2

    if serving:
        return _serve(settings, getattr(args, "host", None), getattr(args, "port", None))
    return asyncio.run(_run(args, settings))


def _serve(settings: Settings, host: str | None, port: int | None) -> int:
    import uvicorn

    from .api import create_app

    host = host or settings.host
    if host not in ("127.0.0.1", "localhost") and not settings.token:
        logging.getLogger("rag").warning(
            "Anyone who can reach this server can upload files and use your API key."
            " Set RAG_ACCESS_TOKEN to require a login."
        )
    uvicorn.run(create_app(settings), host=host, port=port or settings.port, log_level="info")
    return 0


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    from . import evaluate
    from .service import RagService

    rag = RagService(settings)
    try:
        if args.command == "feedback":
            rows = rag.store.feedback(None if args.all else "down")
            items = [
                {"id": f"f{r['id']}", "split": "feedback", "question": r["message"],
                 "should_refuse": False, "expect_file": None, "expect_contains": []}
                for r in rows
            ]  # fmt: skip
            print(json.dumps(items, ensure_ascii=False, indent=2))
            return 0

        report = rag.ingest()
        for error in report.errors:
            print(error, file=sys.stderr)
        if args.command == "index":
            print(json.dumps(asdict(report), indent=2))
            return 1 if report.errors else 0

        if args.command == "ask":
            async for event in rag.chat_events(args.question):
                if event["type"] == "retrieval":
                    hits = event["hits"]
                elif event["type"] == "error":
                    print(event["message"], file=sys.stderr)
                    return 1
                elif event["type"] == "done":
                    print(event["reason"] if event["refused"] else event["answer"])
                    for n in event["citations"]:
                        print(f"  [{n}] {hits[n - 1]['file']}, page {hits[n - 1]['page']}")
            return 0

        questions = evaluate.load(settings.eval_path)
        if args.split:
            questions = [q for q in questions if q.split == args.split]
        async for event in rag.eval_events(questions):
            if event["type"] == "error":
                print(event["message"], file=sys.stderr)
                return 1
            if event["type"] == "row":
                row = event["row"]
                print(f"{'pass' if row['correct'] else 'FAIL'}  {row['id']}  {row['question']}")
                if not row["correct"]:
                    print(f"      got: {row['error'] or row['answer']}")
            else:
                for name, part in {**event["splits"], "total": event}.items():
                    shares = "  ".join(
                        f"{key} {part[key]:.0%}"
                        for key in ("correct", "answers_correct", "refusals_correct",
                                    "source_found", "fully_cited")
                        if part[key] is not None
                    )  # fmt: skip
                    print(f"\n{name} ({part['total']}): {shares}")
                refusals = event["refusals_correct"]
                too_low = refusals is not None and refusals < args.min_refusals
                if event["correct"] < args.min_correct or too_low:
                    print("\nThe score is below the required minimum.", file=sys.stderr)
                    return 1
        return 0
    finally:
        rag.close()


if __name__ == "__main__":
    sys.exit(main())
