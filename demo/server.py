"""Stands in for rag/api.py in the browser demo. Answers the same requests, without a network."""

import asyncio
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path


async def _same_thread(function, /, *args, **kwargs):
    return function(*args, **kwargs)


asyncio.to_thread = _same_thread  # a browser worker can't start Python threads
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

from rag import __version__  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.documents import SUPPORTED, DocumentError  # noqa: E402
from rag.service import RagService  # noqa: E402

service = RagService(Settings(_env_file=None, mock=True))
service.startup()


def upload(name: str, content: bytes) -> tuple[int, object]:
    if Path(name).suffix.lower() not in SUPPORTED:
        return 400, {"detail": f"Unsupported file type. Use {', '.join(SUPPORTED)}."}
    if len(content) > service.settings.max_upload_mb * 1024 * 1024:
        return 413, {"detail": f"The file is larger than {service.settings.max_upload_mb} MB."}
    try:
        with service.incoming_file(name) as path:
            path.write_bytes(content)
    except DocumentError as exc:
        return 422, {"detail": str(exc)}
    return 200, {"file": name, **asdict(service.ingest())}


async def handle(path: str, body: str, name: str, content: bytes, send) -> tuple[int, str]:
    """Return a status and a JSON body. Event streams go through `send` instead."""
    data = json.loads(body) if body else {}
    if path == "/api/chat":
        events = service.chat_events(data["message"], data.get("history"), data.get("top_k"))
    elif path == "/api/eval/run":
        events = service.eval_events()
    else:
        if path == "/api/status":
            status, result = 200, {**service.status(), "version": __version__}
        elif path == "/api/documents":
            status, result = 200, service.store.documents()
        elif path == "/api/upload":
            status, result = upload(name, content.to_bytes())
        elif path == "/api/feedback":
            status, result = 200, {"id": service.store.add_feedback(**data)}
        else:
            status, result = 404, {"detail": "Not available in the demo."}
        return status, json.dumps(result)
    async for event in events:
        send(f"data: {json.dumps(event)}\n\n")
        await asyncio.sleep(0)
    return 200, ""
