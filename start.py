"""Set up and run the app with one command: python start.py

Works on Windows, macOS and Linux. It creates .venv, installs the requirements when they
change, starts the server and opens the browser. Extra arguments go to `python -m rag serve`.
"""

import hashlib
import os
import socket
import subprocess
import sys
import threading
import time
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare() -> None:
    if not PYTHON.exists():
        print("Creating .venv ...")
        venv.create(VENV, with_pip=True)
    wanted = hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest()
    stamp = VENV / ".requirements"
    if not stamp.exists() or stamp.read_text() != wanted:
        print("Installing requirements (first run only) ...")
        pip = [str(PYTHON), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
        subprocess.check_call([*pip, "-r", str(ROOT / "requirements.txt")])
        stamp.write_text(wanted)


def free_port(first: int) -> int:
    for port in range(first, first + 20):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    sys.exit(f"Ports {first} to {first + 19} are all in use.")


def open_when_ready(port: int) -> None:
    for _ in range(120):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                webbrowser.open(f"http://127.0.0.1:{port}")
                return
        time.sleep(0.5)


def main() -> int:
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or newer is needed. Get it from https://www.python.org/downloads/")
    prepare()
    extra = sys.argv[1:]
    if "--port" not in extra:
        port = free_port(int(os.environ.get("RAG_PORT") or 8000))
        extra += ["--port", str(port)]
        threading.Thread(target=open_when_ready, args=(port,), daemon=True).start()
    try:
        return subprocess.call([str(PYTHON), "-m", "rag", "serve", *extra], cwd=ROOT)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
