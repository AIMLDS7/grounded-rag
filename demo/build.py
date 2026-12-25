"""Build the browser demo into _site: python demo/build.py

The demo is the real app: the same interface and the same rag package, run by Pyodide.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
SITE = ROOT / "_site"
BANNER = (
    '<p class="demo">Live demo. It runs inside your browser, so files you add never leave it. '
    '<a href="https://github.com/AIMLDS7/grounded-rag">Code on GitHub</a></p>'
)
# The interface expects a rescan button, but there is no folder to rescan here.
ASIDE = (
    '<p class="aside">Reload the page to get back to the sample files.'
    '<button id="rescan" hidden></button></p>'
)
# Plain Python packages that Pyodide doesn't ship. numpy and pydantic come from Pyodide.
PACKAGES = ["pydantic-settings==2.16.4", "python-dotenv==1.2.2", "pypdf==7.4.2",
            "snowballstemmer==3.2.1"]  # fmt: skip


def replace(page: str, old: str, new: str) -> str:
    if old not in page:
        sys.exit(f"The interface changed, so demo/build.py needs an update: {old!r}")
    return page.replace(old, new)


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    app = SITE / "app"
    pip = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
    subprocess.check_call([*pip, "--no-deps", "--no-compile", "--target", str(app), *PACKAGES])
    skip = shutil.ignore_patterns("__pycache__", "static")
    for folder in ("rag", "data", "eval"):
        shutil.copytree(ROOT / folder, app / folder, ignore=skip)
    shutil.copy(DEMO / "server.py", app)
    shutil.make_archive(str(SITE / "app"), "zip", app)
    shutil.rmtree(app)

    shutil.copytree(ROOT / "rag" / "static", SITE / "static")
    (SITE / "static" / "login.html").unlink()
    for name in ("demo.js", "worker.js"):
        shutil.copy(DEMO / name, SITE)

    page = (ROOT / "rag" / "static" / "index.html").read_text(encoding="utf-8")
    page = replace(page, '"/static/', '"static/')
    script = '<script type="module"'
    page = replace(page, script, f'{script} src="demo.js"></script>\n{script}')
    page = replace(page, "<main>", f"{BANNER}\n\n<main>")
    page = re.sub(r'<p class="aside">.*?</p>', ASIDE, page)
    (SITE / "index.html").write_text(page, encoding="utf-8")

    script = SITE / "static" / "app.js"
    text = replace(script.read_text(encoding="utf-8"), "Add an API key for written answers.",
                   "Run it yourself with an API key for written answers.")  # fmt: skip
    script.write_text(text, encoding="utf-8")

    css = (SITE / "static" / "app.css").open("a", encoding="utf-8")
    with css:
        css.write("\n.demo { padding: .4rem 1.5rem; font-size: .92rem; color: var(--soft); }\n")
    print(f"Built {SITE}")


if __name__ == "__main__":
    main()
