// Runs the Python app in a background thread of the browser.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const ready = (async () => {
  const python = await loadPyodide();
  const [, app] = await Promise.all([
    python.loadPackage(["numpy", "pydantic"]),
    fetch("app.zip").then((r) => r.arrayBuffer()),
  ]);
  python.unpackArchive(app, "zip", { extractDir: "/app" });
  python.runPython("import sys; sys.path.insert(0, '/app')");
  return python.pyimport("server").handle;
})();

ready.then(() => postMessage({ ready: true }), (error) => postMessage({ broken: String(error) }));

onmessage = async ({ data: { id, path, body, name, content } }) => {
  try {
    const handle = await ready;
    const send = (chunk) => postMessage({ id, chunk });
    const result = await handle(path, body, name, new Uint8Array(content ?? 0), send);
    const [status, text] = result.toJs();
    result.destroy();
    postMessage({ id, status, text });
  } catch (error) {
    console.error(error);
    postMessage({ id, status: 500, text: JSON.stringify({ detail: "The demo hit an error. Reload the page to start again." }) });
  }
};