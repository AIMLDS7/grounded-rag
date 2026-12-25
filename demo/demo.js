// Sends the interface's /api/ requests to the Python worker instead of a server.
const worker = new Worker("worker.js", { type: "module" });
const waiting = new Map();
const network = window.fetch.bind(window);
const status = document.getElementById("status");
let next = 0;

status.textContent = "Loading Python, about 10 seconds the first time";

worker.onmessage = ({ data }) => {
  if (data.broken) {
    console.error(data.broken);
    status.textContent = "The demo couldn't start in this browser";
  }
  waiting.get(data.id)?.(data);
};
worker.onerror = () => (status.textContent = "The demo couldn't start in this browser");

window.fetch = async (url, options = {}) => {
  if (!String(url).startsWith("/api/")) return network(url, options);
  const id = next++;
  const message = { id, path: url, body: "", name: "", content: null };
  if (options.body instanceof FormData) {
    const file = options.body.get("file");
    message.name = file.name;
    message.content = await file.arrayBuffer();
  } else if (options.body) {
    message.body = options.body;
  }

  const stream = new TransformStream();
  const writer = stream.writable.getWriter();
  const encode = new TextEncoder();
  return new Promise((resolve, reject) => {
    options.signal?.addEventListener("abort", () => {
      waiting.delete(id);
      const stopped = new DOMException("Stopped", "AbortError");
      writer.abort(stopped).catch(() => {});
      reject(stopped);
    });
    waiting.set(id, ({ chunk, status: code, text }) => {
      if (chunk) {
        if (!stream.readable.locked) resolve(new Response(stream.readable));
        writer.write(encode.encode(chunk)).catch(() => {});
        return;
      }
      waiting.delete(id); // for a stream, the resolve below does nothing
      resolve(new Response(text, { status: code, headers: { "Content-Type": "application/json" } }));
      writer.close().catch(() => {});
    });
    worker.postMessage(message);
  });
};