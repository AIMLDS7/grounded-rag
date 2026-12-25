// Interface for the workbench. Plain modules, no build step.
// Everything from the server is inserted as text, never as HTML.

const $ = (id) => document.getElementById(id);
const narrow = matchMedia("(max-width: 860px)");

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

// -- talking to the server ---------------------------------------------------

async function problem(response) {
  if (response.status === 401) location.reload(); // the session ended: show the sign-in page
  const body = await response.json().catch(() => ({}));
  if (typeof body.detail === "string") return new Error(body.detail);
  return new Error(response.status === 422 ? "The server couldn't read that request." : "The server returned an error.");
}

async function call(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The server can't be reached. Check that it is running.");
  }
  if (!response.ok) throw await problem(response);
  return response;
}

const getJSON = async (url, options) => (await call(url, options)).json();
const asJSON = (body, signal) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
  signal,
});

async function* events(url, body, signal) {
  const response = await call(url, asJSON(body, signal));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buffer += value;
    const parts = buffer.split("\n\n");
    buffer = parts.pop();
    for (const part of parts) if (part.startsWith("data: ")) yield JSON.parse(part.slice(6));
  }
}

// -- views -------------------------------------------------------------------

const VIEWS = ["ask", "documents", "evaluation"];

function showView() {
  const wanted = location.hash.slice(1);
  const name = VIEWS.includes(wanted) ? wanted : "ask";
  for (const view of VIEWS) $(`view-${view}`).hidden = view !== name;
  for (const link of document.querySelectorAll(".bar nav a")) {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (name === "documents") loadDocuments();
}

async function loadStatus() {
  try {
    const s = await getJSON("/api/status");
    $("status").textContent = `${count(s.files, "document")}, ${s.offline ? "offline mode" : s.chat_model}`;
    $("mode").textContent = s.offline
      ? "Offline mode quotes the documents word for word. Add an API key for written answers."
      : "";
    $("welcome-text").hidden = false;
    $("examples").replaceChildren(
      ...(s.files
        ? s.examples.map((q) => h("li", {}, h("button", { type: "button", onclick: () => ask(q) }, q)))
        : [h("li", {}, h("button", { type: "button", onclick: () => (location.hash = "documents") }, "Add your first document"))]),
    );
  } catch (error) {
    $("status").textContent = error.message;
  }
}

// -- asking ------------------------------------------------------------------

const turns = []; // {question, hits, result, node}
let running = null; // AbortController while an answer is on its way

function citation(turn, rank, claim) {
  const known = turn.hits.some((hit) => hit.rank === rank);
  if (!known) return document.createTextNode(`[${rank}]`);
  return h("button", {
    class: "cite", type: "button", "aria-pressed": "false",
    "aria-label": `Show source ${rank}`,
    onclick: (event) => openSource(turn, rank, claim, event.currentTarget),
  }, String(rank));
}

// Text with [1] and [1, 2] turned into source buttons.
function withCitations(turn, text, claim) {
  return text.split(/(\s*\[\d{1,2}(?:\s*[,;]\s*\d{1,2})*\])/).flatMap((part, i) => {
    if (i % 2 === 0) return part ? [part] : [];
    return ["\u00a0", ...part.match(/\d+/g).map((n) => citation(turn, Number(n), claim))];
  });
}

function renderAnswer(turn) {
  const { answer, claims } = turn.result;
  const chars = Array.from(answer); // offsets from Python count code points, not UTF-16 units
  const out = [];
  let at = 0;
  for (const claim of claims) {
    out.push(chars.slice(at, claim.start).join(""));
    const doubt = claim.status === "weak" || claim.status === "uncited";
    out.push(h("span", { class: doubt ? "claim doubt" : "claim" },
      ...withCitations(turn, chars.slice(claim.start, claim.end).join(""), claim)));
    at = claim.end;
  }
  out.push(chars.slice(at).join(""));
  return h("div", { class: "answer" }, ...out);
}

function renderVerdict(result) {
  const factual = result.claims.filter((c) => c.status !== "plain");
  const doubts = factual.filter((c) => c.status !== "supported");
  if (result.support === "uncited") {
    return [h("p", { class: "verdict check" }, "This answer cites no sources, so nothing in it could be checked.")];
  }
  if (!doubts.length) {
    const text = factual.length === 1 ? "This sentence matches its source." : `All ${factual.length} sentences match their sources.`;
    return [h("p", { class: "verdict good" }, text)];
  }
  return [
    h("p", { class: "verdict check" }, `${doubts.length} of ${count(factual.length, "sentence")} ${doubts.length === 1 ? "needs" : "need"} a closer look.`),
    h("ul", { class: "doubts" }, ...[...new Set(doubts.map((c) => c.note))].map((note) => h("li", {}, note))),
  ];
}

function renderTools(turn) {
  const send = async (verdict, button) => {
    const cited = turn.hits.filter((hit) => turn.result.citations.includes(hit.rank));
    try {
      await call("/api/feedback", asJSON({
        verdict, message: turn.question, answer: turn.result.answer || turn.result.reason,
        citation_ids: cited.map((hit) => hit.id),
      }));
      for (const b of buttons) b.setAttribute("aria-pressed", String(b === button));
      note.textContent = "Saved.";
    } catch (error) {
      note.textContent = error.message;
    }
  };
  const make = (verdict, label) => h("button", {
    class: "link", type: "button", "aria-pressed": "false", onclick: (e) => send(verdict, e.currentTarget),
  }, label);
  const buttons = [make("up", "Helpful"), make("down", "Wrong")];
  const note = h("span", { role: "status" });
  const sources = turn.result.refused && turn.hits.length
    ? h("button", { class: "link", type: "button", onclick: (e) => openSource(turn, 1, null, e.currentTarget) }, "Show the closest passages")
    : null;
  return h("div", { class: "tools" }, sources, ...buttons, note);
}

function follow() {
  const box = $("scroll");
  box.scrollTop = box.scrollHeight;
}

async function ask(question) {
  question = question.trim();
  if (!question || running) return;
  $("welcome").hidden = true;
  $("clear").hidden = false;

  // Only finished turns go into the history, so a failed one can't confuse the next answer.
  const history = turns.filter((t) => t.result).slice(-10).flatMap((t) => [
    { role: "user", content: t.question },
    { role: "assistant", content: t.result.answer || t.result.reason },
  ]);
  const live = h("div", { class: "answer waiting" }, "Searching the documents");
  const body = h("div", { "aria-live": "polite", "aria-busy": "true" }, live);
  const turn = { question, hits: [], result: null, node: h("article", { class: "turn" }, h("h2", {}, question), body) };
  turns.push(turn);
  $("turns").append(turn.node);
  follow();

  running = new AbortController();
  $("send").textContent = "Stop";
  let text = "";
  let failure = null;
  try {
    for await (const event of events("/api/chat", { message: question, history }, running.signal)) {
      if (event.type === "retrieval") {
        turn.hits = event.hits;
        live.textContent = "Reading the passages";
      } else if (event.type === "token") {
        text += event.text;
        live.classList.remove("waiting");
        live.replaceChildren(...withCitations(turn, text, null));
        follow();
      } else if (event.type === "done") {
        turn.result = event;
      } else if (event.type === "error") {
        failure = event.message;
      }
    }
    if (!turn.result && !failure) failure = "The connection closed before the answer was finished.";
  } catch (error) {
    failure = error.name === "AbortError" ? "Stopped." : error.message;
  }
  running = null;
  $("send").textContent = "Ask";

  if (turn.result?.refused) {
    body.replaceChildren(h("div", { class: "answer refusal" }, h("strong", {}, "Not in the documents"), turn.result.reason), renderTools(turn));
  } else if (turn.result) {
    body.replaceChildren(renderAnswer(turn), ...renderVerdict(turn.result), renderTools(turn));
    // On a wide screen there is room to show the evidence straight away.
    const first = body.querySelector(".cite");
    if (first && !narrow.matches) first.click();
  } else {
    if (!text) live.remove();
    body.append(h("p", { class: "failed" }, failure), h("button", { class: "link", type: "button", onclick: () => retry(turn) }, "Ask again"));
  }
  body.setAttribute("aria-busy", "false");
  follow();
}

function retry(turn) {
  if (running) return;
  turns.splice(turns.indexOf(turn), 1);
  turn.node.remove();
  ask(turn.question);
}

function startOver() {
  running?.abort();
  turns.length = 0;
  $("turns").replaceChildren();
  $("welcome").hidden = false;
  $("clear").hidden = true;
  $("source-full").hidden = true;
  $("source-empty").hidden = false;
  $("question").focus();
}

// -- the source page ---------------------------------------------------------

let opener = null;

function ordinal(n) {
  const end = n % 100 >= 11 && n % 100 <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] ?? "th";
  return `${n}${end}`;
}

function howFound(hit) {
  const ways = [];
  if (hit.keyword_rank) ways.push(`${ordinal(hit.keyword_rank)} by keywords`);
  if (hit.vector_rank) ways.push(`${ordinal(hit.vector_rank)} by similarity`);
  return `Ranked ${ways.join(" and ")}`;
}

function marked(text, ranges) {
  const chars = Array.from(text);
  const out = [];
  let at = 0;
  for (const { start, end } of [...ranges].sort((a, b) => a.start - b.start)) {
    if (end <= at) continue;
    const from = Math.max(at, start);
    out.push(chars.slice(at, from).join(""), h("mark", { class: "fresh" }, chars.slice(from, end).join("")));
    at = end;
  }
  out.push(chars.slice(at).join(""));
  return out;
}

function openSource(turn, rank, claim, from) {
  const hit = turn.hits.find((x) => x.rank === rank);
  if (!hit) return;
  for (const cite of document.querySelectorAll('.turn .cite[aria-pressed="true"]')) cite.setAttribute("aria-pressed", "false");
  if (from?.classList.contains("cite")) from.setAttribute("aria-pressed", "true");

  const cited = turn.result?.citations ?? [];
  const claims = claim ? [claim] : turn.result?.claims ?? [];
  const ranges = claims.flatMap((c) => c.evidence).filter((e) => e.rank === rank);

  $("picker").replaceChildren(...turn.hits.map((x) => h("button", {
    type: "button", class: cited.includes(x.rank) ? "cited" : "",
    "aria-pressed": String(x.rank === rank),
    "aria-label": `Passage ${x.rank}, ${x.file}${cited.includes(x.rank) ? ", cited" : ""}`,
    title: x.file,
    onclick: () => { openSource(turn, x.rank, null, null); $("picker").children[turn.hits.indexOf(x)]?.focus(); },
  }, String(x.rank))));
  $("page").replaceChildren(
    h("header", {},
      h("h2", {}, hit.section || hit.file),
      h("p", { class: "where" }, `${hit.file}, page ${hit.page}`),
      h("p", { class: "how" }, howFound(hit))),
    h("div", { class: "text" }, ...marked(hit.text, ranges)),
  );
  $("source-empty").hidden = true;
  $("source-full").hidden = false;
  $("page").scrollTop = 0;
  const mark = $("page").querySelector("mark");
  if (mark) $("page").scrollTop = Math.max(0, mark.offsetTop - $("page").offsetTop - $("page").clientHeight / 3);
  if (narrow.matches && !$("source").classList.contains("open")) {
    opener = from;
    $("source").classList.add("open");
    $("source").focus();
  }
}

function closeSource() {
  if (!$("source").classList.contains("open")) return;
  $("source").classList.remove("open");
  opener?.focus();
}

// -- documents ---------------------------------------------------------------

const size = (bytes) => (bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1048576).toFixed(1)} MB`);

function note(text, kind) {
  const item = h("li", { class: kind }, text);
  $("notes").append(item);
  return item;
}

async function loadDocuments() {
  try {
    const files = await getJSON("/api/documents");
    $("document-table").hidden = !files.length;
    $("document-rows").replaceChildren(...files.map((f) => h("tr", {},
      h("td", {}, f.file), h("td", { class: "num" }, String(f.pages)),
      h("td", { class: "num" }, String(f.passages)), h("td", { class: "num" }, size(f.bytes)))));
  } catch (error) {
    $("notes").replaceChildren();
    note(error.message, "bad");
  }
}

async function upload(files) {
  $("notes").replaceChildren();
  $("choose").disabled = true;
  for (const file of files) {
    const item = note(`Adding ${file.name}`);
    const form = new FormData();
    form.append("file", file);
    try {
      const report = await getJSON("/api/upload", { method: "POST", body: form });
      item.textContent = report.errors.length ? report.errors.join(" ") : `Added ${report.file}`;
      item.className = report.errors.length ? "bad" : "ok";
    } catch (error) {
      item.textContent = `${file.name} was not added. ${error.message}`;
      item.className = "bad";
    }
  }
  $("choose").disabled = false;
  loadDocuments();
  loadStatus();
}

async function rescan() {
  $("notes").replaceChildren();
  $("rescan").disabled = true;
  const item = note("Rescanning the folder");
  try {
    const r = await getJSON("/api/ingest", { method: "POST" });
    const changes = [r.files_indexed && `${count(r.files_indexed, "file")} read`, r.files_removed && `${r.files_removed} removed`].filter(Boolean);
    item.textContent = changes.length ? `Done: ${changes.join(", ")}.` : "Nothing has changed.";
    item.className = "ok";
    for (const error of r.errors) note(error, "bad");
  } catch (error) {
    item.textContent = error.message;
    item.className = "bad";
  }
  $("rescan").disabled = false;
  loadDocuments();
  loadStatus();
}

// -- evaluation --------------------------------------------------------------

const SPLITS = { dev: "Development", holdout: "Held out", feedback: "From feedback", all: "Questions" };
const share = (value) => (value === null ? "none" : `${Math.round(value * 100)}%`);

function scoreRow(name, s) {
  return h("tr", {}, h("td", {}, `${name} (${s.total})`),
    ...[s.correct, s.answers_correct, s.refusals_correct, s.source_found].map((v) => h("td", { class: "num" }, share(v))));
}

function resultRow(row) {
  const why = row.error ?? (row.refused ? "Refused." : row.answer);
  const expected = row.correct ? "" : row.should_refuse ? " It should have refused." : row.refused ? " The answer is in the documents." : " This isn't the expected answer.";
  return h("li", { class: row.correct ? "" : "wrong" },
    h("span", { class: "mark" }, row.correct ? "Right" : "Wrong"),
    h("div", {}, h("div", {}, row.question), h("div", { class: "got" }, why + expected)));
}

async function evaluate() {
  $("run").disabled = true;
  $("scores").hidden = true;
  $("results").replaceChildren();
  $("progress").hidden = false;
  $("progress").value = 0;
  $("run-note").textContent = "";
  try {
    for await (const event of events("/api/eval/run", {})) {
      if (event.type === "row") {
        $("progress").value = event.done / event.total;
        $("results").append(resultRow(event.row));
      } else if (event.type === "summary") {
        const parts = Object.entries(event.splits).map(([name, s]) => scoreRow(SPLITS[name] ?? name, s));
        $("score-rows").replaceChildren(...(parts.length > 1 ? parts : []), scoreRow("All", event));
        $("scores").hidden = false;
        $("results").prepend(...$("results").querySelectorAll(".wrong"));
        $("run-note").textContent = "Finished.";
      } else if (event.type === "error") {
        throw new Error(event.message);
      }
    }
  } catch (error) {
    $("run-note").textContent = error.message;
  }
  $("progress").hidden = true;
  $("run").disabled = false;
}

// -- wiring ------------------------------------------------------------------

const box = $("question");
const fit = () => {
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight}px`;
};
box.addEventListener("input", fit);
box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!running) $("composer").requestSubmit();
  }
});
$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) return running.abort();
  const question = box.value;
  if (!question.trim()) return box.focus();
  box.value = "";
  fit();
  ask(question);
});
$("clear").addEventListener("click", startOver);
$("close").addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => event.key === "Escape" && closeSource());
document.addEventListener("click", (event) => {
  if ($("source").classList.contains("open") && !event.target.closest(".source, .cite, .tools")) closeSource();
}, true);
$("choose").addEventListener("click", () => $("files").click());
$("files").addEventListener("change", async (event) => {
  await upload([...event.target.files]);
  event.target.value = "";
});
for (const type of ["dragenter", "dragover"]) {
  $("drop").addEventListener(type, (event) => { event.preventDefault(); $("drop").classList.add("over"); });
}
for (const type of ["dragleave", "drop"]) {
  $("drop").addEventListener(type, () => $("drop").classList.remove("over"));
}
// A file dropped outside the target would otherwise replace the page.
for (const type of ["dragover", "drop"]) window.addEventListener(type, (event) => event.preventDefault());
$("drop").addEventListener("drop", (event) => upload([...event.dataTransfer.files]));
$("rescan").addEventListener("click", rescan);
$("run").addEventListener("click", evaluate);
window.addEventListener("hashchange", showView);

showView();
loadStatus();
