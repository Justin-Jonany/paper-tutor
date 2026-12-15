// The chat: rendering, the "What the model sees" panel, streaming, and one in-memory conversation per paper.
import { $, esc, fmt } from "./util.js";
import { initComposer } from "./composer.js";

const log = $("log"), panel = $("panel"), jump = $("jump");
const EMPTY_PANEL = `<h2>What the model sees</h2><div class="mut">Ask a question to load the context.</div>`;

// ---- rendering -------------------------------------------------------------
const MATH = [
  [/\$\$([\s\S]+?)\$\$/g, true], [/\\\[([\s\S]+?)\\\]/g, true],
  [/\\\(([\s\S]+?)\\\)/g, false], [/(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\d$])/g, false],
];
// Answers are untrusted: links open in a new tab (the conversations live in this one) and never carry the opener.
DOMPurify.addHook("afterSanitizeAttributes", (n) => {
  if (n.tagName === "A" && n.hasAttribute("href")) { n.setAttribute("target", "_blank"); n.setAttribute("rel", "noopener noreferrer"); }
});
function renderMarkdown(src) {
  const store = [];
  let s = src;
  for (const [rx, display] of MATH) {
    s = s.replace(rx, (_, tex) => { store.push([tex, display]); return `@@M${store.length - 1}@@`; });
  }
  const html = marked.parse(s, { gfm: true, breaks: false });
  // Put the math in first and sanitise the whole string last, so nothing KaTeX or the model wrote skips the sanitiser.
  // Only text between tags is touched: a placeholder inside an attribute (a link's address or title) stays as it is,
  // because KaTeX's markup would break out of the attribute's quotes.
  const withMath = html.split(/(<[^>]*>)/).map((part) => part.startsWith("<") ? part : part.replace(/@@M(\d+)@@/g, (m, i) => {
    if (!store[+i]) return m;
    const [tex, display] = store[+i];
    try { return katex.renderToString(tex.trim(), { displayMode: display, throwOnError: false, output: "html" }); }
    catch { return esc(tex); }
  })).join("");
  // No images: an answer has no use for one, and a remote one would make the page fetch whatever address the model wrote.
  return DOMPurify.sanitize(withMath, { FORBID_TAGS: ["img"] });
}
const NUM = /(?:(?<![\w.])[+\-−])?(?<![\d.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:%|[kKmM](?![A-Za-z]))?/g;
function underline(root, bad) {
  const set = new Set(bad);   // the exact text the server flagged
  if (!set.size) return;
  const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => n.parentElement.closest(".katex") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
  const nodes = []; while (w.nextNode()) nodes.push(w.currentNode);
  for (const n of nodes) {
    const t = n.nodeValue; let last = 0, hit = false; const frag = document.createDocumentFragment();
    for (const m of t.matchAll(NUM)) {
      // list markers like "1." at the start of a line are not claims (tutor.py skips them too)
      if (!set.has(m[0])) continue;
      frag.append(t.slice(last, m.index));
      const u = document.createElement("u"); u.className = "unv";
      u.title = "Not found in the notes or paper (this does not prove it is in the right place)"; u.textContent = m[0];
      frag.append(u); last = m.index + m[0].length; hit = true;
    }
    if (hit) { frag.append(t.slice(last)); n.replaceWith(frag); }
  }
}

// ---- conversations: one per paper, kept for the life of the page ------------------
const convs = new Map();
let cur = null;        // the conversation on screen
let paper = null;      // the library entry of the open paper, or null
let libLoaded = false; // the paper list has arrived at least once
let pending = false;   // Enter pressed before it did
let busy = null;       // the conversation whose answer is streaming
let ctrl = null;
let follow = true;     // stay at the bottom while tokens arrive: only if the reader was there

function conv(id) {
  if (!convs.has(id)) {
    const el = document.createElement("div"); el.className = "conv";
    convs.set(id, { id, el, messages: [], toolLog: [], lastCtx: null, done: null, qCount: 0, gen: 0, follow: true, top: 0 });
  }
  return convs.get(id);
}

function addMsg(c, cls, text) {
  const d = document.createElement("div"); d.className = "msg " + cls;
  if (text != null) d.textContent = text;
  c.el.append(d);
  if (c === cur && cls === "user") follow = true;   // a new question brings the reader back to the bottom
  stick(c);
  return d;
}

// ---- following the bottom ---------------------------------------------------------
const atBottom = () => log.scrollHeight - log.scrollTop - log.clientHeight <= 16;
function stick(c) {
  if (c !== cur) return;
  if (follow) log.scrollTop = log.scrollHeight;
  syncJump();
}
function syncJump() { jump.hidden = atBottom(); }
log.addEventListener("scroll", () => { follow = atBottom(); syncJump(); });
jump.addEventListener("click", () => { follow = true; log.scrollTop = log.scrollHeight; syncJump(); $("q").focus(); });

// ---- panel -------------------------------------------------------------------------
function drawPanel(c) {
  if (c !== cur) return;
  const x = c.lastCtx, done = c.done;
  if (!x) { panel.innerHTML = EMPTY_PANEL; return; }
  const pct = (a, b) => Math.min(100, (a / b) * 100).toFixed(1);
  let h = `<h2>What the model sees</h2>`;
  h += `<div>Fixed prompt (measured with the engine's /tokenize): <b>${fmt(x.fixed_tokens)}</b> of ${fmt(x.fixed_limit)} allowed</div>
    <div class="bar ${x.fixed_tokens > x.fixed_limit ? "over" : ""}"><i style="width:${pct(x.fixed_tokens, x.fixed_limit)}%"></i></div>`;
  const total = x.fixed_tokens + x.history_tokens;
  h += `<div>Fixed + conversation: <b>${fmt(total)}</b> of ${fmt(x.ctx)} context</div>
    <div class="bar"><i style="width:${pct(total, x.ctx)}%"></i></div>`;
  if (done && done.prompt_tokens != null)
    h += `<div class="mut">Engine's last prompt size: ${fmt(done.prompt_tokens)} (includes chat-template markup and tool results), ${fmt(done.completion_tokens)} generated</div>`;
  h += `<h3>Files and text loaded, in order</h3><table class="f">`;
  for (const it of x.items) {
    const cls = it.status === "missing" || it.status === "error" ? "missing" : it.status === "dropped" ? "dropped" : it.status === "search-only" ? "so" : "";
    const label = it.status === "error" ? "UNREADABLE: " + esc(it.reason || "") : it.status === "missing" ? "MISSING" : it.status === "search-only" ? "search only" : it.status === "dropped" ? "dropped" : "loaded";
    h += `<tr class="${cls}"><td>${esc(it.name)}</td><td>${label}</td><td class="n">${it.status === "loaded" || it.status === "dropped" ? fmt(it.tokens) : ""}</td></tr>`;
  }
  h += `</table>`;
  if (x.dropped.length) {
    h += `<h3 class="dropped">Dropped from the prompt</h3><ul>` +
      x.dropped.map((d) => `<li>${esc(d.name.replace("paper: ", ""))} (${fmt(d.tokens)} tokens) &mdash; ${esc(d.reason)}</li>`).join("") +
      `</ul><div class="mut">The model is told these are missing and can read them with read_section.</div>`;
  }
  if (x.dropped_turns.length) {
    h += `<h3 class="dropped">Oldest turns dropped to fit</h3><ul>` +
      x.dropped_turns.map((d) => `<li>${esc(d.role)}: &ldquo;${esc(d.preview)}&hellip;&rdquo; (${fmt(d.tokens)} tokens)</li>`).join("") + `</ul>`;
  }
  h += `<div class="mut">Conversation kept: ${x.kept_messages} message(s), ${fmt(x.history_tokens)} tokens.</div>`;
  h += `<h3>Tool calls (${c.toolLog.length})</h3>`;
  if (!c.toolLog.length) h += `<div class="mut">None yet.</div>`;
  for (const t of c.toolLog) {
    h += `<details><summary>Q${t.q} #${t.n} <b>${esc(t.name)}</b>(${esc(JSON.stringify(t.args))}) &mdash; ${fmt(t.tokens)} tokens${t.cut ? ' <span class="cut">CUT</span>' : ""}</summary><pre>${esc(t.result)}</pre></details>`;
  }
  panel.innerHTML = h;
}

function showTab(name) {
  const ctx = name === "ctx";
  panel.hidden = !ctx;
  $("tab-ctx").setAttribute("aria-pressed", String(ctx));
  $("tab-chat").setAttribute("aria-pressed", String(!ctx));
  if (!ctx) $("q").focus();
}

// ---- what the box and buttons allow -----------------------------------------------
function controls() {
  let off = false, reason = "";
  if (libLoaded && !paper) { off = true; reason = "Open a paper from the library to ask about it."; }
  else if (paper && paper.state !== "ready") {
    off = true;
    reason = paper.state === "failed" ? "This paper could not be read, so there is nothing to ask about. Delete it and add it again."
      : "This paper is still being read. You can read the PDF now; the chat opens when it is ready.";
  }
  const other = busy && busy !== cur;
  if (!off && other) reason = "Another answer is still being written (for a different paper). Wait for it or press Stop.";
  $("q").disabled = off;
  $("q").placeholder = off ? reason : "Ask about the paper. Enter sends, Shift+Enter adds a line.";
  $("send").disabled = off || !!busy;
  $("stop").disabled = !busy;
  $("chat-reason").textContent = reason;
  $("chat-reason").hidden = !reason;
  $("chat-title").textContent = paper ? paper.title || paper.id : "";
  $("new").disabled = !paper;
  if (pending && libLoaded) {
    pending = false;
    if (!off && !busy && $("q").value.trim()) $("form").requestSubmit();
  }
}

// ---- asking -------------------------------------------------------------------------
async function ask(c, text) {
  c.messages.push({ role: "user", content: text });
  addMsg(c, "user", text);
  const bubble = addMsg(c, "bot"); let acc = "", chips = null, raf = 0;
  const paint = () => {
    raf = 0; bubble.innerHTML = ""; if (chips) bubble.append(chips);
    const d = document.createElement("div"); d.innerHTML = renderMarkdown(acc); bubble.append(d); stick(c);
  };
  const schedule = () => { if (!raf) raf = requestAnimationFrame(paint); };
  c.qCount++; const q = c.qCount, gen = c.gen;
  busy = c; controls(); ctrl = new AbortController();
  let finished = false, stopped = false, doneEv = null;
  try {
    const r = await fetch("/api/chat", { method: "POST", signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper: c.id, messages: c.messages, extra_sources: c.toolLog.map((t) => t.result) }) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || "HTTP " + r.status);
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith("data: ")) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "context") {
          c.lastCtx = ev; drawPanel(c);
          if (ev.dropped_turns.length) addMsg(c, "note", `The model no longer sees the ${ev.dropped_turns.length} oldest message(s): the context is full. Details are in the panel.`);
          if (ev.items.some((x) => x.status === "missing" || x.status === "error")) addMsg(c, "note", "Some notes files are MISSING or unreadable and were not loaded. See the panel.");
        } else if (ev.type === "token") { acc += ev.text; schedule(); }
        else if (ev.type === "tool_break") { acc = ""; }
        else if (ev.type === "replace") { acc = ev.text; schedule(); }
        else if (ev.type === "tool_call") {
          c.toolLog.push({ q, ...ev });
          chips ??= document.createElement("div");
          const chip = document.createElement("span"); chip.className = "chip";
          chip.textContent = `${ev.name}(${Object.values(ev.args || {}).join(", ")})${ev.cut ? " [cut]" : ""}`; chips.append(chip);
          drawPanel(c); schedule();
        } else if (ev.type === "error") { addMsg(c, "err", "Error: " + ev.message); }
        else if (ev.type === "done") { doneEv = ev; finished = true; }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") stopped = true; else addMsg(c, "err", "Error: " + e.message);
  } finally {
    if (raf) cancelAnimationFrame(raf);
    paint();
    if (doneEv) {
      underline(bubble, doneEv.unverified);
      if (doneEv.unverified.length) { const n = document.createElement("div"); n.className = "cut"; n.textContent = `Underlined numbers were not found in the notes or paper: ${doneEv.unverified.join(", ")}`; bubble.append(n); }
      if (doneEv.truncated) { const n = document.createElement("div"); n.className = "cut"; n.textContent = "Answer cut: the reply hit the length limit."; bubble.append(n); }
      c.done = doneEv; drawPanel(c);
    }
    if (stopped) { const n = document.createElement("div"); n.className = "cut"; n.textContent = "[stopped]"; bubble.append(n); }
    if (c.gen === gen) {   // not when "New chat" cleared the conversation while this answer was still coming
      c.messages.push({ role: "assistant", content: (acc || "") + (stopped ? " [stopped]" : "") || "[no answer]" });
      if (!finished && !stopped && !acc) c.messages.pop(), c.messages.pop();   // failed turn: don't keep a dangling question
    }
    stick(c);
    busy = null; ctrl = null; controls();
    if (c === cur) $("q").focus();
  }
}

function reset() {
  if (!cur) return;
  if (busy === cur) ctrl.abort();
  Object.assign(cur, { messages: [], toolLog: [], lastCtx: null, done: null, qCount: 0, gen: cur.gen + 1 });
  cur.el.replaceChildren();
  panel.innerHTML = EMPTY_PANEL;
  follow = true; syncJump();
}

// ---- the app's side of it ---------------------------------------------------------------
function show(id) {
  if (cur) { cur.follow = follow; cur.top = log.scrollTop; }
  cur = id ? conv(id) : null;
  log.replaceChildren(...(cur ? [cur.el] : []));
  if (cur) { follow = cur.follow; log.scrollTop = follow ? log.scrollHeight : cur.top; }
  if (cur) drawPanel(cur); else panel.innerHTML = EMPTY_PANEL;
  syncJump();
}

export const chat = {
  // The open paper changed, or its entry did (queued -> parsing -> ready).
  setPaper(entry) {
    const changed = (entry?.id ?? null) !== (paper?.id ?? null);
    paper = entry || null;
    if (changed) show(paper?.id);
    controls();
  },
  // The library list has arrived: only now can a missing paper be told from one not yet known.
  libraryLoaded() { libLoaded = true; controls(); },
  // A paper was deleted: its conversation goes with it.
  drop(id) {
    const c = convs.get(id);
    if (c && busy === c) ctrl.abort();
    convs.delete(id);
    if (paper?.id === id) { paper = null; show(null); }
    controls();
  },
  hasConversation: (id) => !!convs.get(id)?.messages.length,
};

export function initChat() {
  const composer = initComposer(() => $("form").requestSubmit());
  $("form").addEventListener("submit", (e) => {
    e.preventDefault();
    const t = $("q").value.trim();
    if (!t || busy) return;
    if (!libLoaded) { pending = true; $("chat-reason").textContent = "The library is still loading; your question is sent as soon as it has."; $("chat-reason").hidden = false; return; }
    if (!cur || $("q").disabled) return;
    $("q").value = ""; composer.fit();
    ask(cur, t);
    $("q").focus();
  });
  $("stop").addEventListener("click", () => ctrl && ctrl.abort());
  $("new").addEventListener("click", reset);
  $("tab-chat").addEventListener("click", () => showTab("chat"));
  $("tab-ctx").addEventListener("click", () => showTab("ctx"));
  panel.innerHTML = EMPTY_PANEL;
  controls();
}
