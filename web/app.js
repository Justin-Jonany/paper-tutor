"use strict";
const $ = (id) => document.getElementById(id);
const log = $("log"), panel = $("panel");
let messages = [], busy = false, ctrl = null, toolLog = [], lastCtx = null, qCount = 0;

// ---- rendering -------------------------------------------------------------
const MATH = [
  [/\$\$([\s\S]+?)\$\$/g, true], [/\\\[([\s\S]+?)\\\]/g, true],
  [/\\\(([\s\S]+?)\\\)/g, false], [/(?<![\\$\w])\$(?!\s)([^$\n]+?)(?<!\s)\$(?![\d$])/g, false],
];
function renderMarkdown(src) {
  const store = [];
  let s = src;
  for (const [rx, display] of MATH) {
    s = s.replace(rx, (_, tex) => { store.push([tex, display]); return `@@M${store.length - 1}@@`; });
  }
  let html = DOMPurify.sanitize(marked.parse(s, { gfm: true, breaks: false }));
  return html.replace(/@@M(\d+)@@/g, (m, i) => {
    if (!store[+i]) return m;
    const [tex, display] = store[+i];
    try { return katex.renderToString(tex.trim(), { displayMode: display, throwOnError: false, output: "html" }); }
    catch { return DOMPurify.sanitize(tex); }
  });
}
const NUM = /(?:(?<![\w.])[+\-\u2212])?(?<![\d.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:%|[kKmM](?![A-Za-z]))?/g;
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
function addMsg(cls, text) {
  const d = document.createElement("div"); d.className = "msg " + cls;
  if (text != null) d.textContent = text;
  log.append(d); log.scrollTop = log.scrollHeight; return d;
}

// ---- panel -----------------------------------------------------------------
const fmt = (n) => (n ?? 0).toLocaleString();
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function drawPanel(done) {
  const c = lastCtx;
  if (!c) return;
  const pct = (a, b) => Math.min(100, (a / b) * 100).toFixed(1);
  let h = `<h2>What Qwen sees</h2>`;
  h += `<div>Fixed prompt (measured with the engine's /tokenize): <b>${fmt(c.fixed_tokens)}</b> of ${fmt(c.fixed_limit)} allowed</div>
    <div class="bar ${c.fixed_tokens > c.fixed_limit ? "over" : ""}"><i style="width:${pct(c.fixed_tokens, c.fixed_limit)}%"></i></div>`;
  const total = c.fixed_tokens + c.history_tokens;
  h += `<div>Fixed + conversation: <b>${fmt(total)}</b> of ${fmt(c.ctx)} context</div>
    <div class="bar"><i style="width:${pct(total, c.ctx)}%"></i></div>`;
  if (done && done.prompt_tokens != null)
    h += `<div class="mut">Engine's last prompt size: ${fmt(done.prompt_tokens)} (includes chat-template markup and tool results), ${fmt(done.completion_tokens)} generated</div>`;
  h += `<h3>Files and text loaded, in order</h3><table class="f">`;
  for (const it of c.items) {
    const cls = it.status === "missing" || it.status === "error" ? "missing" : it.status === "dropped" ? "dropped" : it.status === "search-only" ? "so" : "";
    const label = it.status === "error" ? "UNREADABLE: " + esc(it.reason || "") : it.status === "missing" ? "MISSING" : it.status === "search-only" ? "search only" : it.status === "dropped" ? "dropped" : "loaded";
    h += `<tr class="${cls}"><td>${esc(it.name)}</td><td>${label}</td><td class="n">${it.status === "loaded" || it.status === "dropped" ? fmt(it.tokens) : ""}</td></tr>`;
  }
  h += `</table>`;
  if (c.dropped.length) {
    h += `<h3 class="dropped">Dropped from the prompt</h3><ul>` +
      c.dropped.map((d) => `<li>${esc(d.name.replace("paper: ", ""))} (${fmt(d.tokens)} tokens) &mdash; ${esc(d.reason)}</li>`).join("") +
      `</ul><div class="mut">Qwen is told these are missing and can read them with read_section.</div>`;
  }
  if (c.dropped_turns.length) {
    h += `<h3 class="dropped">Oldest turns dropped to fit</h3><ul>` +
      c.dropped_turns.map((d) => `<li>${d.role}: &ldquo;${esc(d.preview)}&hellip;&rdquo; (${fmt(d.tokens)} tokens)</li>`).join("") + `</ul>`;
  }
  h += `<div class="mut">Conversation kept: ${c.kept_messages} message(s), ${fmt(c.history_tokens)} tokens.</div>`;
  h += `<h3>Tool calls (${toolLog.length})</h3>`;
  if (!toolLog.length) h += `<div class="mut">None yet.</div>`;
  for (const t of toolLog) {
    h += `<details><summary>Q${t.q} #${t.n} <b>${esc(t.name)}</b>(${esc(JSON.stringify(t.args))}) &mdash; ${fmt(t.tokens)} tokens${t.cut ? ' <span class="cut">CUT</span>' : ""}</summary><pre>${esc(t.result)}</pre></details>`;
  }
  panel.innerHTML = h;
}

// ---- chat ------------------------------------------------------------------
function setBusy(b) { busy = b; $("send").disabled = b; $("stop").disabled = !b; $("paper").disabled = b; }

async function ask(text) {
  messages.push({ role: "user", content: text });
  addMsg("user", text);
  const bubble = addMsg("bot"); let cur = "", chips = null, raf = 0;
  const paint = () => { raf = 0; bubble.innerHTML = ""; if (chips) bubble.append(chips); const d = document.createElement("div"); d.innerHTML = renderMarkdown(cur); bubble.append(d); log.scrollTop = log.scrollHeight; };
  const schedule = () => { if (!raf) raf = requestAnimationFrame(paint); };
  qCount++; const q = qCount;
  setBusy(true); ctrl = new AbortController();
  let finished = false, stopped = false, doneEv = null;
  try {
    const r = await fetch("/api/chat", { method: "POST", signal: ctrl.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ paper: $("paper").value, messages, extra_sources: toolLog.map((t) => t.result) }) });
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
          lastCtx = ev; drawPanel(null);
          if (ev.dropped_turns.length) addMsg("note", `Qwen no longer sees the ${ev.dropped_turns.length} oldest message(s): the context is full. Details are in the panel.`);
          if (ev.items.some((x) => x.status === "missing" || x.status === "error")) addMsg("note", "Some notes files are MISSING or unreadable and were not loaded. See the panel.");
        } else if (ev.type === "token") { cur += ev.text; schedule(); }
        else if (ev.type === "tool_break") { cur = ""; }
        else if (ev.type === "replace") { cur = ev.text; schedule(); }
        else if (ev.type === "tool_call") {
          toolLog.push({ q, ...ev });
          chips ??= document.createElement("div");
          const c = document.createElement("span"); c.className = "chip";
          c.textContent = `${ev.name}(${Object.values(ev.args || {}).join(", ")})${ev.cut ? " [cut]" : ""}`; chips.append(c);
          drawPanel(null); schedule();
        } else if (ev.type === "error") { addMsg("err", "Error: " + ev.message); }
        else if (ev.type === "done") { doneEv = ev; finished = true; }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") stopped = true; else addMsg("err", "Error: " + e.message);
  } finally {
    if (raf) cancelAnimationFrame(raf);
    paint();
    if (doneEv) {
      underline(bubble, doneEv.unverified);
      if (doneEv.unverified.length) { const n = document.createElement("div"); n.className = "cut"; n.textContent = `Underlined numbers were not found in the notes or paper: ${doneEv.unverified.join(", ")}`; bubble.append(n); }
      if (doneEv.truncated) { const n = document.createElement("div"); n.className = "cut"; n.textContent = "Answer cut: the reply hit the length limit."; bubble.append(n); }
      drawPanel(doneEv);
    }
    if (stopped) { const n = document.createElement("div"); n.className = "cut"; n.textContent = "[stopped]"; bubble.append(n); }
    messages.push({ role: "assistant", content: (cur || "") + (stopped ? " [stopped]" : "") || "[no answer]" });
    if (!finished && !stopped && !cur) messages.pop(), messages.pop();   // failed turn: don't keep a dangling question
    setBusy(false); ctrl = null;
  }
}

function reset() {
  if (ctrl) ctrl.abort();
  messages = []; toolLog = []; lastCtx = null; qCount = 0;
  log.innerHTML = ""; panel.innerHTML = `<h2>What Qwen sees</h2><div class="mut">Ask a question to load the context.</div>`;
}
$("form").addEventListener("submit", (e) => { e.preventDefault(); const t = $("q").value.trim(); if (!t || busy) return; $("q").value = ""; ask(t); });
$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("form").requestSubmit(); } });
$("stop").addEventListener("click", () => ctrl && ctrl.abort());
$("new").addEventListener("click", reset);
$("paper").addEventListener("change", reset);

// The select lists the ready papers; the real library screen comes later. While some are
// still being read the list is asked for again, adding what has become ready.
async function loadPapers() {
  const ps = await (await fetch("/api/papers")).json();
  const have = new Set([...$("paper").options].map((o) => o.value));
  for (const p of ps) {
    if (p.state !== "ready" || have.has(p.id)) continue;
    const o = document.createElement("option"); o.value = p.id; o.textContent = p.title || p.id; $("paper").append(o);
  }
  const waiting = ps.filter((p) => p.state === "queued" || p.state === "parsing").length;
  const failed = ps.filter((p) => p.state === "failed").length;
  const note = [];
  if (!ps.length) note.push("No papers yet. Add some with: python library.py add file.pdf");
  if (waiting) note.push(`${waiting} paper(s) still being read`);
  if (failed) note.push(`${failed} paper(s) could not be read`);
  $("libnote").textContent = note.join(". ");
  if (waiting) setTimeout(() => loadPapers().catch(() => {}), 3000);
}

(async function init() {
  await loadPapers();
  const health = async () => {
    try { const h = await (await fetch("/api/health")).json(); $("engine").textContent = h.engine === "ok" ? `engine ${h.url} ok, context ${fmt(h.ctx)}` : `engine DOWN (${h.url})`; }
    catch { $("engine").textContent = "tutor server not reachable"; }
  };
  health(); setInterval(health, 15000);
})();
