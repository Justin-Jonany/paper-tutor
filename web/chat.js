// The chat: saved conversations (the server keeps them), rendering, streaming answers, the "What the model sees" panel.
// One answer is written at a time. Tokens are routed by the chat id and message id each stream event carries, so
// switching chat or paper while an answer streams never puts text in the wrong place.
import { $, esc, fmt, h } from "./util.js";
import { api, ApiError, q as enc } from "./api.js";
import { citationsLine, decorate, placeChips } from "./cite.js";
import { initComposer } from "./composer.js";
import { models } from "./models.js";
import { pictureMark, picturesLine } from "./picture.js";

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
  // The model's own markup is cleaned before the math goes in, so it cannot carry what KaTeX's output needs (classes,
  // styles) or what could cover the page: a fixed, full-screen element with a style attribute swallows every click, and
  // an answer is saved, so it would come back each time its chat opens. No images, video, audio or svg (which can
  // load an <image>): an answer has no use for them, and a remote one would make the page fetch whatever address the model wrote. No form controls either.
  const clean = DOMPurify.sanitize(html, { FORBID_TAGS: ["img", "style", "form", "input", "button", "textarea", "select", "svg", "video", "audio", "source", "track", "picture", "image"], FORBID_ATTR: ["style", "class", "id"] });
  // Put the math in next and sanitise the whole string last, so nothing KaTeX wrote skips the sanitiser.
  // Only text between tags is touched: a placeholder inside an attribute (a link's address or title) stays as it is,
  // because KaTeX's markup would break out of the attribute's quotes.
  const withMath = clean.split(/(<[^>]*>)/).map((part) => part.startsWith("<") ? part : part.replace(/@@M(\d+)@@/g, (m, i) => {
    if (!store[+i]) return m;
    const [tex, display] = store[+i];
    try { return katex.renderToString(tex.trim(), { displayMode: display, throwOnError: false, output: "html" }); }
    catch { return esc(tex); }
  })).join("");
  return DOMPurify.sanitize(withMath, { FORBID_TAGS: ["img", "image", "video", "audio", "source", "track", "picture"] });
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

// ---- state -------------------------------------------------------------------------
// cur: the chat on screen, {chat, messages (the path to its active leaf), byId}, or null for a new chat that is not
// saved yet (it is created with its first question).
const S = { paper: null, libLoaded: false, pending: false, list: [], cur: null, loading: null, seq: 0, unavailable: "", keepBox: false, boxKey: null };
const streams = new Map();     // answer id -> the stream writing it
const ctxs = new Map();        // chat id -> { ctx, done } of its last answer, for the panel
const drafts = new Map();      // what was typed and quoted per chat ("new:<paper>" before it exists)
const scrolls = new Map();     // chat id -> { follow, top }
let busy = null;               // the stream being written (one at a time)
let follow = true;             // stay at the bottom while tokens arrive: only if the reader was there
let composer = null, listeners = [], syncTimer = 0;
let editing = null;            // {id, parent, saved}: a question being rewritten

const EXPLAIN = "Explain this passage.";
const paperTitle = () => (S.paper ? S.paper.title || S.paper.id : "");
// While a chat is on its way, S.cur is still the old one but the box belongs to the arriving one (boxKey): a save in
// that gap must not file the emptied box under the old chat, which would delete its draft.
const draftKey = () => S.boxKey ?? (S.cur ? S.cur.chat.id : "new:" + (S.paper?.id ?? ""));
const changed = () => listeners.forEach((f) => f());

function adopt(view) {
  const c = { chat: view.chat, messages: view.messages, byId: new Map() };
  for (const m of c.messages) {
    c.byId.set(m.id, m);
    const s = streams.get(m.id);
    if (s) applyStream(m, s);   // a stream still running knows more than the file does
  }
  return c;
}
function applyStream(m, s) {
  m.content = s.acc; m.status = s.status;
  m.meta = { ...m.meta, tool_calls: s.tools, warnings: s.warnings, ...(s.citations ? { citations: s.citations } : {}), ...(s.error ? { error: s.error } : {}), ...(s.model ? { model: s.model } : {}),
    ...(s.pictures ? { context: { ...m.meta?.context, pictures: s.pictures } } : {}) };
}

// ---- following the bottom ---------------------------------------------------------
const atBottom = () => log.scrollHeight - log.scrollTop - log.clientHeight <= 16;
function stick() {
  if (follow) log.scrollTop = log.scrollHeight;
  syncJump();
}
function syncJump() { jump.hidden = atBottom(); }
log.addEventListener("scroll", () => { follow = atBottom(); syncJump(); });
jump.addEventListener("click", () => { follow = true; log.scrollTop = log.scrollHeight; syncJump(); $("q").focus(); });

// ---- panel -------------------------------------------------------------------------
function toolLog(c) {
  const out = [];
  let q = 0;
  for (const m of c?.messages || []) {
    if (m.role === "user") { q++; continue; }
    for (const t of m.meta?.tool_calls || []) out.push({ q, ...t });
  }
  return out;
}
// One line on what the saved paper state did for this question (papercache.py): text only, from the server's own words.
function paperStateLine(p) {
  if (p.restored && (p.used || p.tokens_reused == null))   // before the answer is done the engine has not said how much it reused
    return `Paper state restored from disk (${p.tokens_reused == null ? "" : fmt(p.tokens_reused) + " tokens, "}${p.seconds} s)`;
  return `Paper state: ${p.reason}`;
}
// One line on what the model holds: the paper itself, or an overview of it and who wrote the notes in it.
function modeLine(x) {
  if (x.mode !== "lean") return (x.dropped || []).length
    ? "The paper is in the prompt except the sections listed as left out; those are searched and read as needed."
    : "The paper itself is in the prompt.";
  const by = { claude: "summary and notes written by Claude", local: "summary and notes written by the local model" }[x.notes_by]
    || "overview made by code (the paper is not prepared)";
  return `Lean: the paper itself is not in the prompt, only an overview of it (${by}). The rest is searched and read as needed.`;
}
// One line about the open paper's tables (tablequeue.py): counts from the server, never table text.
function tablesLine(t) {
  if (t.done < t.total) return `Tables: ${t.done} of ${t.total} read from pictures so far. Until all are read the model sees the parser's text version of every table.`;
  const parts = [];
  if (t.replaced) parts.push(`${t.replaced} corrected`);
  if (t.same) parts.push(`${t.same} already right`);
  if (t.unchecked) parts.push(`${t.unchecked} not checkable`);
  if (t.merged) parts.push(`${t.merged} shown with the table above`);
  if (t.kept) parts.push(`${t.kept} kept as parsed${t.kept_why?.length ? ": " + t.kept_why.join(", ") : ""}`);
  return `Tables: ${t.total} read from pictures (${parts.join(", ")})`;
}
function drawPanel() {
  const c = S.cur;
  if (!c) { panel.innerHTML = EMPTY_PANEL; return; }
  const { ctx: x, done } = ctxs.get(c.chat.id) || {};
  const cited = c.messages.findLast((m) => m.role === "assistant")?.meta?.citations;
  const tools = toolLog(c);
  if (!x && !tools.length && !cited) { panel.innerHTML = EMPTY_PANEL; return; }
  const pct = (a, b) => Math.min(100, (a / b) * 100).toFixed(1);
  let html = `<h2>What the model sees</h2>`;
  if (cited) html += `<div class="mut" id="citations-state">${esc(citationsLine(cited))}</div>`;
  if (x) {
    if (x.mode) html += `<div id="context-mode">${esc(modeLine(x))}</div>`;
    html += `<div>Fixed prompt (measured with the engine's /tokenize): <b>${fmt(x.fixed_tokens)}</b> of ${fmt(x.fixed_limit)} allowed</div>
    <div class="bar ${x.fixed_tokens > x.fixed_limit ? "over" : ""}"><i style="width:${pct(x.fixed_tokens, x.fixed_limit)}%"></i></div>`;
    const total = x.fixed_tokens + x.history_tokens + (x.auto_search?.tokens || 0);
    html += `<div>Fixed + conversation: <b>${fmt(total)}</b> of ${fmt(x.ctx)} context</div>
    <div class="bar"><i style="width:${pct(total, x.ctx)}%"></i></div>`;
    if (done && done.prompt_tokens != null)
      html += `<div class="mut">Engine's last prompt size: ${fmt(done.prompt_tokens)} (includes chat-template markup and tool results), ${fmt(done.completion_tokens)} generated</div>`;
    const pcache = done?.paper_cache || x.paper_cache;
    if (pcache) html += `<div class="mut" id="paper-state">${esc(paperStateLine(pcache))}</div>`;
    if (x.tables?.total) html += `<div class="mut" id="tables-state">${esc(tablesLine(x.tables))}</div>`;
    if (x.pictures?.regions) html += `<div class="mut" id="pictures-state">${esc(picturesLine(x.pictures))}</div>`;
    html += `<h3>Files and text loaded, in order</h3><table class="f">`;
    for (const it of x.items) {
      const cls = it.status === "missing" || it.status === "error" ? "missing" : it.status === "dropped" ? "dropped" : it.status === "search-only" ? "so" : "";
      const label = it.status === "error" ? "UNREADABLE: " + esc(it.reason || "") : it.status === "missing" ? "MISSING" : it.status === "search-only" ? "search only" : it.status === "dropped" ? "dropped" : "loaded";
      html += `<tr class="${cls}"><td>${esc(it.name)}</td><td>${label}</td><td class="n">${it.status === "loaded" || it.status === "dropped" ? fmt(it.tokens) : ""}</td></tr>`;
    }
    html += `</table>`;
    if (x.dropped.length) {
      html += `<h3 class="dropped">Dropped from the prompt</h3><ul>` +
        x.dropped.map((d) => `<li>${esc(d.name.replace("paper: ", ""))} (${fmt(d.tokens)} tokens) &mdash; ${esc(d.reason)}</li>`).join("") +
        `</ul><div class="mut">The model is told these are missing and can read them with read_section.</div>`;
    }
    if (x.dropped_turns.length) {
      html += `<h3 class="dropped">Oldest turns dropped to fit</h3><ul>` +
        x.dropped_turns.map((d) => `<li>${esc(d.role)}: &ldquo;${esc(d.preview)}&hellip;&rdquo; (${fmt(d.tokens)} tokens)${d.reason ? " &mdash; " + esc(d.reason) : ""}</li>`).join("") + `</ul>`;
    }
    if (x.auto_search?.passages?.length) {
      html += `<h3>Found by the automatic search (${fmt(x.auto_search.tokens)} tokens)</h3><ul>` +
        x.auto_search.passages.map((p) => `<li>${esc(p.section)}${p.page ? `, page ${esc(p.page)}` : ""}${p.note ? ", with a note" : ""} (${fmt(p.tokens)} tokens)</li>`).join("") +
        `</ul><div class="mut">Added to your question for the model from ${x.mode === "lean" ? "the paper" : "sections that are not loaded"}; not part of what you wrote.</div>`;
    }
    html += `<div class="mut">Conversation kept: ${x.kept_messages} message(s), ${fmt(x.history_tokens)} tokens.</div>`;
  } else {
    html += `<div class="mut">The size of the prompt is shown after the next question.</div>`;
  }
  html += `<h3>Tool calls (${tools.length})</h3>`;
  if (!tools.length) html += `<div class="mut">None yet.</div>`;
  for (const t of tools) {
    html += `<details><summary>Q${t.q} #${t.n} <b>${esc(t.name)}</b>(${esc(JSON.stringify(t.args))}) &mdash; ${fmt(t.tokens)} tokens${t.cut ? ' <span class="cut">CUT</span>' : ""}</summary><pre>${esc(t.result)}</pre></details>`;
  }
  panel.innerHTML = html;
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
  if (S.libLoaded && !S.paper) { off = true; reason = "Open a paper from the library to ask about it."; }
  else if (S.paper && S.paper.state !== "ready") {
    off = true;
    reason = S.paper.state === "failed" ? "This paper could not be read, so there is nothing to ask about. Delete it and add it again."
      : "This paper is still being read. You can read the PDF now; the chat opens when it is ready.";
  } else if (S.paper && S.unavailable) { off = true; reason = "Saved chats are unavailable, so nothing can be asked: " + S.unavailable; }
  const other = busy && busy.chatId !== S.cur?.chat.id;
  if (!off && other) {
    reason = busy.paperId !== S.paper?.id
      ? "Another answer is still being written (for a different paper). Wait for it or press Stop."
      : "Another answer is still being written (in another chat of this paper). Wait for it or press Stop.";
  }
  $("q").disabled = off;
  $("q").placeholder = off ? reason : "Ask about the paper. Enter sends, Shift+Enter adds a line.";
  // Typing stays possible while a model loads; only sending waits.
  const noModel = off || other ? "" : models.blockReason();
  if (noModel) reason = noModel;
  $("send").disabled = off || !!busy || !!noModel;
  $("stop").disabled = !busy || !!busy.stopping;
  $("chat-reason").textContent = reason;
  $("chat-reason").hidden = !reason;
  $("chat-title").textContent = paperTitle();
  $("new").disabled = !S.paper || !S.cur;
  $("export").disabled = !S.cur?.messages.length;
  for (const b of log.querySelectorAll("button[data-needs-idle]")) b.disabled = !!busy || !!b.dataset.locked;
  if (S.pending && S.libLoaded) {
    S.pending = false;
    if (!off && !busy && $("q").value.trim()) $("form").requestSubmit();
  }
}
function flash(text) {
  $("chat-flash").textContent = text || "";
  $("chat-flash").hidden = !text;
}

// ---- messages on screen ------------------------------------------------------------
const rows = new Map();   // message id -> { row, bubble, state }, for the chat on screen

function attNode(c, a) {
  if (a.type === "region") {
    return h("figure", { class: "rg" },
      a.image ? h("img", { src: `/api/chats/${enc(c.chat.id)}/images/${enc(a.image)}`, alt: `The selected region of page ${a.page}` }) : null,
      h("figcaption", { text: `Region of page ${a.page}` + (a.picture ? ` · ${pictureMark(a.picture, a.picture_why)}` : "") }));
  }
  return h("blockquote", { class: "qt" }, h("span", { class: "qmeta", text: `Page ${a.page}` + (a.block_id ? ` · block ${a.block_id}` : "") }), h("div", { class: "qbody", text: a.text }));
}

function paintBot(m) {
  const r = rows.get(m.id);
  if (!r) return;
  const meta = m.meta || {}, warn = meta.warnings || [];
  const body = h("div");
  const checked = m.status === "generating" ? null : meta.citations;   // chips come when the answer has ended
  body.innerHTML = renderMarkdown(checked ? placeChips(m.content || "", checked.items || []) : m.content || "");
  if (checked) decorate(body, { checked, paperId: S.cur.chat.paper_id, repaint: () => { if (rows.get(m.id) === r) paintBot(m); } });
  const chips = (meta.tool_calls || []).length ? h("div", {}, ...meta.tool_calls.map((t) =>
    h("span", { class: "chip", text: `${t.name}(${Object.values(t.args || {}).join(", ")})${t.cut ? " [cut]" : ""}` }))) : null;
  r.bubble.replaceChildren(...(chips ? [chips] : []), body);
  for (const w of warn) {
    if (w.kind === "unverified_numbers") {
      underline(body, w.items || []);
      if (w.items?.length) r.bubble.append(h("div", { class: "cut", text: `Underlined numbers were not found in the notes or paper: ${w.items.join(", ")}` }));
    } else if (w.kind === "truncated") r.bubble.append(h("div", { class: "cut", text: "Answer cut: the reply hit the length limit." }));
  }
  const uncited = meta.citations?.uncited || [];
  const numbers = (list) => [...new Set(list.flatMap((u) => u.numbers))].join(", ");
  const own = uncited.filter((u) => !u.asked), theirs = uncited.filter((u) => u.asked === "not_in_paper");
  if (own.length) r.bubble.append(h("div", { class: "cut", text: `Underlined numbers were not found in the paper: ${numbers(own)}` }));
  if (theirs.length) r.bubble.append(h("div", { class: "mut", text: `From your question, not found in the paper: ${numbers(theirs)}` }));
  r.bubble.hidden = !m.content && m.status !== "generating" && m.status !== "complete";
  if (!m.content && m.status === "complete") r.bubble.append(h("div", { class: "mut", text: "[no answer]" }));
  drawState(m);
  stick();
}

// The line under a message: what happened to it, and what can be done with it.
function drawState(m) {
  const r = rows.get(m.id);
  if (!r) return;
  const kids = [];
  if (m.role === "assistant") {
    if (m.status === "partial") kids.push(h("span", { class: "badge warn", text: "Stopped early" + (m.meta?.error ? ": " + m.meta.error : "") }));
    else if (m.status === "error") kids.push(h("div", { class: "msg err", text: "Error: " + (m.meta?.error || "the answer could not be written") }));
    else if (m.status === "generating" && !streams.has(m.id)) kids.push(h("span", { class: "badge", text: "Still being written..." }));
  }
  for (const w of m.meta?.warnings || []) {
    if (w.kind === "history_trimmed") kids.push(h("div", { class: "msg note", text: `The model no longer sees the ${w.dropped_turns} oldest message(s): the context is full. Details are in the panel.` }));
    else if (w.kind === "notes_missing") kids.push(h("div", { class: "msg note", text: "Some notes files are MISSING or unreadable and were not loaded. See the panel." }));
  }
  const pics = m.role === "assistant" ? m.meta?.context?.pictures : null;
  if (pics?.regions && pics.sent < pics.regions) kids.push(h("div", { class: "msg note", text: picturesLine(pics) }));
  if (m.role === "assistant" && m.meta?.model?.label)
    kids.push(h("span", { class: "mmodel", title: "The model that wrote this answer", text: m.meta.model.label }));
  kids.push(...actions(m));
  r.state.replaceChildren(...kids);
  r.row.dataset.status = m.status;
}

// Buttons that start or change a turn are off while an answer is being written.
function idleButton(label, props, onclick) {
  const locked = props.locked || (S.cur?.messages.some((m) => m.status === "generating"));
  return h("button", { type: "button", "data-needs-idle": "1", ...(locked ? { "data-locked": "1", disabled: true } : {}), ...props.attrs, onclick }, label);
}
// "‹ 2 of 3 ›": the versions of a message, an edited question or a regenerated answer. Nothing is deleted, so each
// stays reachable.
function switcher(m) {
  const sib = m.siblings;
  if (!sib || sib.count < 2) return null;
  const go = (d) => () => switchTo(sib.ids[sib.position - 1 + d]);
  return h("span", { class: "sw", role: "group", "aria-label": "Versions of this message" },
    idleButton("‹", { locked: sib.position === 1, attrs: { "aria-label": "Previous version", class: "swp" } }, go(-1)),
    h("span", { class: "swn", text: `${sib.position} of ${sib.count}` }),
    idleButton("›", { locked: sib.position === sib.count, attrs: { "aria-label": "Next version", class: "swn-btn swx" } }, go(1)));
}
function actions(m) {
  const out = [];
  if (m.role === "user") {
    out.push(switcher(m), idleButton("Edit", { attrs: { class: "edit", title: "Rewrite this question; the answer to the old one is kept" } }, () => startEdit(m)));
  } else {
    out.push(idleButton("Regenerate", { attrs: { class: "regen", title: "Ask for another answer; this one is kept" } }, () => regenerate(m)), switcher(m));
  }
  return out.filter(Boolean);
}

function buildRow(c, m) {
  const user = m.role === "user";
  const row = h("div", { class: "mrow " + (user ? "user" : "bot"), "data-id": m.id });
  const bubble = h("div", { class: "msg " + (user ? "user" : "bot") });
  const state = h("div", { class: "mstate" });
  if (user) {
    bubble.textContent = m.content;
    const atts = m.meta?.attachments || [];
    if (atts.length) row.append(h("div", { class: "atts" }, ...atts.map((a) => attNode(c, a))));
  }
  row.append(bubble, state);
  rows.set(m.id, { row, bubble, state });
  return row;
}

function renderLog() {
  rows.clear();
  const c = S.cur;
  const kids = [];
  for (const m of c?.messages || []) {
    kids.push(buildRow(c, m));
  }
  log.replaceChildren(...kids);
  for (const m of c?.messages || []) {
    if (m.role === "assistant") paintBot(m); else drawState(m);
  }
  const sc = c && scrolls.get(c.chat.id);
  follow = sc ? sc.follow : true;
  log.scrollTop = follow ? log.scrollHeight : sc.top;
  syncJump();
  drawPanel();
  controls();
}

// ---- opening chats ------------------------------------------------------------------
function saveDraft() {
  if (!composer) return;
  const d = composer.snapshot();
  if (editing) d.editing = editing;   // the box then holds the edit; the draft before it is in `editing.draft`
  if (d.text || d.atts.length) drafts.set(draftKey(), d); else drafts.delete(draftKey());
  if (S.cur) scrolls.set(S.cur.chat.id, { follow, top: log.scrollTop });
}
function loadDraft() {
  const d = drafts.get(draftKey());
  // The box was emptied (or held text typed before any paper was open) when the paper changed, so whatever it
  // holds now is the reader's own, typed while the chats were still loading: it stays, and is never overwritten.
  if (S.keepBox && (!d || composer.hasContent())) { S.keepBox = false; return; }
  S.keepBox = false;
  setEditing(d?.editing || null);
  composer.restore(d);
}
// `e.draft` is what the box held before the edit began, put back if the reader cancels.
function setEditing(e) {
  editing = e;
  composer.notice(e ? "Editing a question: sending it adds a new branch; the old one stays." : "", () => {
    const back = editing.draft;
    setEditing(null);
    composer.restore(back);
    $("q").focus();
  });
}

async function loadList() {
  const seq = S.seq;
  try {
    const r = await api("GET", "/api/chats?paper=" + enc(S.paper.id));
    if (seq !== S.seq) return null;
    S.list = r.chats; S.unavailable = "";
  } catch (e) {
    if (seq !== S.seq) return null;
    S.list = []; S.unavailable = e.message;
  }
  changed();
  return S.list;
}
async function refreshList() {
  if (!S.paper) return;
  const seq = S.seq;
  try {
    const r = await api("GET", "/api/chats?paper=" + enc(S.paper.id));
    if (seq === S.seq) { S.list = r.chats; changed(); }
  } catch { /* the list stays as it was */ }
}

function showChat(view, keepBox) {
  S.boxKey = null;
  S.cur = view ? adopt(view) : null;
  if (!keepBox) loadDraft();
  renderLog();
  changed();
  if (S.cur?.messages.some((m) => m.status === "generating" && !streams.has(m.id))) scheduleSync();
}

// The paper changed: its most recent chat, or an empty new one. Nothing is erased.
function loadPaper() {
  const seq = ++S.seq;
  S.list = []; S.unavailable = "";
  S.cur = null; renderLog(); changed();
  if (!S.paper || S.paper.state !== "ready") { loadDraft(); return; }
  S.loading = (async () => {
    const list = await loadList();
    if (seq !== S.seq) return;
    if (list?.length) {
      try {
        const view = await api("GET", "/api/chats/" + enc(list[0].id));
        if (seq === S.seq) showChat(view);
        return;
      } catch (e) { if (seq !== S.seq) return; flash("The chat could not be opened: " + e.message); }
    }
    showChat(null);
  })().finally(() => { if (seq === S.seq) S.loading = null; controls(); });
}

function open(id) {
  if (S.cur?.chat.id === id) return;
  saveDraft();
  // Same as a paper change: the old chat's draft leaves the box now, and what is typed until the chat arrives stays.
  setEditing(null); composer.restore(null); S.keepBox = true; S.boxKey = id;
  const seq = ++S.seq;
  flash("");
  // A question typed while the chat is still on its way waits for it (see submit).
  S.loading = (async () => {
    try {
      const view = await api("GET", "/api/chats/" + enc(id));
      if (seq === S.seq) showChat(view);
    } catch (e) {
      if (seq !== S.seq) return;
      flash("The chat could not be opened: " + e.message);
      S.boxKey = null;
      loadDraft();   // the old chat stays open: its draft comes back unless the reader typed something since
    }
  })().finally(() => { if (seq === S.seq) S.loading = null; });
}

function startNew() {
  if (!S.paper || !S.cur) { $("q").focus(); return; }   // a new chat is already open: leaving it would only wipe the box
  saveDraft();
  S.seq++;
  flash("");
  showChat(null);
  $("q").focus();
}

// An answer the page is not writing (another tab, or just stopped): look at the file until it has ended.
function scheduleSync(tries = 0) {
  clearTimeout(syncTimer);
  const id = S.cur?.chat.id;
  if (!id) return;   // no limit on tries: it ends by itself when no message is still being written
  syncTimer = setTimeout(async () => {
    if (S.cur?.chat.id !== id) return;
    try {
      const view = await api("GET", "/api/chats/" + enc(id));
      if (S.cur?.chat.id !== id) return;
      const wait = view.messages.some((m) => m.status === "generating" && !streams.has(m.id));
      const now = JSON.stringify(S.cur.messages.map((m) => [m.id, m.status, m.content.length]));
      if (JSON.stringify(view.messages.map((m) => [m.id, m.status, m.content.length])) !== now) {
        S.cur = adopt(view); renderLog(); changed();
      }
      if (wait) scheduleSync(tries + 1);
    } catch { scheduleSync(tries + 1); }
  }, tries < 40 ? 1500 : 5000);   // slower after a minute: a long answer should not keep the server busy with polls
}

// ---- asking -------------------------------------------------------------------------
async function ensureChat() {
  if (S.cur) return S.cur;
  const seq = S.seq;
  const view = await api("POST", "/api/chats", { paper_id: S.paper.id });
  if (seq !== S.seq || S.cur) return S.cur;   // the reader moved on meanwhile
  S.cur = adopt(view);
  S.list = [{ ...view.chat, messages: 0 }, ...S.list];
  changed();
  return S.cur;
}

function ctxFor(chatId) {
  if (!ctxs.has(chatId)) ctxs.set(chatId, {});
  return ctxs.get(chatId);
}

function route(s, ev) {
  const here = S.cur && S.cur.chat.id === ev.chat_id;
  const m = here ? S.cur.byId.get(ev.message_id) : null;
  let paint = false;
  switch (ev.type) {
    case "saved":
      s.id = ev.message_id; s.model = ev.model || null; streams.set(s.id, s);
      if (here) {
        const parent = ev.user_message ? ev.user_message.parent_id : ev.assistant_message.parent_id;
        const at = parent ? S.cur.messages.findIndex((x) => x.id === parent) : -1;
        if (parent && at < 0) {
          // The question was written against a message that is not on screen now (an edit, then a switch to another
          // version above it): the server has the right path, so show that instead of guessing one.
          api("GET", "/api/chats/" + enc(ev.chat_id)).then((v) => { if (S.cur?.chat.id === ev.chat_id) { S.cur = adopt(v); renderLog(); } }).catch(() => {});
          return;
        }
        S.cur.messages = S.cur.messages.slice(0, at + 1);
        if (ev.user_message) S.cur.messages.push(ev.user_message);
        S.cur.messages.push(ev.assistant_message);
        S.cur.byId = new Map(S.cur.messages.map((x) => [x.id, x]));
        applyStream(ev.assistant_message, s);
        renderLog();
      }
      return;
    case "context":
      Object.assign(ctxFor(ev.chat_id), { ctx: ev });
      s.pictures = ev.pictures || null;
      if (here) drawPanel();
      if (ev.items.some((x) => x.status === "missing" || x.status === "error")) s.warnings.push({ kind: "notes_missing" });
      paint = true;
      break;
    case "token": s.acc += ev.text; paint = true; break;
    case "tool_break": s.acc = ""; paint = true; break;
    case "replace": s.acc = ev.text; paint = true; break;
    case "tool_call": s.tools.push(ev); if (here) drawPanel(); paint = true; break;
    case "error": s.error = ev.message; s.status = "error"; s.ended = true; paint = true; break;
    case "done": {
      s.status = ev.status || "complete"; s.ended = true; s.done = ev;
      s.citations = ev.citations || null;
      if (ev.truncated) s.warnings.push({ kind: "truncated" });
      Object.assign(ctxFor(ev.chat_id), { done: ev });
      if (here) drawPanel();
      paint = true;
      break;
    }
  }
  if (paint && m) {
    applyStream(m, s);
    if (ev.type === "token" || ev.type === "replace" || ev.type === "tool_break") schedulePaint(m);
    else { paintBot(m); if (ev.type === "done") drawPanel(); }   // again: the panel counts the answer's citations
  }
}
function schedulePaint(m) {
  const r = rows.get(m.id);
  if (!r || r.raf) return;
  r.raf = requestAnimationFrame(() => { r.raf = 0; if (rows.get(m.id) === r) paintBot(m); });
}

// Send one turn and write the answer as it streams. `body` is the saved form of /api/chat.
async function run(c, body) {
  const s = { chatId: c.chat.id, paperId: c.chat.paper_id, id: null, acc: "", tools: [], warnings: [], status: "generating",
    error: "", ended: false, ctrl: new AbortController() };
  busy = s;
  flash("");
  controls();
  let lost = false;
  try {
    const r = await fetch("/api/chat", { method: "POST", signal: s.ctrl.signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new ApiError(r.status, (await r.json().catch(() => ({}))).error || "HTTP " + r.status);
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (line.startsWith("data: ")) route(s, JSON.parse(line.slice(6)));
      }
    }
    if (!s.ended) lost = true;
  } catch (e) {
    if (e.name === "AbortError") s.stopped = true;
    else if (e instanceof ApiError) {
      if (e.status === 503) models.refresh();   // no model, or one still loading: the picker shows which
      flash(e.status === 409 ? (/another question/.test(e.message)
        ? "Another answer is being written (maybe in another window). Wait for it, then ask again." : e.message) : e.message);
    } else { console.error("chat stream:", e); lost = true; }
  }
  if (!s.id) {   // never started
    if (lost) flash("The connection to the server was lost before the answer started.");
    busy = null; controls(); return false;
  }
  if (!s.ended) {   // stopped by the reader or the connection went: what was written is kept as a partial answer
    s.status = "partial";
    if (lost) s.error = "the connection to the server was lost";
  }
  streams.delete(s.id);
  // A partial answer or an error may mean the model's program died: ask now, so the picker says "none loaded"
  // before the reader's next send instead of after it fails.
  if (s.status === "partial" || s.status === "error") models.refresh();
  const m = S.cur?.chat.id === s.chatId ? S.cur.byId.get(s.id) : null;
  if (m) { applyStream(m, s); paintBot(m); }
  if (!s.ended) {
    // The server learns that the reader has gone only when it next has a word to send: until then the answer is still
    // "being written" there, and a new question or a regenerate would be refused. Hold the box until it has ended.
    s.stopping = true;
    controls();
    await settle(s);
  }
  busy = null;
  controls();
  refreshList();
  S.cur?.messages.forEach(drawState);   // the buttons of the earlier messages were off while this answer was written
  // Not when the reader has moved on to type somewhere else (a rename box in a list): the answer ending must not take the focus.
  const at = document.activeElement;
  if (S.cur?.chat.id === s.chatId && (!at || at === document.body || at.closest("#chat"))) $("q").focus();
  return true;
}
// Wait (briefly) for the server to close the answer a stream left, then show what it kept.
async function settle(s) {
  for (let i = 0; i < (s.error ? 3 : 40); i++) {
    try {
      const view = await api("GET", "/api/chats/" + enc(s.chatId));
      const kept = view.messages.find((x) => x.id === s.id);
      if (!view.messages.some((x) => x.status === "generating")) {
        const m = S.cur?.chat.id === s.chatId ? S.cur.byId.get(s.id) : null;
        if (m && kept) { Object.assign(m, { content: kept.content, status: kept.status, meta: { ...kept.meta, ...(s.error && !kept.meta?.error ? { error: s.error } : {}) } }); paintBot(m); }
        return;
      }
    } catch { /* the server may be gone: the answer keeps what the page has */ }
    await new Promise((r) => setTimeout(r, 150));
  }
}

async function switchTo(id) {
  if (busy || !S.cur) return;
  const cid = S.cur.chat.id;
  scrolls.set(cid, { follow, top: log.scrollTop });
  try {
    const view = await api("PATCH", "/api/chats/" + enc(cid), { switch_to: id });
    // Not when a question was sent meanwhile: this view is older than the turn it would draw over.
    if (S.cur?.chat.id === cid && !busy) showChat(view, true);
  } catch (e) { flash("Could not switch: " + e.message); }
}

function startEdit(m) {
  if (busy) return;
  const draft = editing ? editing.draft : composer.snapshot();
  const cid = S.cur.chat.id;
  setEditing({ id: m.id, parent: m.parent_id, draft });
  composer.restore({ text: m.content, atts: (m.meta?.attachments || []).map((a) => (a.type === "region"
    ? { type: "region", page: a.page, box: a.box, image: a.image, thumb: a.image ? `/api/chats/${enc(cid)}/images/${enc(a.image)}` : null }
    : { type: "quote", text: a.text, page: a.page, block_id: a.block_id ?? null })) });
  $("q").focus();
}

async function regenerate(m) {
  if (busy || !S.cur) return;
  follow = true;
  await run(S.cur, { chat_id: S.cur.chat.id, parent_id: m.parent_id, regenerate: true });
}

async function submit() {
  if (!$("q").value.trim() || busy || models.blockReason()) return;
  if (!S.libLoaded) { S.pending = true; $("chat-reason").textContent = "The library is still loading; your question is sent as soon as it has."; $("chat-reason").hidden = false; return; }
  if (!S.paper || $("q").disabled) return;
  const paperId = S.paper.id;
  if (S.loading) await S.loading;   // its saved chats are on their way: a question belongs in the most recent one
  if (S.paper?.id !== paperId || busy) return;
  const text = $("q").value.trim();   // read after the wait: the reader may have typed more meanwhile
  if (!text) return;
  const atts = composer.attachments.map((a) => (a.type === "quote" ? { type: "quote", text: a.text, page: a.page, block_id: a.block_id ?? null }
    : { type: "region", page: a.page, box: a.box, image: a.image }));
  // The box is filed under this key until the chat exists; ensureChat then changes it, so it is read first.
  const boxKey = draftKey();
  let c;
  try { c = await ensureChat(); } catch (e) { flash("The chat could not be created: " + e.message); return; }
  if (!c || S.paper?.id !== paperId) return;
  const parent = editing ? editing.parent : (c.messages.at(-1)?.id ?? null);
  const body = { chat_id: c.chat.id, parent_id: parent, message: text, ...(atts.length ? { attachments: atts } : {}) };
  const sent = composer.snapshot(), was = editing;
  composer.restore(null); setEditing(null); drafts.delete(boxKey); drafts.delete(draftKey());
  follow = true;
  if (!await run(c, body)) {   // refused before anything was saved: the question is not lost
    if (!$("q").value) { setEditing(was); composer.restore(sent); }
  }
}

// ---- the app's side of it ---------------------------------------------------------------
export const chat = {
  // The open paper changed, or its entry did (queued -> parsing -> ready, or a new title).
  setPaper(entry) {
    const newId = entry?.id ?? null, oldId = S.paper?.id ?? null;
    const wasReady = S.paper?.state === "ready";
    if (newId !== oldId) {
      saveDraft();
      // The other paper's chats are still on their way: until they arrive the box must not hold this paper's draft,
      // or Enter in that gap would send it into the new paper's chat.
      if (oldId !== null) { setEditing(null); composer.restore(null); S.keepBox = true; }
    }
    if (oldId === null && newId !== null) S.keepBox = true;
    S.paper = entry || null;
    const turned = newId === oldId && !!S.paper && (S.paper.state === "ready") !== wasReady;
    if (turned) saveDraft();   // the reload below starts from the saved draft, so what was added meanwhile must be in it
    if (newId !== oldId || turned) loadPaper();
    controls();
  },
  // The library list has arrived: only now can a missing paper be told from one not yet known.
  libraryLoaded() { S.libLoaded = true; controls(); },
  // A paper was deleted: its chats went with it on the server.
  drop(id) {
    if (S.paper?.id === id) { S.seq++; S.paper = null; S.cur = null; S.list = []; renderLog(); changed(); }
    controls();
  },
  // Quotes and regions from the PDF go into the box as chips.
  addQuotes(quotes) { composer.add(quotes.map((q) => ({ type: "quote", text: q.text, page: q.page, block_id: q.block_id ?? null }))); },
  focus() { $("q").focus(); },
  problem: flash,
  // "Explain": send the quote at once with a fixed question, alone: what the reader had typed and queued waits in
  // the box and is put back afterwards, sent or refused.
  async explain(quotes) {
    if (editing || busy || $("q").disabled) { chat.addQuotes(quotes); $("q").focus(); return; }
    const before = composer.snapshot();
    composer.restore(null);
    chat.addQuotes(quotes);
    $("q").value = EXPLAIN;
    await submit();
    // Sent: the box is empty, or holds what was typed while the answer came. Refused (another answer running, too
    // large): it still holds the fixed question and the quotes, which stay for the next try.
    const now = composer.snapshot();
    const typed = now.text === EXPLAIN ? "" : now.text;
    composer.restore({ text: [before.text, typed].filter(Boolean).join("\n"), atts: [...before.atts, ...now.atts] });
  },
  // A rectangle cut from a page: kept with the chat (made now if this is a new one) and added as a chip.
  async addRegion(r) {
    if (!S.paper || S.paper.id !== r.paper || $("q").disabled) return;
    try {
      const c = await ensureChat();
      if (!c) return;
      const res = await fetch(`/api/chats/${enc(c.chat.id)}/images`, { method: "POST", headers: { "Content-Type": "image/png" }, body: r.blob });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.error || "HTTP " + res.status);
      composer.add([{ type: "region", page: r.page, box: r.box, image: body.image, thumb: r.thumb }]);
    } catch (e) { flash("The region could not be added: " + e.message); }
  },
  busyFor: (paperId) => !!busy && busy.paperId === paperId,
  onChange(f) { listeners.push(f); },
  open, startNew, refreshList,
  get state() { return { paper: S.paper, list: S.list, current: S.cur?.chat.id ?? null, unavailable: S.unavailable }; },
  // The chat list's own changes, so the conversation on screen follows them.
  renamed(id, title) { if (S.cur?.chat.id === id) S.cur.chat.title = title; },
  removed(id) {
    drafts.delete(id); scrolls.delete(id); ctxs.delete(id);
    const s = [...streams.values()].find((x) => x.chatId === id);
    if (s) s.ctrl.abort();
    if (S.cur?.chat.id === id) { S.seq++; showChat(null); }
    S.list = S.list.filter((x) => x.id !== id); changed();
  },
};

export function initChat() {
  composer = initComposer(() => $("form").requestSubmit(), () => controls());
  $("form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  $("stop").addEventListener("click", () => busy?.ctrl.abort());
  $("new").addEventListener("click", startNew);
  $("export").addEventListener("click", () => {
    if (!S.cur) return;
    const a = h("a", { href: `/api/chats/${enc(S.cur.chat.id)}/export.md`, download: "" });
    document.body.append(a); a.click(); a.remove();
  });
  $("tab-chat").addEventListener("click", () => showTab("chat"));
  $("tab-ctx").addEventListener("click", () => showTab("ctx"));
  panel.innerHTML = EMPTY_PANEL;
  models.onChange(controls);
  controls();
}
