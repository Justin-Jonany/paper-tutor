// The library panel: the list of papers with their state, adding (PDF files, arXiv ids) and deleting.
// Everything that came from a file name, a title or a server message goes in as text, never as markup.
import { $, h } from "./util.js";

const UPLOADS_AT_ONCE = 3;
const POLL_MS = 1500;
const WAIT_POLL_MS = 4000;   // tables waiting for the model or for a quiet moment change slowly
const ARXIV_URL = /^https?:\/\/(?:www\.|export\.)?arxiv\.org\/(?:abs|pdf|html)\/(.+?)\/?$/i;

// "arXiv:2401.00001v2", "https://arxiv.org/abs/2401.00001", "2401.00001.pdf" -> the bare id; duplicates dropped.
export function arxivIds(text) {
  const out = [];
  for (let t of String(text).split(/[\s,;]+/)) {
    t = t.replace(/[?#].*$/, "");
    const m = ARXIV_URL.exec(t);
    if (m) t = m[1];
    t = t.replace(/^arxiv:/i, "").replace(/\.pdf$/i, "");
    if (t && !out.includes(t)) out.push(t);
  }
  return out;
}

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

// The one line a card shows about its tables (read from pictures, in the background); null when there is nothing to say.
function tablesLine(t) {
  if (!t || !t.total) return null;   // no tables, not counted yet, or nobody reads them
  if (t.state === "reading") return { text: `reading tables ${t.done} of ${t.total}` };
  if (t.state === "done") return { text: "", title: `${plural(t.total, "table", "tables")} read` };
  return { text: `tables: ${t.done} of ${t.total} read${t.why ? ", " + t.why : ""}` };
}

const WRITER = { claude: "with Claude", local: "offline" };
const CLAUDE_TITLE = "Prepare with Claude Code: sends this paper's PDF and text to Claude, on your subscription. Chats, notes and highlights are not sent.";
const LOCAL_TITLE = "Prepare with the model loaded in this app. Nothing leaves this computer.";

// The one line a card shows about preparing the paper; null before anyone asked for it.
function prepareLine(s) {
  if (!s || s.state === "none") return null;
  const note = s.note ? ` (${s.note})` : "";
  // Claude's parts run beside each other, so there is no "step"; the offline writer does one at a time.
  const count = !s.total ? "" : s.by === "claude" ? `, ${s.done} of ${s.total} parts done` : `, step ${Math.min(s.done + 1, s.total)} of ${s.total}`;
  if (s.state === "preparing") return `Preparing ${WRITER[s.by]}: ${s.why}${count}${note}`;
  if (s.state === "waiting") return `Waiting to be prepared ${WRITER[s.by]}: ${s.why}${note}`;
  if (s.state === "failed") return `Could not be prepared: ${s.why}${note}`;
  const left = s.dropped ? `, ${s.dropped} left out: not supported by the paper` : "";
  // the offline writer writes no notes, so "0 notes" would read as a failure
  const noted = s.by === "local" && !s.notes ? "" : `, ${plural(s.notes, "note", "notes")}`;
  const made = `Prepared ${WRITER[s.by]}${noted}${left}`;
  return (s.state === "stale" ? `${made}. Out of date: the paper has been read again since` : made) + note;
}

export function createLibrary({ onOpen, onPapers, onRemoved, onDrop, onJump }) {
  let papers = [], shown = "", selected = null, confirming = null, renaming = null, timer = 0, refreshTimer = 0, loaded = false;
  // What is typed in the rename box is kept here: the list is redrawn on every poll while a paper is being read, and the
  // new box must start from the typed text with the caret where it was.
  let typed = "", fresh = false, caret = null;

  // ---- the list --------------------------------------------------------------
  async function refresh() {
    clearTimeout(timer);
    let list;
    try {
      const r = await fetch("/api/papers");
      if (!r.ok) throw new Error("HTTP " + r.status);
      list = await r.json();
    } catch (e) {
      $("libnote").textContent = "Could not reach the server: " + e.message;
      timer = setTimeout(refresh, 3000);
      return papers;
    }
    papers = list;
    loaded = true;
    draw();
    onPapers(papers);
    // The card follows parsing, and the tables being read and the pack being made after it, without a reload.
    const tstate = (p) => p.tables?.state, pstate = (p) => p.prepare?.state;
    if (papers.some((p) => p.state === "queued" || p.state === "parsing" || tstate(p) === "reading" || pstate(p) === "preparing")) timer = setTimeout(refresh, POLL_MS);
    else if (papers.some((p) => tstate(p) === "waiting" || pstate(p) === "waiting")) timer = setTimeout(refresh, WAIT_POLL_MS);
    return papers;
  }
  const soon = () => { clearTimeout(refreshTimer); refreshTimer = setTimeout(refresh, 150); };

  function row(p) {
    const stateText = { queued: "Queued", parsing: "Reading the PDF", ready: "Ready", failed: "Could not be read" }[p.state] || p.state;
    const info = h("span", { class: "pmeta" }, h("span", { class: "pstate", text: stateText }));
    if (p.state === "ready" && p.pages) info.append(h("span", { text: " · " + plural(p.pages, "page", "pages") }));
    const open = h("button", { type: "button", class: "open", onclick: () => select(p.id, true) },
      h("span", { class: "ptitle", text: p.title || p.id }), info);
    if (p.state === "parsing" && p.progress && p.progress.total) {
      const { done, total } = p.progress;
      open.append(h("span", { class: "bar" }, h("i", { style: `width:${Math.min(100, (done / total) * 100).toFixed(1)}%` })),
        h("span", { class: "pprog", text: `${done} of ${plural(total, "page", "pages")}` }));
    }
    if (p.state === "failed") open.append(h("span", { class: "perr", text: p.error || "Unknown error" }));
    if (p.low_quality) open.append(h("span", { class: "badge", text: "low-quality text" }));
    // Nothing repairs these pages yet (tables are read from pictures separately), so say what the reader can expect.
    if (p.flagged_pages > 0) open.append(h("span", { class: "pnote", text: `${plural(p.flagged_pages, "page may", "pages may")} be misread (equations or layout)` }));
    const tl = tablesLine(p.tables);
    if (tl?.text) open.append(h("span", { class: "ptables", "data-tables": p.tables.state, text: tl.text }));
    if (tl?.title) open.title = tl.title;
    if (p.tables?.state === "done" && p.tables.kept > 0)
      open.append(h("span", { class: "pnote", text: `${plural(p.tables.kept, "table", "tables")} could not be confirmed` }));
    if (renaming === p.id) return renameRow(p);
    const li = h("li", { class: "paper", "data-id": p.id, "data-state": p.state, ...(p.id === selected ? { "aria-current": "true" } : {}) }, open);
    if (confirming === p.id) {
      li.append(h("div", { class: "confirm", role: "alertdialog", "aria-label": "Confirm delete" },
        h("span", { text: "Delete this paper and its files from the library?" + goes(p) }),
        h("button", { type: "button", class: "danger", text: "Delete", onclick: () => remove(p) }),
        h("button", { type: "button", text: "Cancel", onclick: () => { confirming = null; draw(); } })));
    } else {
      li.append(h("button", { type: "button", class: "ren", title: "Rename", "aria-label": "Rename " + (p.title || p.id),
        onclick: () => { renaming = p.id; typed = p.title || ""; fresh = true; draw(); } }, "✎"));
      li.append(h("button", { type: "button", class: "del", title: "Delete from the library", "aria-label": "Delete " + (p.title || p.id),
        onclick: () => { confirming = p.id; draw(); } }, "×"));
    }
    if (p.prepare && confirming !== p.id) li.append(prepareRow(p));
    return li;
  }

  // ---- preparing a paper --------------------------------------------------------------
  function prepareRow(p) {
    const s = p.prepare, busy = s.state === "waiting" || s.state === "preparing";
    const box = h("div", { class: "prepare", "data-prepare": s.state });
    const text = prepareLine(s);
    if (text) box.append(h("span", { class: s.state === "failed" || s.state === "stale" ? "pstatus pwarn" : "pstatus", text }));
    const button = (cls, label, title, onclick) => h("button", { type: "button", class: cls, title, onclick }, label);
    if (busy) box.append(button("pcancel", "Cancel", "Stop preparing this paper", () => prepare(p, null)));
    if (s.pack) box.append(button("pread", "Read", "Read what was prepared", () => readPack(p)));
    if (!busy) {
      const again = s.pack ? " again" : "";
      box.append(button("pclaude", `Prepare${again} with Claude`, CLAUDE_TITLE, () => prepare(p, "claude")),
        button("plocal", `Prepare${again} offline`, LOCAL_TITLE, () => prepare(p, "local")));
    }
    return box;
  }

  async function prepare(p, by) {
    try {
      const url = "/api/papers/" + encodeURIComponent(p.id) + "/prepare";
      const r = await fetch(url, by ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ by }) } : { method: "DELETE" });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(body.error || "HTTP " + r.status);
    } catch (e) { line(`${p.title || p.id}: ${e.message}`, "err"); }
    await refresh();
  }

  function closePack() {
    $("packview")?.remove();
    $("papers").hidden = false;
  }

  // The pack, shown in place of the list; every entry goes to the page it is about.
  async function readPack(p) {
    let pack, stale, paper;
    try {
      const get = async (kind) => {
        const r = await fetch(`/api/papers/${encodeURIComponent(p.id)}/${kind}`);
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      };
      [{ pack, stale }, paper] = await Promise.all([get("pack"), get("blocks")]);
    } catch (e) { line(`${p.title || p.id}: could not read what was prepared: ${e.message}`, "err"); return; }
    closePack();
    const pageOf = new Map(paper.blocks.map((b) => [b.id, b.page]));
    const sections = new Map(paper.sections.map((s) => [s.id, { title: s.title, page: paper.blocks.find((b) => b.section === s.id)?.page }]));
    const jump = (page) => page ? h("button", { type: "button", class: "pjump", title: "Show this page", onclick: () => onJump(p, page) }, "p. " + page) : null;
    const part = (title, items, row) => items?.length
      ? h("details", { open: title === "Summary" || title === "Sections" }, h("summary", { text: `${title} (${items.length})` }), ...items.map((x) => h("div", { class: "pitem" }, ...row(x))))
      : null;
    const text = (t, cls) => h("span", { class: cls, text: t });
    $("papers").hidden = true;
    $("papers").after(h("div", { id: "packview" },
      h("button", { type: "button", class: "pback", onclick: closePack }, "Back to the library"),
      h("h3", { text: p.title || p.id }),
      p.prepare?.note ? h("p", { class: "pstatus pwarn", text: p.prepare.note }) : null,
      h("p", { class: "mut", text: `Prepared ${WRITER[pack.by]} (${pack.model}).${stale ? " Out of date: the paper has been read again since." : ""} Written by a model: check what matters against the page.` }),
      pack.summary ? h("details", { open: true }, h("summary", { text: "Summary" }), h("p", { text: pack.summary })) : null,
      part("Sections", pack.sections, (s) => [h("b", { text: sections.get(s.sid)?.title || s.sid }), jump(sections.get(s.sid)?.page), text(s.text)]),
      part("Notes", pack.notes, (n) => [jump(pageOf.get(n.block)), text(n.text), text(`"${n.quote}"`, "mut")]),
      part("Questions", pack.questions, (x) => [h("b", { text: x.q }), jump(pageOf.get(x.blocks[0])), text(x.a)]),
      part("Terms", pack.terms, (t) => [h("b", { text: t.term }), jump(pageOf.get(t.block)), text(t.meaning)]),
      part("Figures", pack.figures, (f) => [jump(pageOf.get(f.block)), text(f.text)]),
      part("Corrected tables", pack.tables, (t) => [jump(pageOf.get(t.block)), h("pre", { text: t.text })])));
  }

  // What goes with the paper, said before the reader agrees (null counts: saved chats are unavailable).
  function goes(p) {
    if (p.chats == null || p.highlights == null) return " Its saved chats and highlights cannot be counted right now.";
    if (!p.chats && !p.highlights) return "";
    return ` Its ${plural(p.chats, "chat", "chats")} and ${plural(p.highlights, "highlight", "highlights")} are deleted too.`;
  }

  function renameRow(p) {
    const input = h("input", { type: "text", class: "rename-in", value: typed, "aria-label": "Paper title", maxlength: "200" });
    input.addEventListener("input", () => { typed = input.value; });
    const save = (title) => rename(p, title);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); save(input.value); }
      else if (e.key === "Escape") { e.preventDefault(); renaming = null; draw(); }
    });
    queueMicrotask(() => {
      input.focus();
      if (fresh) { input.select(); fresh = false; }
      else if (caret) input.setSelectionRange(...caret);
    });
    return h("li", { class: "paper renaming", "data-id": p.id }, h("div", { class: "crename" }, input,
      h("button", { type: "button", text: "Save", onclick: () => save(input.value) }),
      p.title_custom ? h("button", { type: "button", class: "auto", text: "Use automatic title", title: p.auto_title || "", onclick: () => save("") }) : null,
      h("button", { type: "button", text: "Cancel", onclick: () => { renaming = null; draw(); } })));
  }

  async function rename(p, title) {
    renaming = null;
    try {
      const r = await fetch("/api/papers/" + encodeURIComponent(p.id), { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) });
      const body = await r.json().catch(() => ({}));   // read it all: a reply left unread is cut off when the page goes away
      if (!r.ok) throw new Error(body.error || "HTTP " + r.status);
    } catch (e) { line(`${p.title || p.id}: could not rename: ${e.message}`, "err"); }
    await refresh();
  }

  function draw(force) {
    // Before the unchanged-list return: a poll that succeeds must also clear "Could not reach the server".
    $("libnote").textContent = loaded && !papers.length ? "No papers yet. Drop PDF files here or add arXiv ids." : "";
    const sig = JSON.stringify([papers, selected, confirming, renaming]);
    if (sig === shown && !force) return;
    shown = sig;
    const list = $("papers");
    const keep = document.activeElement?.closest?.("#papers li")?.dataset.id;
    const box = document.activeElement?.classList?.contains("rename-in") ? document.activeElement : null;
    caret = box ? [box.selectionStart, box.selectionEnd] : null;
    list.replaceChildren(...papers.map(row));
    if (keep && renaming !== keep) list.querySelector(`li[data-id="${CSS.escape(keep)}"] button`)?.focus();
  }

  function select(id, userAction) {
    selected = id;
    draw();
    if (userAction) onOpen(papers.find((p) => p.id === id));
  }

  async function remove(p) {
    confirming = null;
    try {
      const r = await fetch("/api/papers/" + encodeURIComponent(p.id), { method: "DELETE" });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || "HTTP " + r.status);
      if (selected === p.id) selected = null;
      closePack();
      onRemoved(p.id);
    } catch (e) {
      line(`${p.title || p.id}: could not delete: ${e.message}`, "err");
    }
    await refresh();
  }

  // ---- result lines: one per file or id -------------------------------------------
  function line(text, kind) {
    const li = h("li", { class: kind, text });
    $("results").append(li);
    $("clear-results").hidden = false;
    return (t, k) => { li.textContent = t; li.className = k; };
  }
  $("clear-results").addEventListener("click", () => { $("results").replaceChildren(); $("clear-results").hidden = true; });

  async function upload(file) {
    const set = line(`${file.name}: uploading...`, "info");
    try {
      const r = await fetch("/api/papers?name=" + encodeURIComponent(file.name), {
        method: "POST", headers: { "Content-Type": "application/pdf" }, body: file });
      const body = await r.json().catch(() => ({}));
      if (r.status === 201) set(`${file.name}: added`, "ok");
      else if (r.status === 200) set(`${file.name}: already in the library`, "info");
      else set(`${file.name}: ${body.error || "HTTP " + r.status}`, "err");
    } catch (e) {
      set(`${file.name}: could not be sent (${e.message})`, "err");
    }
    soon();
  }

  async function addFiles(files) {
    const queue = [...files];
    const worker = async () => { while (queue.length) await upload(queue.shift()); };
    await Promise.all(Array.from({ length: Math.min(UPLOADS_AT_ONCE, queue.length) }, worker));
    await refresh();
  }

  async function addArxiv(text) {
    const ids = arxivIds(text);
    if (!ids.length) return false;
    const todo = [];
    for (const id of ids) {
      if (papers.some((p) => p.id === id)) line(`${id}: already in the library`, "info");
      else todo.push(id);
    }
    for (let i = 0; i < todo.length; i += 20) {   // the server takes at most 20 ids per request
      const batch = todo.slice(i, i + 20);
      const sets = new Map(batch.map((id) => [id, line(`${id}: downloading...`, "info")]));
      try {
        const r = await fetch("/api/papers/arxiv", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids: batch }) });
        const body = await r.json().catch(() => ({}));
        if (!r.ok || !Array.isArray(body.results)) throw new Error(body.error || "HTTP " + r.status);
        for (const res of body.results) {
          const set = sets.get(res.id);
          if (!set) continue;
          sets.delete(res.id);
          if (res.error) set(`${res.id}: ${res.error}`, "err");
          else if (res.added?.duplicate) set(`${res.id}: already in the library`, "info");
          else set(`${res.id}: added`, "ok");
        }
        for (const [id, set] of sets) set(`${id}: no answer from the server`, "err");
      } catch (e) {
        for (const [id, set] of sets) set(`${id}: ${e.message}`, "err");
      }
    }
    await refresh();
    return true;
  }

  // ---- wiring ---------------------------------------------------------------------
  const lib = $("library");
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  let depth = 0;
  lib.addEventListener("dragenter", (e) => { if (hasFiles(e)) { e.preventDefault(); depth++; lib.classList.add("dragging"); } });
  lib.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
  lib.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; lib.classList.remove("dragging"); } });
  lib.addEventListener("drop", (e) => {
    if (!hasFiles(e)) return;
    onDrop?.();   // the messages about the files are in the Library tab
    e.preventDefault();
    depth = 0; lib.classList.remove("dragging");
    addFiles(e.dataTransfer.files);
  });
  $("pick").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => { const f = [...$("file").files]; $("file").value = ""; addFiles(f); });
  $("arxiv-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (await addArxiv($("arxiv-ids").value)) $("arxiv-ids").value = "";
  });

  return { refresh, select, get papers() { return papers; }, get loaded() { return loaded; } };
}
