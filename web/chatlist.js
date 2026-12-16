// The Chats tab: the saved chats of the open paper, newest first, with search, rename, delete (after a question) and export.
// Titles, snippets and everything else from the server go in as text.
import { $, h } from "./util.js";
import { api, q as enc } from "./api.js";
import { chat } from "./chat.js";

const when = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
};
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

export function initChatList() {
  let found = null;       // search results while the box has a query, else null
  let renaming = null, confirming = null, shown = "", timer = 0, seq = 0, note = "";
  // What is being typed in the rename box lives here, not in the box: the list is redrawn while an answer streams, and the
  // new box must start from the typed text with the caret where it was.
  let typed = "", fresh = false, caret = null;

  function row(c, current) {
    const li = h("li", { class: "chat", "data-id": c.id, ...(c.id === current ? { "aria-current": "true" } : {}) });
    if (renaming === c.id) {
      const input = h("input", { type: "text", class: "ctitle-in", value: typed, "aria-label": "Chat title", maxlength: "200" });
      input.addEventListener("input", () => { typed = input.value; });
      const save = () => rename(c, input.value);
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); save(); }
        else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); renaming = null; draw(true); }
      });
      li.append(h("div", { class: "crename" }, input, h("button", { type: "button", text: "Save", onclick: save }),
        h("button", { type: "button", text: "Cancel", onclick: () => { renaming = null; draw(true); } })));
      queueMicrotask(() => {
        input.focus();
        if (fresh) { input.select(); fresh = false; }
        else if (caret) input.setSelectionRange(...caret);
      });
      return li;
    }
    const meta = h("span", { class: "cmeta", text: `${plural(c.messages ?? 0, "message", "messages")} · ${when(c.updated)}` });
    li.append(h("button", { type: "button", class: "copen", onclick: () => chat.open(c.id) },
      h("span", { class: "ctitle", text: c.title }), meta,
      c.match?.snippet ? h("span", { class: "csnip", text: c.match.snippet }) : null));
    if (confirming === c.id) {
      li.append(h("div", { class: "confirm", role: "alertdialog", "aria-label": "Confirm delete" },
        h("span", { text: `Delete this chat and its ${plural(c.messages ?? 0, "message", "messages")}? This cannot be undone.` }),
        h("button", { type: "button", class: "danger", text: "Delete", onclick: () => remove(c) }),
        h("button", { type: "button", text: "Cancel", onclick: () => { confirming = null; draw(true); } })));
    } else {
      li.append(h("span", { class: "cact" },
        h("button", { type: "button", class: "crn", title: "Rename", "aria-label": "Rename " + c.title, onclick: () => { renaming = c.id; typed = c.title; fresh = true; draw(true); } }, "✎"),
        h("a", { class: "cex", href: `/api/chats/${enc(c.id)}/export.md`, download: "", title: "Export as Markdown", "aria-label": "Export " + c.title }, "⇩"),
        h("button", { type: "button", class: "cdel", title: "Delete", "aria-label": "Delete " + c.title, onclick: () => { confirming = c.id; draw(true); } }, "×")));
    }
    return li;
  }

  let lastPaper = null;
  function draw(force) {
    const st = chat.state;
    if ((st.paper?.id ?? null) !== lastPaper) { lastPaper = st.paper?.id ?? null; found = null; note = ""; renaming = confirming = null; $("cl-q").value = ""; }
    const ready = !!st.paper && st.paper.state === "ready";
    $("cl-new").disabled = !ready || !!st.unavailable;
    $("cl-q").disabled = !ready || !!st.unavailable;
    const list = found ?? st.list;
    const msg = note || (st.unavailable ? "Saved chats are unavailable: " + st.unavailable
      : !st.paper ? "Open a paper to see its chats."
        : !ready ? "The chats open when the paper has been read."
          : found && !found.length ? "No chat matches."
            : !list.length ? "No chats for this paper yet. A chat is saved when you ask the first question." : "");
    $("cl-note").textContent = msg;
    const sig = JSON.stringify([list, st.current, renaming, confirming, msg]);
    if (sig === shown && !force) return;
    shown = sig;
    const keep = document.activeElement?.closest?.("#cl-list li")?.dataset.id;
    const box = document.activeElement?.classList?.contains("ctitle-in") ? document.activeElement : null;
    caret = box ? [box.selectionStart, box.selectionEnd] : null;
    $("cl-list").replaceChildren(...list.map((c) => row(c, st.current)));
    if (keep && renaming !== keep) $("cl-list").querySelector(`li[data-id="${CSS.escape(keep)}"] button`)?.focus();
  }

  async function search() {
    const text = $("cl-q").value.trim(), mine = ++seq;
    const st = chat.state;
    if (!text || !st.paper) { found = null; draw(); return; }
    try {
      const r = await api("GET", `/api/chats?paper=${enc(st.paper.id)}&q=${enc(text)}`);
      if (mine === seq) { found = r.chats; note = ""; draw(); }
    } catch (e) { if (mine === seq) { note = "Search failed: " + e.message; draw(); } }
  }

  async function rename(c, title) {
    title = title.trim();
    if (!title) return;
    try {
      await api("PATCH", `/api/chats/${enc(c.id)}`, { title });
      renaming = null; note = "";
      chat.renamed(c.id, title);
      await chat.refreshList();
      if (found) await search();
    } catch (e) { note = "Could not rename: " + e.message; }
    draw(true);
  }

  async function remove(c) {
    confirming = null;
    try {
      await api("DELETE", `/api/chats/${enc(c.id)}`);
      note = "";
      chat.removed(c.id);
      if (found) found = found.filter((x) => x.id !== c.id);
    } catch (e) { note = "Could not delete: " + e.message; }
    draw(true);
  }

  chat.onChange(() => { if (found) search(); else draw(); });
  $("cl-new").addEventListener("click", () => chat.startNew());
  $("cl-q").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(search, 200); });
  $("cl-q").addEventListener("keydown", (e) => { if (e.key === "Escape" && $("cl-q").value) { e.stopPropagation(); $("cl-q").value = ""; search(); } });
  draw(true);
}
