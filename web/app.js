"use strict";
import { $, fmt, store } from "./util.js";
import { initLayout } from "./layout.js";
import { createLibrary } from "./library.js";
import { closePdf, goToPage, openPdf, pageView } from "./viewer.js";
import { initSelection } from "./selection.js";
import { initRegion } from "./region.js";
import { highlights } from "./highlights.js";
import { chat, initChat } from "./chat.js";
import { initSidebar, showSideTab } from "./sidebar.js";
import { initChatList } from "./chatlist.js";
import { initModels, models } from "./models.js";
import { warm } from "./warm.js";

let openId = null, first = true, warmId = null;

function open(entry) {
  if (!entry || entry.id === openId) return;
  openId = entry.id;
  store.set("last", entry.id);
  library.select(entry.id);
  openPdf(entry.id);
  highlights.setPaper(entry.id);
  chat.setPaper(entry);
  warmUp(entry);
}

// The app reads the open paper into the model before the first question; a paper still being parsed is asked for once
// it is ready.
function warmUp(entry) {
  if (entry.state !== "ready" || warmId === entry.id) return;
  warmId = entry.id;
  warm.open(entry.id);
}

function onPapers(papers) {
  if (first) {
    first = false;
    // The paper read last time, else the first one that is ready.
    const last = papers.find((p) => p.id === store.get("last"));
    const pick = last || papers.find((p) => p.state === "ready");
    if (pick) open(pick);
    // After the open: a question typed early is sent only once a paper is there to ask about.
    chat.libraryLoaded();
    return;
  }
  const entry = papers.find((p) => p.id === openId);
  if (openId && !entry) { closeOpen(); return; }   // removed behind our back
  if (entry) { chat.setPaper(entry); warmUp(entry); }
}

function closeOpen() {
  openId = warmId = null;
  store.del("last");
  closePdf();
  highlights.setPaper(null);
  chat.setPaper(null);
}

// From a prepared pack to the page it is about; a paper that is only now being opened needs a moment.
function jump(entry, page) {
  open(entry);   // once: a retry that opened again would pull the reader back to a paper they have left
  const seek = (tries) => {
    if (openId !== entry.id) return;
    if (pageView(page)) goToPage(page);
    else if (tries > 0) setTimeout(() => seek(tries - 1), 100);
  };
  seek(100);
}

const library = createLibrary({
  onOpen: open,
  onPapers,
  onJump: jump,
  onDrop: () => showSideTab("lib"),
  onRemoved(id) { chat.drop(id); if (id === openId) closeOpen(); },
});

// Anything dropped on the page (a file, a link, selected text) must not make the browser leave it; the library takes
// files itself. Text fields are left alone so that text can still be dropped into them.
for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => { if (!e.target.closest?.("input, textarea")) e.preventDefault(); });

initLayout();
initSidebar();
initChat();
initModels();
// A model finished loading while a paper is open: the paper has to be read into this one, too.
let loadedModel = null;
models.onChange(() => {
  const now = models.loaded();
  if (now && now !== loadedModel && openId) warm.open(openId);
  loadedModel = now;
});
initChatList();
highlights.init();
initSelection({
  ask(quotes) { chat.addQuotes(quotes); chat.focus(); },
  explain: (quotes) => chat.explain(quotes),
  add: (quotes) => chat.addQuotes(quotes),
  highlight: (quotes) => highlights.add(quotes),
});
initRegion({ onRegion: (r) => chat.addRegion(r), onProblem: (t) => chat.problem(t) });
library.refresh();

async function health() {
  try {
    const h = await (await fetch("/api/health")).json();
    $("engine").textContent = h.engine === "ok" ? `engine ${h.url} ok, context ${fmt(h.ctx)}`
      : h.loading ? `engine starting (${h.url})` : `engine DOWN (${h.url})`;
    // One plain line when the saved chats are not as the reader left them.
    const c = h.chats, note = $("health-note");
    note.textContent = !c ? "" : !c.ok ? `Saved chats are unavailable: ${c.error}`
      : c.recovered ? `The saved-chats file could not be read and was set aside${c.recovered.moved_to ? " as " + c.recovered.moved_to : ""}; chats start empty again.` : "";
    note.hidden = !note.textContent;
  } catch { $("engine").textContent = "tutor server not reachable"; }
}
health(); setInterval(health, 15000);
