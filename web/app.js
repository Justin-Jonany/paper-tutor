"use strict";
import { $, fmt, store } from "./util.js";
import { initLayout } from "./layout.js";
import { createLibrary } from "./library.js";
import { closePdf, openPdf } from "./viewer.js";
import { chat, initChat } from "./chat.js";

let openId = null, first = true;

function open(entry) {
  if (!entry || entry.id === openId) return;
  openId = entry.id;
  store.set("last", entry.id);
  library.select(entry.id);
  openPdf(entry.id);
  chat.setPaper(entry);
}

function onPapers(papers) {
  if (first) {
    first = false;
    chat.libraryLoaded();
    // The paper read last time, else the first one that is ready.
    const last = papers.find((p) => p.id === store.get("last"));
    const pick = last || papers.find((p) => p.state === "ready");
    if (pick) open(pick);
    return;
  }
  const entry = papers.find((p) => p.id === openId);
  if (openId && !entry) { closeOpen(); return; }   // removed behind our back
  if (entry) chat.setPaper(entry);
}

function closeOpen() {
  openId = null;
  store.del("last");
  closePdf();
  chat.setPaper(null);
}

const library = createLibrary({
  onOpen: open,
  onPapers,
  onRemoved(id) { chat.drop(id); if (id === openId) closeOpen(); },
});

// A file dropped beside the library must not make the browser leave the page.
for (const ev of ["dragover", "drop"]) window.addEventListener(ev, (e) => { if (!$("library").contains(e.target)) e.preventDefault(); });

initLayout();
initChat();
library.refresh();

async function health() {
  try {
    const h = await (await fetch("/api/health")).json();
    $("engine").textContent = h.engine === "ok" ? `engine ${h.url} ok, context ${fmt(h.ctx)}` : `engine DOWN (${h.url})`;
  } catch { $("engine").textContent = "tutor server not reachable"; }
}
health(); setInterval(health, 15000);
