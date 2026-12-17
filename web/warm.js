"use strict";
// The quiet line under the model picker while the app reads the open paper into the model (warmup.py). The server
// says only "waiting", "reading" or "ready"; the words are this page's own, so nothing from the engine is shown. A
// warm-up that a question cut off shows nothing (it is "waiting" again until the app is quiet).
import { $ } from "./util.js";
import { api } from "./api.js";

const POLL_MS = 1500, READY_MS = 3000;
let timer = 0, hideTimer = 0, seq = 0, shown = false, current = null;

function show(text) {
  const n = $("warm-note");
  n.textContent = text;
  n.hidden = !text;
}

function apply(d, mine) {
  if (mine !== seq) return;   // another paper was opened since: its own call speaks now
  clearTimeout(timer);
  clearTimeout(hideTimer);
  if (d.paper !== current) {   // the server speaks of another paper (another tab opened it): not ours to show
    shown = false;
    show("");
    return;
  }
  if (d.state === "reading") {
    shown = true;
    show("Reading the paper into the model\u2026");
  } else if (d.state === "ready" && shown) {
    shown = false;
    show("Ready");
    hideTimer = setTimeout(() => show(""), READY_MS);
  } else {
    shown = false;
    show("");
  }
  if (d.state === "waiting" || d.state === "reading") timer = setTimeout(() => look(mine), POLL_MS);
}

async function look(mine) {
  try {
    apply(await api("GET", "/api/warm"), mine);
  } catch {
    if (mine === seq) show("");   // the line is a courtesy: a failed look is not worth a message
  }
}

export const warm = {
  // A paper was opened, or the model finished loading under the open one. The server decides whether there is
  // anything to read; the answer comes back at once.
  async open(id) {
    const mine = ++seq;
    current = id;
    clearTimeout(timer);
    clearTimeout(hideTimer);
    shown = false;
    show("");
    try {
      apply(await api("POST", "/api/warm", { paper: id }), mine);
    } catch { /* the paper is not ready yet, or the server is busy: the next open asks again */ }
  },
};
