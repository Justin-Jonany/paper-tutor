"use strict";
// The model picker in the chat header: which model is loaded, a menu to switch, and the loading, failure and
// low-memory messages. The server (engine.py) does the work; this reads GET /api/models, and polls it only while a
// switch is in progress. Every text from the server goes in as text.
import { $, h } from "./util.js";
import { api, ApiError } from "./api.js";

const POLL_MS = 1000;
let data = null, problem = "", timer = 0, listeners = [];

const entryOf = (id) => data?.models.find((e) => e.id === id);
const changed = () => listeners.forEach((f) => f());

export const models = {
  // Why a question cannot be sent right now ("" when it can): the box stays usable, so the reader can type meanwhile.
  blockReason() {
    if (!data?.managed) return "";
    if (data.loading) return "Sending is off until the model has loaded. You can keep typing.";
    if (!data.loaded) return "No model is loaded. Choose one in the model menu above.";
    return "";
  },
  // The model that is loaded and ready, or null (also while another is loading).
  loaded() { return data?.loading ? null : data?.loaded ?? null; },
  // Whether the loaded model reads pictures (a region's picture is sent to it): true, false, or null when not known yet.
  readsPictures() { return data ? !!data.vision : null; },
  onChange(f) { listeners.push(f); },
  refresh,
};

async function refresh() {
  try {
    data = await api("GET", "/api/models");
  } catch (e) {
    // A failed poll during a switch is tried again; with nothing in progress there is nothing to poll.
    if (!data?.loading) return;
  }
  after();
}

function after() {
  draw();
  changed();
  clearTimeout(timer);
  if (data?.loading) timer = setTimeout(refresh, POLL_MS);
}

async function choose(id) {
  closeMenu();
  problem = "";
  try {
    data = await api("POST", "/api/models/select", { id });
  } catch (e) {
    problem = e instanceof ApiError ? e.message : "The model could not be changed.";
    await refresh();
    return;
  }
  after();
}

// ---- drawing ------------------------------------------------------------------------
const STATE_TEXT = { loaded: "loaded", unavailable: "not available", failed: "failed to load", available: "" };

function stateText(e) {
  if (e.state === "loading") return `loading, ${e.elapsed ?? 0} s`;
  if (e.state === "available" && e.memory?.status === "too_big") return "too big for this machine";
  return STATE_TEXT[e.state] ?? "";
}

function featureLine(e) {
  const f = e.features;
  return `draft model ${f.draft.on ? "on" : "off"}, pictures ${f.vision.on ? "on" : "off"}`;
}

function canPick(e) {
  if (data.loading || e.state === "loaded" || e.state === "loading" || e.state === "unavailable") return false;
  return e.memory?.status !== "too_big";
}

function entryNode(e) {
  const details = [];
  if (e.reason) details.push(h("div", { class: e.state === "failed" ? "mo-bad" : "mo-mut", text: e.reason }));
  if (e.log?.length) details.push(h("pre", { class: "mo-log", text: e.log.join("\n") }));
  if (e.state === "available" && e.memory?.status === "too_big") details.push(h("div", { class: "mo-bad", text: e.memory.message }));
  else if (e.state === "available" && e.memory?.status === "tight") details.push(h("div", { class: "mo-warn", text: e.memory.message }));
  if (e.warning) details.push(h("div", { class: "mo-warn", text: e.warning }));
  for (const k of ["draft", "vision"]) if (e.features[k].note) details.push(h("div", { class: "mo-mut", text: e.features[k].note }));
  const feats = e.state === "unavailable" ? "" : featureLine(e);
  return h("button", { type: "button", role: "menuitemradio", class: "mo", "data-id": e.id, "data-state": e.state,
      "aria-checked": String(e.state === "loaded"), disabled: !canPick(e), onclick: () => choose(e.id) },
    h("span", { class: "mo-head" }, h("b", { text: e.label }), h("span", { class: "mo-state", text: stateText(e) })),
    h("span", { class: "mo-desc", text: e.description }),
    feats ? h("span", { class: "mo-mut", text: feats }) : null,
    ...details);
}

function noteLines() {
  const out = [];
  if (problem) out.push(["bad", problem]);
  if (!data) return out;
  const loading = entryOf(data.loading);
  if (loading) out.push(["", `Loading ${loading.label}... ${loading.elapsed ?? 0} s. The old model has been stopped; answers resume when this one is ready.`]);
  else if (data.message) out.push([data.loaded ? "warn" : "bad", data.message]);
  const loaded = entryOf(data.loaded);
  if (loaded?.warning) out.push(["warn", loaded.warning]);
  return out;
}

function draw() {
  const btn = $("model-btn");
  if (!data) return;
  const loaded = entryOf(data.loaded), loading = entryOf(data.loading);
  btn.textContent = `Model: ${loading ? `loading ${loading.label}...` : loaded ? loaded.label : "none loaded"} ▾`;
  btn.dataset.state = loading ? "loading" : loaded ? "loaded" : "none";
  $("model-menu").replaceChildren(...data.models.map(entryNode),
    ...(data.managed ? [] : [h("div", { class: "mo-mut mo-foot", text: "The engine was started outside this app, so the model cannot be changed here." })]));
  const lines = noteLines(), note = $("model-note");
  note.replaceChildren(...lines.map(([cls, text]) => h("div", { class: cls, text })));
  note.hidden = !lines.length;
}

// ---- the menu -----------------------------------------------------------------------
function closeMenu() {
  $("model-menu").hidden = true;
  $("model-btn").setAttribute("aria-expanded", "false");
}

function toggleMenu() {
  const menu = $("model-menu");
  if (!menu.hidden) return closeMenu();
  menu.hidden = false;
  $("model-btn").setAttribute("aria-expanded", "true");
  refresh();   // what is on disk or in memory may have changed since the page loaded
}

export function initModels() {
  $("model-btn").addEventListener("click", toggleMenu);
  document.addEventListener("click", (e) => { if (!e.target.closest("#model-pick")) closeMenu(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("model-menu").hidden) { closeMenu(); $("model-btn").focus(); }
  });
  refresh();
}
