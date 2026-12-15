// The three areas (library | PDF | chat): drag-to-resize dividers, collapsible side panels, remembered in localStorage.
import { $, clamp, store } from "./util.js";

const DEF = { lib: 270, chat: 440 };
const MIN = { lib: 190, chat: 300 };
const MAX = { lib: 520, chat: 900 };   // wider than this the chat is not easier to read, and the PDF would be squeezed
const MIN_PDF = 380;   // below this the PDF is not worth reading; the library gives way first
const DIV = 6;

const saved = store.get("layout", {}) || {};
// A stored width is only a hint: out of range or not a number, it is pulled back inside the limits the dividers use.
const num = (v, d, lo, hi) => (Number.isFinite(v) ? clamp(Math.round(v), lo, hi) : d);
const st = { lib: num(saved.lib, DEF.lib, MIN.lib, MAX.lib), chat: num(saved.chat, DEF.chat, MIN.chat, MAX.chat),
  libCollapsed: saved.libCollapsed === true, chatCollapsed: saved.chatCollapsed === true };
let forceLib = false;   // the reader opened the library on a window too narrow for it: shrink the chat instead
let eff = { lib: 0, chat: 0 };
let app;

export const layout = {
  get effective() { return { ...eff }; },
};

function save() { store.set("layout", st); }

function compute() {
  const W = app.clientWidth;
  let libOpen = !st.libCollapsed, chatOpen = !st.chatCollapsed;
  let lib = libOpen ? st.lib : 0, chat = chatOpen ? st.chat : 0;
  const divs = () => (libOpen ? DIV : 0) + (chatOpen ? DIV : 0);
  let over = lib + chat + MIN_PDF + divs() - W;
  if (over > 0 && libOpen && !forceLib) { libOpen = false; lib = 0; over = chat + MIN_PDF + divs() - W; }
  if (over > 0 && chatOpen) { const d = Math.min(over, chat - MIN.chat); chat -= d; over -= d; }
  if (over > 0 && libOpen) { const d = Math.min(over, lib - MIN.lib); lib -= d; }
  return { lib, chat, libOpen, chatOpen };
}

export function applyLayout() {
  const c = compute();
  eff = { lib: c.lib, chat: c.chat };
  app.style.setProperty("--lib-w", c.lib + "px");
  app.style.setProperty("--chat-w", c.chat + "px");
  app.style.setProperty("--dl", c.libOpen ? DIV + "px" : "0px");
  app.style.setProperty("--dr", c.chatOpen ? DIV + "px" : "0px");
  // Kept in the grid (a hidden element would shift the columns) but zero wide, invisible and out of the tab order.
  for (const [id, open] of [["library", c.libOpen], ["chat", c.chatOpen], ["div-lib", c.libOpen], ["div-chat", c.chatOpen]]) {
    $(id).classList.toggle("collapsed", !open);
    $(id).inert = !open;
  }
  $("toggle-lib").setAttribute("aria-pressed", String(c.libOpen));
  $("toggle-chat").setAttribute("aria-pressed", String(c.chatOpen));
  $("div-lib").setAttribute("aria-valuenow", String(c.lib));
  $("div-chat").setAttribute("aria-valuenow", String(c.chat));
  return c;
}

function toggle(which) {
  const c = compute();
  // The library is closed only for lack of room: hiding the chat must not make it pop open in the space that frees up.
  if (which === "chat" && c.chatOpen && !c.libOpen && !st.libCollapsed && !forceLib) st.libCollapsed = true;
  if (which === "lib") {
    if (c.libOpen) { st.libCollapsed = true; forceLib = false; }
    else { st.libCollapsed = false; forceLib = false;
      forceLib = !compute().libOpen; }   // too narrow for it: open it anyway and squeeze the chat
  } else {
    st.chatCollapsed = c.chatOpen;
  }
  save(); applyLayout();
}

function dragger(divider, which) {
  const set = (px) => {
    const W = app.clientWidth, c = compute();
    if (which === "lib") st.lib = clamp(Math.round(px), MIN.lib, Math.max(MIN.lib, Math.min(MAX.lib, W - c.chat - MIN_PDF - 2 * DIV)));
    else st.chat = clamp(Math.round(px), MIN.chat, Math.max(MIN.chat, Math.min(MAX.chat, W - c.lib - MIN_PDF - 2 * DIV)));
    applyLayout();
  };
  divider.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    document.body.classList.add("resizing");
    const x0 = e.clientX, start = which === "lib" ? eff.lib : eff.chat;
    const move = (ev) => set(which === "lib" ? start + ev.clientX - x0 : start - (ev.clientX - x0));
    const up = () => {
      divider.removeEventListener("pointermove", move);
      divider.removeEventListener("pointerup", up);
      divider.removeEventListener("pointercancel", up);
      document.body.classList.remove("resizing");
      save();
    };
    divider.addEventListener("pointermove", move);
    divider.addEventListener("pointerup", up);
    divider.addEventListener("pointercancel", up);
  });
  divider.addEventListener("dblclick", () => { st[which] = DEF[which]; save(); applyLayout(); });
  divider.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 64 : 16, cur = which === "lib" ? eff.lib : eff.chat;
    const dir = which === "lib" ? 1 : -1;
    if (e.key === "ArrowLeft") set(cur - dir * step);
    else if (e.key === "ArrowRight") set(cur + dir * step);
    else if (e.key === "Enter" || e.key === "Home") { st[which] = DEF[which]; applyLayout(); }
    else return;
    e.preventDefault(); save();
  });
}

export function initLayout() {
  app = $("app");
  dragger($("div-lib"), "lib");
  dragger($("div-chat"), "chat");
  $("toggle-lib").addEventListener("click", () => toggle("lib"));
  $("toggle-chat").addEventListener("click", () => toggle("chat"));
  // Alt+1 / Alt+2: by key code, because Alt changes the character on a Mac.
  document.addEventListener("keydown", (e) => {
    if (!e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("input, textarea")) return;
    if (e.code === "Digit1") { e.preventDefault(); toggle("lib"); }
    else if (e.code === "Digit2") { e.preventDefault(); toggle("chat"); }
  });
  new ResizeObserver(() => applyLayout()).observe(app);
  applyLayout();
}
