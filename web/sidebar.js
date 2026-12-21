// The left panel's three tabs: Library, Chats (of the open paper) and Highlights (of the open paper).
import { $, store } from "./util.js";

const TABS = ["lib", "chats", "marks"];

export function showSideTab(name) {
  if (!TABS.includes(name)) name = "lib";
  for (const t of TABS) {
    $("pane-" + t).hidden = t !== name;
    $("stab-" + t).setAttribute("aria-pressed", String(t === name));
  }
  store.set("sideTab", name);
}

export function initSidebar() {
  for (const t of TABS) $("stab-" + t).addEventListener("click", () => showSideTab(t));
  showSideTab(store.get("sideTab", "lib"));
}
