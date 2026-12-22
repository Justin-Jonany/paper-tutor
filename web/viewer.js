// The PDF viewer: PDF.js's own viewer components inside this page (not its stock viewer.html), so later stages can
// reach the text layer. PDF.js is loaded on first use; everything comes from /vendor/pdfjs.
import { $, clamp, h, store } from "./util.js";

const BASE = "/vendor/pdfjs/";
const ZOOMS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];
let P = null;       // the loaded libraries
let pv = null;      // { eventBus, linkService, findController, viewer }
let task = null;    // the document being loaded
let cur = null;     // { id, doc }
let epoch = 0;      // a stale load must not touch the viewer
let saveTimer = 0;

function loadLibs() {
  P ??= (async () => {
    const pdfjsLib = await import(BASE + "build/pdf.min.mjs");
    globalThis.pdfjsLib = pdfjsLib;   // pdf_viewer.mjs reads it from the global
    pdfjsLib.GlobalWorkerOptions.workerSrc = BASE + "build/pdf.worker.min.mjs";
    const v = await import(BASE + "web/pdf_viewer.mjs");
    return { pdfjsLib, ...v };
  })();
  return P;
}

function setup(libs) {
  if (pv) return pv;
  const eventBus = new libs.EventBus();
  const linkService = new libs.PDFLinkService({ eventBus, externalLinkTarget: libs.LinkTarget.BLANK });
  const findController = new libs.PDFFindController({ eventBus, linkService });
  const viewer = new libs.PDFViewer({
    container: $("vcontainer"), viewer: $("viewer"), eventBus, linkService, findController,
    annotationMode: libs.pdfjsLib.AnnotationMode.ENABLE,   // links work; form widgets and editing stay off
  });
  linkService.setViewer(viewer);
  pv = { eventBus, linkService, findController, viewer, FindState: libs.FindState };
  wire();
  // The pane changes width without the window changing (divider, collapsing a panel): PDF.js only refits on a window
  // resize, so a fit-to-width page would otherwise stay as wide as before and scroll sideways.
  let refit = 0;
  new ResizeObserver(() => {
    if (refit) return;
    refit = requestAnimationFrame(() => {
      refit = 0;
      if (!cur?.doc) return;
      const v = viewer.currentScaleValue;
      if (v === "page-width" || v === "page-fit" || v === "auto") viewer.currentScaleValue = v;
      else viewer.update();
    });
  }).observe($("vcontainer"));
  return pv;
}

// ---- state shown in the toolbar ---------------------------------------------
const msg = (text, retry) => {
  const box = $("vmsg");
  box.replaceChildren();
  box.hidden = !text;
  if (!text) return;
  box.append(h("p", { text }));
  if (retry) box.append(h("button", { type: "button", text: "Try again", onclick: retry }));
};

function toolbar(on) {
  for (const id of ["v-prev", "v-next", "v-page", "v-zout", "v-zin", "v-zoom", "v-fit", "v-find-toggle", "v-region"]) $(id).disabled = !on;
  if (!on) { $("v-pages").textContent = "/ 0"; $("v-page").value = ""; closeFind(); }
}

function zoomLabel(evt) {
  const sel = $("v-zoom");
  const pct = Math.round(evt.scale * 100) + "%";
  let opt = [...sel.options].find((o) => o.value === evt.presetValue) ||
    [...sel.options].find((o) => !o.dataset.custom && o.value === String(evt.scale));
  if (!opt) {   // a zoom between the menu's steps, for example after "+" from fit-width
    opt = sel.querySelector("[data-custom]") || h("option", { "data-custom": "1", "data-label": "" });
    opt.value = String(evt.scale);
    sel.append(opt);
  }
  for (const o of sel.options) o.textContent = o.dataset.label;
  opt.textContent = opt.value === evt.presetValue ? `${opt.dataset.label} ${pct}` : opt.dataset.custom ? pct : opt.dataset.label;
  sel.value = opt.value;
}

function remember() {
  clearTimeout(saveTimer);
  if (!cur || !pv) return;
  const id = cur.id;   // the paper this change belongs to, not whichever is open when the timer fires
  saveTimer = setTimeout(() => {
    if (cur?.id !== id) return;
    store.set("view." + id, { page: pv.viewer.currentPageNumber, zoom: pv.viewer.currentScaleValue });
  }, 250);
}

const ZOOM_WORDS = ["page-width", "page-fit", "auto"];
const goodZoom = (z) => typeof z === "string" && (ZOOM_WORDS.includes(z) || (/^\d*\.?\d+$/.test(z) && z >= 0.25 && z <= 10));

function wire() {
  const { eventBus, viewer, findController, FindState } = pv;
  eventBus.on("pagesinit", () => {
    const saved = store.get("view." + cur.id, {}) || {};
    viewer.currentScaleValue = goodZoom(saved.zoom) ? saved.zoom : "page-width";
    if (Number.isInteger(saved.page) && saved.page > 1 && saved.page <= viewer.pagesCount) viewer.currentPageNumber = saved.page;
    $("v-pages").textContent = "/ " + viewer.pagesCount;
    $("v-page").max = viewer.pagesCount;
    $("v-page").value = viewer.currentPageNumber;
    toolbar(true);   // the controls work only once the pages are laid out
    cur.done();
  });
  eventBus.on("pagerendered", (e) => rendered.forEach((f) => f(e.pageNumber)));
  eventBus.on("pagechanging", (e) => { $("v-page").value = e.pageNumber; remember(); });
  eventBus.on("scalechanging", (e) => { zoomLabel(e); remember(); });
  eventBus.on("updatefindmatchescount", (e) => countText(e.matchesCount));
  eventBus.on("updatefindcontrolstate", (e) => {
    countText(e.matchesCount);
    $("vfind").dataset.state = e.state === FindState.NOT_FOUND ? "none" : "";
    if (e.state === FindState.NOT_FOUND && e.rawQuery) $("v-count").textContent = "Not found";
  });
  $("v-prev").addEventListener("click", () => viewer.previousPage());
  $("v-next").addEventListener("click", () => viewer.nextPage());
  $("v-page").addEventListener("change", () => {
    const n = parseInt($("v-page").value, 10);
    if (Number.isFinite(n)) viewer.currentPageNumber = clamp(n, 1, viewer.pagesCount);
    $("v-page").value = viewer.currentPageNumber;
  });
  $("v-zin").addEventListener("click", () => viewer.increaseScale());
  $("v-zout").addEventListener("click", () => viewer.decreaseScale());
  $("v-fit").addEventListener("click", () => { viewer.currentScaleValue = "page-width"; });
  $("v-zoom").addEventListener("change", () => { viewer.currentScaleValue = $("v-zoom").value; });
  for (const z of ZOOMS) $("v-zoom").append(h("option", { value: String(z), text: Math.round(z * 100) + "%", "data-label": Math.round(z * 100) + "%" }));
  $("v-zoom").prepend(h("option", { value: "page-width", text: "Fit width", "data-label": "Fit width" }),
    h("option", { value: "page-fit", text: "Fit page", "data-label": "Fit page" }));

  $("v-find-toggle").addEventListener("click", () => ($("vfind").hidden ? openFind() : closeFind()));
  $("v-fclose").addEventListener("click", closeFind);
  $("vfind").addEventListener("submit", (e) => { e.preventDefault(); search("again", e.submitter?.id === "v-fprev"); });
  $("v-fprev").addEventListener("click", (e) => { e.preventDefault(); search("again", true); });
  $("v-fnext").addEventListener("click", (e) => { e.preventDefault(); search("again", false); });
  $("v-hl").addEventListener("change", () => search("highlightallchange"));
  $("v-q").addEventListener("input", () => search(""));
  $("v-q").addEventListener("keydown", (e) => {
    if (e.key === "Escape") { closeFind(); $("vcontainer").focus(); }
    else if (e.key === "Enter") { e.preventDefault(); search("again", e.shiftKey); }
  });
  $("v-outline").addEventListener("click", () => {
    const open = $("voutline").hidden;
    $("voutline").hidden = !open;
    $("v-outline").setAttribute("aria-pressed", String(open));
    store.set("outlineOpen", open);
  });
  document.addEventListener("keydown", keys);
}

// ---- find ---------------------------------------------------------------------
function countText(c) {
  $("v-count").textContent = c && c.total ? `${c.current} of ${c.total}` : "";
}
function search(type, back = false) {
  if (!pv) return;
  const query = $("v-q").value;
  if (!query) { pv.eventBus.dispatch("findbarclose", { source: pv }); $("v-count").textContent = ""; return; }
  pv.eventBus.dispatch("find", { source: pv, type, query, caseSensitive: false, entireWord: false, matchDiacritics: false,
    highlightAll: $("v-hl").checked, findPrevious: back });
}
function openFind() { $("vfind").hidden = false; $("v-q").focus(); $("v-q").select(); $("v-find-toggle").setAttribute("aria-pressed", "true"); }
function closeFind() {
  if ($("vfind").hidden) return;
  $("vfind").hidden = true;
  $("v-find-toggle").setAttribute("aria-pressed", "false");
  pv?.eventBus.dispatch("findbarclose", { source: pv });
}

// ---- keys: page and zoom, only while the reader (or nothing) has focus -------------
function keys(e) {
  if (!pv || !cur || e.defaultPrevented) return;
  const el = e.target instanceof HTMLElement ? e.target : document.body;
  const v = pv.viewer, mod = e.ctrlKey || e.metaKey;
  const here = el === document.body || el.closest("#reader");   // page and zoom keys never act from the chat or the library
  if (mod && !e.altKey && e.key.toLowerCase() === "f" && !el.closest("#chat")) { e.preventDefault(); openFind(); return; }
  if (!here) return;
  const zoom = (k) => (k === "=" || k === "+" ? () => v.increaseScale() : k === "-" || k === "_" ? () => v.decreaseScale()
    : k === "0" ? () => { v.currentScaleValue = "page-width"; } : null);
  let act = null;
  if (mod && !e.altKey) {
    act = zoom(e.key);
  } else if (!e.altKey && !el.closest("input, textarea, select")) {
    const wide = $("vcontainer").scrollWidth > $("vcontainer").clientWidth;   // arrows scroll sideways when zoomed in
    if (e.key === "n" || e.key === "j" || (e.key === "ArrowRight" && !wide)) act = () => v.nextPage();
    else if (e.key === "p" || e.key === "k" || (e.key === "ArrowLeft" && !wide)) act = () => v.previousPage();
    else if (e.key === "Home") act = () => { v.currentPageNumber = 1; };
    else if (e.key === "End") act = () => { v.currentPageNumber = v.pagesCount; };
    else act = zoom(e.key);
  }
  if (act) { e.preventDefault(); act(); }
}

// ---- outline ------------------------------------------------------------------
function outlineList(items) {
  const ul = h("ul");
  for (const it of items) {
    const go = h("button", { type: "button", class: "olink", text: it.title || "(untitled)", onclick: () => {
      if (it.dest) pv.linkService.goToDestination(it.dest);
    } });
    const li = h("li");
    if (it.items?.length) li.append(h("details", {}, h("summary", {}, go), outlineList(it.items)));
    else li.append(go);
    ul.append(li);
  }
  return ul;
}
async function showOutline(doc, mine) {
  const items = await doc.getOutline().catch(() => null);
  if (mine !== epoch) return;
  const has = !!items?.length;
  $("v-outline").hidden = !has;
  $("voutline").replaceChildren(...(has ? [outlineList(items)] : []));
  $("voutline").hidden = !(has && store.get("outlineOpen", false));
  $("v-outline").setAttribute("aria-pressed", String(!$("voutline").hidden));
}

// ---- opening --------------------------------------------------------------------
export async function openPdf(id) {
  const mine = ++epoch;
  closeDoc();
  clearTimeout(saveTimer);
  cur = { id };
  cur.laidOut = new Promise((done) => { cur.done = done; });
  toolbarReset();
  $("vempty").hidden = true;
  msg("Loading the PDF...");
  let libs;
  try { libs = await loadLibs(); } catch (e) { P = null; return fail(mine, "The PDF viewer could not start: " + e.message); }
  if (mine !== epoch) return;
  setup(libs);
  const t = libs.pdfjsLib.getDocument({
    url: `/api/papers/${encodeURIComponent(id)}/pdf`,
    cMapUrl: BASE + "cmaps/", cMapPacked: true, standardFontDataUrl: BASE + "standard_fonts/",
    wasmUrl: BASE + "wasm/", iccUrl: BASE + "iccs/",
    disableAutoFetch: true,   // only the pages being read are fetched (range requests), so a large file opens early
    isEvalSupported: false, enableScripting: false,
    verbosity: libs.pdfjsLib.VerbosityLevel.ERRORS,   // its warnings about odd-but-readable files only add noise
  });
  task = t;
  try {
    const doc = await t.promise;
    if (mine !== epoch) { doc.destroy(); return; }
    cur.doc = doc;
    msg("");
    pv.viewer.setDocument(doc);
    pv.linkService.setDocument(doc, null);
    showOutline(doc, mine);
  } catch (e) {
    if (mine !== epoch) return;
    fail(mine, `This PDF could not be shown (${e?.message || e}).`);
  }
}

function fail(mine, text) {
  if (mine !== epoch) return;
  toolbar(false);
  const id = cur?.id;
  msg(text, id ? () => openPdf(id) : null);
}

function toolbarReset() {
  toolbar(false);
  $("v-outline").hidden = true;
  $("voutline").hidden = true;
  $("voutline").replaceChildren();
  $("v-count").textContent = "";
}

function closeDoc() {
  if (pv) { pv.viewer.setDocument(null); pv.linkService.setDocument(null, null); }
  task?.destroy().catch(() => {});
  task = null;
}

export function closePdf() {
  epoch++;
  closeDoc();
  clearTimeout(saveTimer);
  cur = null;
  toolbarReset();
  msg("");
  $("vempty").hidden = false;
}

// For tests and later stages: the viewer's parts.
export const viewerParts = () => pv;

// What the selection, highlight and region code needs: which paper is open, where a page is on screen and at what scale.
const rendered = new Set();
export const onPageRendered = (fn) => rendered.add(fn);   // called with the page number each time a page has been drawn
export const currentPaper = () => cur?.id ?? null;
export const whenLaidOut = () => cur?.laidOut ?? Promise.resolve();   // settles once the open paper's pages can be jumped to
export function pageView(n) {
  if (!pv || !cur?.doc || !(n >= 1 && n <= pv.viewer.pagesCount)) return null;
  const v = pv.viewer.getPageView(n - 1);
  return v?.viewport ? v : null;
}
export function goToPage(n) { if (pv && cur?.doc) pv.viewer.currentPageNumber = clamp(n, 1, pv.viewer.pagesCount); }
