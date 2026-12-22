// Selecting text in the PDF: a small menu at the selection (Ask, Explain, Add to chat, Highlight). The selection becomes
// quotes, one per block and page, each carrying its exact text, the page, the block it lies in and where it is on the page.
// Coordinates sent to the server are block units: the PDF's own points from the top-left corner of the page, the same
// frame as the `bbox` of the blocks in /api/papers/<id>/blocks: the page as it is shown, after its /Rotate (pdfparse.py
// turns its upright boxes with the page's rotation matrix), so what is measured on screen needs no conversion.
import { $, h } from "./util.js";
import { currentPaper, pageView } from "./viewer.js";

const blocksCache = new Map();   // paper id -> Promise of its blocks
const parses = new Map();   // paper id -> the parse (hash of blocks.json) last named by an answer
// An answer made on another parse than the blocks held here: they are read again.
export function noteParse(id, parse) {
  if (!parse || parses.get(id) === parse) return;
  parses.set(id, parse);
  blocksCache.delete(id);
}
export function blocksFor(id) {
  if (!blocksCache.has(id)) {
    blocksCache.set(id, fetch(`/api/papers/${encodeURIComponent(id)}/blocks`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status))))
      .then((j) => (Array.isArray(j.blocks) ? j.blocks : []))
      .catch(() => { blocksCache.delete(id); return []; }));   // no blocks: quotes just carry no block id
  }
  return blocksCache.get(id);
}

const area = (r) => Math.max(0, r[2] - r[0]) * Math.max(0, r[3] - r[1]);
// The block of `page` holding most of `rect` (block units); the smaller one if two hold the same share, so a table
// wins over a section that happens to surround it. null when no block holds a fair part of it.
export function pickBlock(blocks, page, rect) {
  const total = area(rect);
  if (!total) return null;
  let best = null, share = 0, size = Infinity;
  for (const b of blocks) {
    const bb = b.bbox;
    if (b.page !== page || !Array.isArray(bb) || bb.length !== 4) continue;
    const w = Math.min(bb[2], rect[2]) - Math.max(bb[0], rect[0]);
    const hh = Math.min(bb[3], rect[3]) - Math.max(bb[1], rect[1]);
    if (w <= 0 || hh <= 0) continue;
    const s = (w * hh) / total, a = area(bb);
    if (s > share + 1e-6 || (Math.abs(s - share) <= 1e-6 && a < size)) { best = b; share = s; size = a; }
  }
  return best && share >= 0.25 ? best.id : null;
}

// One box per line of a selection: client rectangles that sit on the same line and touch are joined.
export function mergeRects(rects) {
  const rs = rects.filter((r) => r[2] - r[0] > 0.5 && r[3] - r[1] > 0.5).sort((a, b) => a[1] - b[1] || a[0] - b[0]);
  const out = [];
  for (const r of rs) {
    const l = out[out.length - 1];
    const hh = Math.min(r[3] - r[1], l ? l[3] - l[1] : 0);
    if (l && Math.min(r[3], l[3]) - Math.max(r[1], l[1]) > hh * 0.5 && r[0] <= l[2] + hh) {
      l[0] = Math.min(l[0], r[0]); l[1] = Math.min(l[1], r[1]); l[2] = Math.max(l[2], r[2]); l[3] = Math.max(l[3], r[3]);
    } else out.push([...r]);
  }
  return out.slice(0, 200);   // the server takes at most 200 boxes
}

// ---- reading the selection ---------------------------------------------------------
// The part of `range` inside `root`, or null when nothing of it is there.
function clip(range, root) {
  const r = document.createRange();
  r.selectNodeContents(root);
  if (range.compareBoundaryPoints(Range.START_TO_START, r) > 0) r.setStart(range.startContainer, range.startOffset);
  if (range.compareBoundaryPoints(Range.END_TO_END, r) < 0) r.setEnd(range.endContainer, range.endOffset);
  return r.collapsed ? null : r;
}
// The text the browser would copy for a range: it knows where lines break. The reader's own selection is put back.
function textOf(range) {
  const sel = getSelection();
  const keep = sel.rangeCount ? sel.getRangeAt(0).cloneRange() : null;
  sel.removeAllRanges();
  sel.addRange(range);
  const t = sel.toString();
  sel.removeAllRanges();
  if (keep) sel.addRange(keep);
  return t.replace(/ /g, " ").trim();
}

// The quotes of the current selection: [{text, page, block_id, rects}] in reading order, or [] when none of it is on a page.
export async function readSelection() {
  const sel = getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount) return [];
  const range = sel.getRangeAt(0);
  const viewer = $("viewer"), id = currentPaper();
  if (!id || !viewer.contains(range.commonAncestorContainer)) return [];
  const blocks = await blocksFor(id);
  const out = [];
  for (const pageEl of viewer.querySelectorAll(".page[data-page-number]")) {
    const layer = pageEl.querySelector(".textLayer");
    const page = Number(pageEl.dataset.pageNumber), view = pageView(page);
    if (!layer || !view || !range.intersectsNode(layer)) continue;
    const part = clip(range, layer);
    if (!part) continue;
    const at = layer.getBoundingClientRect(), k = view.viewport.scale;
    const units = (r) => [(r.left - at.left) / k, (r.top - at.top) / k, (r.right - at.left) / k, (r.bottom - at.top) / k];
    // The pieces of text under the selection, each with the block it lies in.
    const pieces = [];
    const walk = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (!part.intersectsNode(n)) continue;
      const nr = clip(part, n);
      if (!nr || !nr.toString().trim()) continue;
      const rs = [...nr.getClientRects()].map(units);
      if (!rs.length) continue;
      const box = [Math.min(...rs.map((r) => r[0])), Math.min(...rs.map((r) => r[1])), Math.max(...rs.map((r) => r[2])), Math.max(...rs.map((r) => r[3]))];
      pieces.push({ nr, rects: rs, block: pickBlock(blocks, page, box) });
    }
    // Consecutive pieces in the same block make one quote.
    const groups = [];
    for (const p of pieces) {
      const g = groups[groups.length - 1];
      if (g && g.block === p.block) g.pieces.push(p); else groups.push({ block: p.block, pieces: [p] });
    }
    for (const g of groups) {
      let text;
      if (groups.length === 1) text = textOf(part);
      else {
        const gr = document.createRange();
        gr.setStart(g.pieces[0].nr.startContainer, g.pieces[0].nr.startOffset);
        gr.setEnd(g.pieces.at(-1).nr.endContainer, g.pieces.at(-1).nr.endOffset);
        text = textOf(gr);
      }
      if (text) out.push({ text, page, block_id: g.block, rects: mergeRects(g.pieces.flatMap((p) => p.rects)) });
    }
  }
  return out;
}

// ---- the menu ----------------------------------------------------------------------------
export function initSelection(actions) {
  const menu = h("div", { id: "selmenu", role: "toolbar", "aria-label": "What to do with the selected text", hidden: true });
  let quotes = [], sig = "", dismissed = "", timer = 0, pointer = false, token = 0;
  const go = (name) => () => { const q = quotes; hide(); getSelection().removeAllRanges(); if (q.length) actions[name](q); };
  for (const [label, name, tip] of [["Ask", "ask", "Put the passage in the typing box"], ["Explain", "explain", "Ask for an explanation of it now"],
    ["Add to chat", "add", "Add it to the next question"], ["Highlight", "highlight", "Mark it on the page"]]) {
    menu.append(h("button", { type: "button", "data-act": name, title: tip, text: label, onclick: go(name) }));
  }
  menu.addEventListener("mousedown", (e) => e.preventDefault());   // pressing a button must not drop the selection
  document.body.append(menu);

  function hide() { menu.hidden = true; quotes = []; }
  const where = () => {
    const sel = getSelection();
    if (!sel.rangeCount) return "";
    const r = sel.getRangeAt(0);
    return [r.startContainer, r.startOffset, r.endContainer, r.endOffset].map((x) => (x instanceof Node ? x.nodeName : x)).join("|") + "|" + sel.toString().length;
  };
  const same = (a, b) => a === b;

  async function update() {
    const sel = getSelection();
    if (!sel || sel.isCollapsed || !sel.rangeCount || !$("viewer").contains(sel.getRangeAt(0).commonAncestorContainer)) { hide(); sig = ""; dismissed = ""; return; }
    const now = where();
    if (same(now, sig) && !menu.hidden) return;
    if (same(now, dismissed)) return;
    const mine = ++token;
    const found = await readSelection();
    if (mine !== token) return;
    if (!found.length) { hide(); return; }
    quotes = found; sig = where();
    const rs = [...getSelection().getRangeAt(0).getClientRects()].filter((r) => r.width > 1);
    const last = rs.at(-1);
    if (!last) { hide(); return; }
    menu.hidden = false;
    const w = menu.offsetWidth, hh = menu.offsetHeight;
    const left = Math.max(6, Math.min(innerWidth - w - 6, last.right - w));
    const below = last.bottom + 6 + hh < innerHeight;
    menu.style.left = left + "px";
    menu.style.top = (below ? last.bottom + 6 : Math.max(6, last.top - hh - 6)) + "px";
  }
  const soon = () => { clearTimeout(timer); timer = setTimeout(() => { if (!pointer) update(); }, 120); };

  document.addEventListener("pointerdown", (e) => { if (!menu.contains(e.target)) { pointer = true; hide(); } }, true);
  document.addEventListener("pointerup", () => { pointer = false; soon(); }, true);
  document.addEventListener("pointercancel", () => { pointer = false; }, true);
  document.addEventListener("selectionchange", soon);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !menu.hidden) { e.stopPropagation(); dismissed = where(); hide(); }
  }, true);
  $("vcontainer").addEventListener("scroll", () => { if (!menu.hidden) hide(); }, { passive: true });
  window.addEventListener("resize", hide);
}
