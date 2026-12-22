// Citations in an answer: the chips that stand for `[b22 "quote"]`, the warnings the server's check gave them, and the
// temporary mark on the page a chip jumps to. The syntax is the one citations.py reads: change both together.
// Quotes are model output and block labels come from the paper: both only ever go in as text.
import { h } from "./util.js";
import { blocksFor, mergeRects } from "./selection.js";
import { currentPaper, goToPage, onPageRendered, pageView } from "./viewer.js";

const QUOTE = String.raw`(?:"((?:[^"\n]|"(?!\s*\]))*)"|“([^”\n]*(?:”(?!\s*\])[^”\n]*)*)”)`;
// Code and math first, left to right, so nothing inside them is taken for a citation.
const SCAN = new RegExp(
  String.raw`(\x60\x60\x60[\s\S]*?(?:\x60\x60\x60|$)|~~~[\s\S]*?(?:~~~|$)|\x60[^\x60\n]*\x60|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)` +
  String.raw`|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$]))` +
  String.raw`|\[(b\d+(?:\s*[,;]\s*b\d+)*)(?![\w])(?:\s*[:,]?\s*` + QUOTE + String.raw`\s*\]|[^\[\]\n]*\])`, "g");
const OPEN = "\uE000", CLOSE = "\uE001";
const PLACE = new RegExp(OPEN + "(\\d+)" + CLOSE, "g");
const WHY = { unknown: "unknown passage", quote_not_found: "not found in the cited passage", number_not_found: "this number is not in the cited passage" };

// The answer with a placeholder where each citation stood, so markdown never sees the quote, and the citations.
// While the answer is still being written, a citation that is not closed yet is held back.
export function takeCitations(content, writing) {
  let src = content.replace(/[\uE000\uE001]/g, "");
  if (writing) src = src.replace(/\[b\d*[^\]\n]*$|\[$/, "");
  const cites = [];
  const text = src.replace(SCAN, (all, skip, ids, q1, q2) => {
    if (skip) return all;
    const quote = (q1 ?? q2 ?? "").trim();
    return ids.match(/b\d+/g).map((id, i) => {
      cites.push({ id, quote: i ? "" : quote });
      return OPEN + (cites.length - 1) + CLOSE;
    }).join("");
  });
  return { text, cites };
}

// ---- the blocks of a paper: what a chip says and where it goes ---------------------
const known = new Map();   // paper id -> Map(block id -> block), once it has arrived
const waiting = new Map();
function blockMap(paperId, repaint) {
  if (known.has(paperId)) return known.get(paperId);
  if (!waiting.has(paperId)) {
    waiting.set(paperId, []);
    blocksFor(paperId).then((list) => {
      const later = waiting.get(paperId);
      waiting.delete(paperId);
      if (!list.length) return;   // could not be read: the next paint asks again
      known.set(paperId, new Map(list.map((b) => [b.id, b])));
      later.forEach((f) => f());
    });
  }
  waiting.get(paperId).push(repaint);
  return null;
}
function chipLabel(b) {
  const table = (b.type === "table" || b.type === "caption") && /^(Table|Figure)\b/i.test(b.label || "");
  return table ? `${String(b.label).replace(/[.:]$/, "")}, p. ${b.page}` : `p. ${b.page}`;
}

function chip(paperId, blocks, c, item) {
  const b = blocks?.get(c.id);
  const status = item?.status || (blocks && !b ? "unknown" : "ok");
  const why = status === "ok" ? "" : WHY[status] || "";
  if (status === "unknown" || (blocks && !b)) {   // nowhere to go: never a button
    return h("span", { class: "cite bad", title: WHY.unknown }, h("span", { "aria-hidden": "true", text: "? !" }), h("span", { class: "vh", text: "Citation of an unknown passage" }));
  }
  const label = b ? chipLabel(b) : item?.page ? `p. ${item.page}` : "source";
  const said = `Show the cited passage, ${label.replace("p. ", "page ")}` + (c.quote ? `: "${c.quote}"` : "") + (why ? `. Warning: ${why}` : "");
  return h("button", { type: "button", class: "cite" + (why ? " bad" : ""), "aria-label": said, title: [c.quote && `"${c.quote}"`, why].filter(Boolean).join("\n") || "Show this passage",
    onclick: () => showPassage(paperId, c.id, c.quote) },
    label, why ? h("span", { class: "cmark", "aria-hidden": "true", text: " !" }) : null);
}

// Put the chips where the placeholders are, and underline the numbers the check found without a citation.
export function decorate(root, { cites, checked, paperId, repaint }) {
  if (checked?.uncited?.length) underlineUncited(root, checked.uncited);
  if (!cites.length) return;
  const blocks = blockMap(paperId, repaint);
  // The server's results are in the answer's order; each is matched by what it cites, so a difference between the two
  // readers of the syntax cannot put a warning on the wrong chip.
  const pool = [...(checked?.items || [])];
  const items = cites.map((c) => {
    const i = pool.findIndex((x) => x.id === c.id && (x.quote || "") === c.quote);
    return i < 0 ? null : pool.splice(i, 1)[0];
  });
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walk.nextNode()) if (walk.currentNode.nodeValue.includes(OPEN)) nodes.push(walk.currentNode);
  for (const n of nodes) {
    const parts = n.nodeValue.split(PLACE);   // text, index, text, index, ..., text
    n.replaceWith(...parts.map((p, i) => (i % 2 ? (cites[+p] ? chip(paperId, blocks, cites[+p], items[+p]) : "") : p)));
  }
}

const squash = (s) => s.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
const NUM = /(?:(?<![\w.])[+\-−])?(?<![\d.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:%|[kKmM](?![A-Za-z]))?/g;
// Each uncited sentence is found in the shown text by its letters and digits (markdown and chips are not part of
// either), and only its own numbers are underlined.
function underlineUncited(root, uncited) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentElement.closest(".katex, pre, code") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT) });
  const nodes = [], at = [];   // at[i]: [node index, offset] of the i-th kept character
  let all = "";
  while (walk.nextNode()) {
    const n = walk.currentNode, t = n.nodeValue.replace(PLACE, (m) => " ".repeat(m.length));
    nodes.push(n);
    for (let i = 0; i < t.length; i++) {
      const k = squash(t[i]);
      all += k;
      for (let j = 0; j < k.length; j++) at.push([nodes.length - 1, i]);
    }
  }
  const marks = new Map();   // node index -> [[start, end]]
  let from = 0;
  for (const u of uncited) {
    const want = squash(u.text);
    let s = want ? all.indexOf(want, from) : -1;
    if (s < 0) continue;
    from = s + want.length;
    const [first, a] = at[s], [last, b] = at[from - 1];
    for (let i = first; i <= last; i++) {
      for (const m of nodes[i].nodeValue.matchAll(NUM)) {
        const end = m.index + m[0].length;
        if ((i === first && end <= a) || (i === last && m.index > b) || !u.numbers.includes(m[0])) continue;
        if (!marks.has(i)) marks.set(i, []);
        marks.get(i).push([m.index, end]);
      }
    }
  }
  for (const [i, found] of marks) {
    const n = nodes[i], t = n.nodeValue;
    const frag = document.createDocumentFragment();
    let done = 0;
    for (const [s, e] of found) {
      frag.append(t.slice(done, s), h("u", { class: "unv", title: "No citation for this number", text: t.slice(s, e) }));
      done = e;
    }
    frag.append(t.slice(done));
    n.replaceWith(frag);
  }
}

// One line for the context panel.
export function citationsLine(c) {
  const bad = c.items.filter((x) => x.status !== "ok").length;
  return `Citations in the last answer: ${c.items.length}, ${c.items.length - bad} found, ${bad} with a warning; `
    + `${c.uncited.length} sentence(s) with a number and no citation.`;
}

// ---- the mark on the page ------------------------------------------------------------
const SHOW_MS = 6000;
let mark = null;      // {page, rects} shown now, in block units
let markTimer = 0, jumpSeq = 0;

function draw(n) {
  const view = pageView(n);
  if (!view) return;
  view.div.querySelector(":scope > .cite-layer")?.remove();
  if (!mark || mark.page !== n) return;
  const k = view.viewport.scale, pw = view.viewport.width / k, ph = view.viewport.height / k;
  view.div.append(h("div", { class: "cite-layer" }, ...mark.rects.map((r) => {
    const el = h("div", { class: "cite-mark" });
    Object.assign(el.style, { left: (r[0] / pw) * 100 + "%", top: (r[1] / ph) * 100 + "%", width: ((r[2] - r[0]) / pw) * 100 + "%", height: ((r[3] - r[1]) / ph) * 100 + "%" });
    return el;
  })));
}
onPageRendered(draw);
function clearMark() {
  clearTimeout(markTimer);
  const was = mark;
  mark = null;
  if (was) draw(was.page);
}

// The boxes (block units) of the quote's own words on a page, or null. A match inside the block wins; one elsewhere on
// the page is taken only when the quote is long enough not to be chance.
function findQuote(view, quote, box) {
  const layer = view.div.querySelector(".textLayer");
  const walk = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
  const at = [];
  let all = "";
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    for (let i = 0; i < n.nodeValue.length; i++) {
      const k = squash(n.nodeValue[i]);
      all += k;
      for (let j = 0; j < k.length; j++) at.push([n, i]);
    }
  }
  const origin = layer.getBoundingClientRect(), scale = view.viewport.scale;
  const rectsOf = (s, len) => {
    const r = document.createRange();
    r.setStart(...at[s]);
    r.setEnd(at[s + len - 1][0], at[s + len - 1][1] + 1);
    return mergeRects([...r.getClientRects()].map((c) => [(c.left - origin.left) / scale, (c.top - origin.top) / scale, (c.right - origin.left) / scale, (c.bottom - origin.top) / scale]));
  };
  const inside = (rects) => box && rects.every((r) => (r[0] + r[2]) / 2 >= box[0] - 2 && (r[0] + r[2]) / 2 <= box[2] + 2 && (r[1] + r[3]) / 2 >= box[1] - 2 && (r[1] + r[3]) / 2 <= box[3] + 2);
  const found = [];
  let next = 0;
  for (const part of quote.split(/\.{3}|…/).map(squash).filter(Boolean)) {
    let pick = null;
    for (let s = all.indexOf(part, next); s >= 0; s = all.indexOf(part, s + 1)) {
      if ((/^\d/.test(part) && /\d/.test(all[s - 1] || "")) || (/\d$/.test(part) && /\d/.test(all[s + part.length] || ""))) continue;
      const rects = rectsOf(s, part.length);
      if (inside(rects)) { pick = { s, rects }; break; }
      if (!pick && part.length >= 12) pick = { s, rects };
    }
    if (!pick) return null;
    found.push(...pick.rects);
    next = pick.s + part.length;
  }
  return found.length ? found : null;
}

function say(text) {
  let live = document.getElementById("cite-live");
  if (!live) { live = h("div", { id: "cite-live", class: "vh", role: "status" }); document.body.append(live); }
  live.textContent = text;
}

export async function showPassage(paperId, blockId, quote) {
  const seq = ++jumpSeq;
  const block = (await blocksFor(paperId)).find((b) => b.id === blockId);
  if (seq !== jumpSeq || !block || currentPaper() !== paperId) return;
  clearMark();
  goToPage(block.page);
  // The page and its text layer are drawn after the jump; a page that never gets one still gets the block's box.
  let view = null;
  for (let i = 0; i < 60; i++) {
    view = pageView(block.page);
    if (view?.div.querySelector(".textLayer .endOfContent")) break;
    await new Promise((r) => setTimeout(r, 100));
    if (seq !== jumpSeq || currentPaper() !== paperId) return;
  }
  if (!view) return;
  const words = quote && view.div.querySelector(".textLayer") ? findQuote(view, quote, block.bbox) : null;
  const rects = words || (Array.isArray(block.bbox) ? [block.bbox] : []);
  mark = { page: block.page, rects };
  draw(block.page);
  view.div.querySelector(".cite-mark")?.scrollIntoView({ block: "center", inline: "nearest" });
  say(`Page ${block.page}: ${words ? "the quoted words are" : "the cited passage is"} highlighted.`);
  markTimer = setTimeout(clearMark, SHOW_MS);
}
