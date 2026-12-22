// The citations code adds to an answer (citations.py): a chip after a sentence, for the passage that fits it best (not
// a passage the model says it used), the underline on a number no passage holds, and the temporary mark on the page a
// chip jumps to. Block labels and the words to mark come from the paper: they only ever go in as text.
import { h } from "./util.js";
import { blocksFor, mergeRects, noteParse } from "./selection.js";
import { currentPaper, goToPage, onPageRendered, pageView, whenLaidOut } from "./viewer.js";

const OPEN = "\uE000", CLOSE = "\uE001";
// Text of an answer can spell the two characters as entities, so a placeholder also carries what no answer can know.
const NONCE = Math.random().toString(36).slice(2, 10);
const PLACE = new RegExp(OPEN + NONCE + ":(\\d+)" + CLOSE, "g");
const BEST = "The passage that fits this sentence best";

// The answer with a placeholder where each chip goes (`at` counts characters, as the server does), before markdown
// renders it. A table's chip goes on a line of its own, or markdown would drop it with the extra cell.
export function placeChips(content, items) {
  const chars = Array.from(content.replace(/[\uE000\uE001]/g, ""));
  const order = items.map((x, i) => [x.at, i]).filter(([at]) => Number.isInteger(at)).sort((a, b) => b[0] - a[0]);
  for (const [at, i] of order) {
    const i0 = Math.min(at, chars.length);
    const line = chars.slice(chars.lastIndexOf("\n", i0 - 1) + 1, i0).join("");
    chars.splice(i0, 0, (line.trimStart().startsWith("|") ? "\n\n" : "") + OPEN + NONCE + ":" + i + CLOSE);
  }
  return chars.join("");
}

// ---- the blocks of a paper: what a chip says and where it goes ---------------------
// Block ids mean something within one parse of a paper only, so the blocks are kept per parse: an answer made after the
// paper was read again gets the new ones, and one already on the page keeps those it was drawn with.
const known = new Map();   // "paper id parse" -> Map(block id -> block), once it has arrived
const waiting = new Map();
function blockMap(paperId, parse, repaint) {
  const key = `${paperId} ${parse || ""}`;
  if (known.has(key)) return known.get(key);
  if (!waiting.has(key)) {
    waiting.set(key, []);
    noteParse(paperId, parse);
    blocksFor(paperId).then((list) => {
      const later = waiting.get(key);
      waiting.delete(key);
      if (!list.length) return;   // could not be read: the next paint asks again
      known.set(key, new Map(list.map((b) => [b.id, b])));
      later.forEach((f) => f());
    });
  }
  waiting.get(key).push(repaint);
  return null;
}
function chipLabel(b) {
  const table = (b.type === "table" || b.type === "caption") && /^(Table|Figure)\b/i.test(b.label || "");
  return table ? `${String(b.label).replace(/[.:]$/, "")}, p. ${b.page}` : `p. ${b.page}`;
}

const WORKED = "a number in this sentence is worked out from others, not printed in the paper";
function chip(paperId, blocks, item, stale) {
  if (stale) return rereadChip(item);
  const b = blocks?.get(item.id);
  const label = b ? chipLabel(b) : `p. ${item.page}`;
  const note = item.computed ? WORKED : "";
  const said = `Show the passage that fits this sentence best, ${label.replace("p. ", "page ")}` + (note ? `. ${note[0].toUpperCase()}${note.slice(1)}` : "");
  return button({ class: "cite" + (note ? " computed" : ""), "aria-label": said, title: [BEST, note].filter(Boolean).join("\n") },
    () => showPassage(paperId, item.id, item.quote, b), label);
}
// The paper has been parsed again since the answer: its block ids may name other passages, so only the stored page is used.
function rereadChip(item) {
  if (!item?.page) return h("span", { class: "cite stale", title: "The paper was read again" }, "source", h("span", { class: "vh", text: ": the paper was read again" }));
  return button({ class: "cite stale", "aria-label": `Show page ${item.page}. The paper was read again, so the passage is not marked`, title: "The paper was read again" },
    async () => { const id = currentPaper(); await whenLaidOut(); if (currentPaper() === id) goToPage(item.page); }, `p. ${item.page}`);
}
// preventDefault: a chip inside a link in the answer must not open the link.
function button(attrs, act, ...kids) {
  return h("button", { type: "button", ...attrs, onclick: (e) => { e.preventDefault(); e.stopPropagation(); act(); }, onauxclick: (e) => e.preventDefault() }, ...kids);
}

// Put the chips where the placeholders are, and underline the numbers no passage holds.
export function decorate(root, { checked, paperId, repaint }) {
  if (checked.uncited?.length) underlineUncited(root, checked.uncited);
  if (!checked.items?.length) return;
  const blocks = checked.stale ? null : blockMap(paperId, checked.blocks, repaint);
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walk.nextNode()) if (walk.currentNode.nodeValue.includes(OPEN)) nodes.push(walk.currentNode);
  for (const n of nodes) {
    const parts = n.nodeValue.split(PLACE);   // text, index, text, index, ..., text
    n.replaceWith(...parts.map((p, i) => (i % 2 ? (checked.items[+p] ? chip(paperId, blocks, checked.items[+p], checked.stale) : "") : p)));
  }
}

const squash = (s) => s.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
const NUM = /(?:(?<![\w.])[+\-−])?(?<![\d.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:%|[kKmM](?![A-Za-z]))?/g;
const ASKED = { in_paper: "From your question; not in the passages the model had", not_in_paper: "From your question, not found in the paper" };
// Each sentence with such a number is found in the shown text by its letters and digits (markdown and chips are not part of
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
  let from = 0, last_ = null;   // one sentence can have two entries: its own numbers and the reader's
  for (const u of uncited) {
    const want = squash(u.text);
    let s = !want ? -1 : last_?.want === want ? last_.s : all.indexOf(want, from);
    if (s < 0) continue;
    last_ = { want, s };
    from = s + want.length;
    const [first, a] = at[s], [last, b] = at[from - 1];
    for (let i = first; i <= last; i++) {
      for (const m of nodes[i].nodeValue.matchAll(NUM)) {
        const end = m.index + m[0].length;
        if ((i === first && end <= a) || (i === last && m.index > b) || !u.numbers.includes(m[0])) continue;
        if (!marks.has(i)) marks.set(i, []);
        marks.get(i).push([m.index, end, u.asked]);
      }
    }
  }
  for (const [i, found] of marks) {
    const n = nodes[i], t = n.nodeValue;
    const frag = document.createDocumentFragment();
    let done = 0;
    for (const [s, e, asked] of found.sort((x, y) => x[0] - y[0])) {
      frag.append(t.slice(done, s), h("u", { class: asked ? "unv asked" : "unv", title: ASKED[asked] || "Not found in the paper text the model had", text: t.slice(s, e) }));
      done = e;
    }
    frag.append(t.slice(done));
    n.replaceWith(frag);
  }
}

// One line for the context panel.
export function citationsLine(c) {
  return `Last answer: ${c.items.length} sentence(s) matched to a passage; `
    + `${c.uncited.filter((u) => !u.asked).length} sentence(s) with a number not found in the paper.`;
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

// The boxes (block units) of a sentence's words on a page, or null. A match inside the block wins; one elsewhere on
// the page is taken only when the sentence is long enough not to be chance.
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

// The box of the printed line that holds most of a table row's cells, within the table's box, or null when none
// stands out.
function findRow(view, row, box) {
  const layer = view.div.querySelector(".textLayer");
  const origin = layer.getBoundingClientRect(), scale = view.viewport.scale;
  const tokens = (t) => t.normalize("NFKC").toLowerCase().match(/\d+(?:[.,]\d+)*|\p{L}{2,}/gu) || [];
  const wanted = new Set(row.replace(/^- /, "").split(";").flatMap((c) => tokens(c.slice(c.lastIndexOf("=") + 1))));
  const lines = [];   // {mid, rect, have}
  for (const span of layer.querySelectorAll("span")) {
    const c = span.getBoundingClientRect();
    const r = [(c.left - origin.left) / scale, (c.top - origin.top) / scale, (c.right - origin.left) / scale, (c.bottom - origin.top) / scale];
    const x = (r[0] + r[2]) / 2, y = (r[1] + r[3]) / 2;
    if (!span.textContent.trim() || (box && (x < box[0] - 2 || x > box[2] + 2 || y < box[1] - 2 || y > box[3] + 2))) continue;
    let line = lines.find((l) => Math.abs(l.mid - y) < (r[3] - r[1]) / 2);
    if (!line) lines.push(line = { mid: y, rect: [...r], have: new Set() });
    line.rect = [Math.min(line.rect[0], r[0]), Math.min(line.rect[1], r[1]), Math.max(line.rect[2], r[2]), Math.max(line.rect[3], r[3])];
    tokens(span.textContent).forEach((t) => line.have.add(t));
  }
  const scored = lines.map((l) => [[...wanted].filter((t) => l.have.has(t)).length, l]).sort((a, b) => b[0] - a[0]);
  const [best, second] = scored;
  return best && best[0] >= Math.max(2, wanted.size / 2) && best[0] > (second?.[0] || 0) ? [best[1].rect] : null;
}

function say(text) {
  let live = document.getElementById("cite-live");
  if (!live) { live = h("div", { id: "cite-live", class: "vh", role: "status" }); document.body.append(live); }
  live.textContent = text;
}

export async function showPassage(paperId, blockId, quote, drawn) {
  const seq = ++jumpSeq;
  const block = drawn || (await blocksFor(paperId)).find((b) => b.id === blockId);
  if (currentPaper() === paperId) await whenLaidOut();   // a jump before the PDF is laid out would be lost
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
  const find = quote?.startsWith("- ") ? findRow : findQuote;
  const words = quote && view.div.querySelector(".textLayer") ? find(view, quote, block.bbox) : null;
  const rects = words || (Array.isArray(block.bbox) ? [block.bbox] : []);
  mark = { page: block.page, rects };
  draw(block.page);
  view.div.querySelector(".cite-mark")?.scrollIntoView({ block: "center", inline: "nearest" });
  say(`Page ${block.page}: ${words ? (quote.startsWith("- ") ? "a table row is" : "a sentence is") : "the passage that fits best is"} highlighted.`);
  markTimer = setTimeout(clearMark, SHOW_MS);
}
