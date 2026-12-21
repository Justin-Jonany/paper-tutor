// Highlights: the marks the reader made on the open paper. Drawn over each page (so they follow zoom, and come back after
// a reload), listed in the Highlights tab, where one can be found on its page, given a colour or a note, or deleted.
import { $, h } from "./util.js";
import { api, q as enc } from "./api.js";
import { goToPage, onPageRendered, pageView } from "./viewer.js";

const COLOURS = ["yellow", "green", "blue", "pink"];
const HEX = /^#[0-9a-fA-F]{6}$/;
const S = { paper: null, list: [], seq: 0, note: "" };
let reveal = null;   // a highlight to scroll to and flash as soon as its page has been drawn

const byPlace = (a, b) => a.page - b.page || (a.rects[0]?.[1] ?? 0) - (b.rects[0]?.[1] ?? 0) || (a.rects[0]?.[0] ?? 0) - (b.rects[0]?.[0] ?? 0);
const clip = (s, n) => (s.length > n ? s.slice(0, n).trimEnd() + "..." : s);
const swatch = (el, colour) => { if (HEX.test(colour)) el.style.backgroundColor = colour; else el.classList.add("hl-" + (COLOURS.includes(colour) ? colour : "yellow")); };

// ---- on the pages ------------------------------------------------------------------
function drawPage(n) {
  const view = pageView(n);
  if (!view) return;
  view.div.querySelector(":scope > .hl-layer")?.remove();
  const mine = S.list.filter((m) => m.page === n);
  if (!mine.length) return;
  // Percentages of the page, so the marks stay in place whatever the zoom.
  const k = view.viewport.scale, pw = view.viewport.width / k, ph = view.viewport.height / k;
  const layer = h("div", { class: "hl-layer" });
  for (const m of mine) {
    for (const r of m.rects) {
      const el = h("div", { class: "hl", "data-id": m.id, title: m.note || "" });
      swatch(el, m.colour);
      Object.assign(el.style, { left: (r[0] / pw) * 100 + "%", top: (r[1] / ph) * 100 + "%", width: ((r[2] - r[0]) / pw) * 100 + "%", height: ((r[3] - r[1]) / ph) * 100 + "%" });
      layer.append(el);
    }
  }
  view.div.append(layer);
  if (reveal && S.list.find((m) => m.id === reveal)?.page === n) show(reveal);
}
function drawAll() {
  for (const el of document.querySelectorAll("#viewer .page[data-page-number]")) drawPage(Number(el.dataset.pageNumber));
}
function show(id) {
  const els = [...document.querySelectorAll(`#viewer .hl[data-id="${CSS.escape(id)}"]`)];
  if (!els.length) return;
  reveal = null;
  els[0].scrollIntoView({ block: "center", inline: "nearest" });
  for (const el of els) { el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }
  setTimeout(() => els.forEach((el) => el.classList.remove("flash")), 2200);
}
function jump(m) {
  reveal = m.id;
  goToPage(m.page);
  drawPage(m.page);   // a page already drawn is revealed now; otherwise as soon as it has been drawn
}

// ---- the list ----------------------------------------------------------------------
async function change(m, fields) {
  try {
    Object.assign(m, await api("PATCH", `/api/papers/${enc(S.paper)}/highlights/${enc(m.id)}`, fields));
    S.note = "";
  } catch (e) { S.note = "Could not save: " + e.message; }
  drawPage(m.page);
  draw();
}
async function remove(m) {
  try {
    await api("DELETE", `/api/papers/${enc(S.paper)}/highlights/${enc(m.id)}`);
    S.list = S.list.filter((x) => x.id !== m.id);
    S.note = "";
  } catch (e) { S.note = "Could not delete: " + e.message; }
  drawPage(m.page);
  draw();
}
function item(m) {
  const dot = h("span", { class: "hdot" });
  swatch(dot, m.colour);
  const pick = h("select", { "aria-label": "Colour", onchange: (e) => change(m, { colour: e.target.value }) },
    ...(COLOURS.includes(m.colour) ? [] : [h("option", { value: m.colour, text: m.colour, selected: true })]),   // a stored #rrggbb is shown as it is
    ...COLOURS.map((c) => h("option", { value: c, text: c, ...(c === m.colour ? { selected: true } : {}) })));
  const note = h("input", { type: "text", class: "hnote", "aria-label": "Note", placeholder: "Add a note", value: m.note || "", maxlength: "5000" });
  const save = () => { if (note.value !== (m.note || "")) change(m, { note: note.value }); };
  note.addEventListener("change", save);
  note.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); save(); note.blur(); } });
  return h("li", { class: "hl-item", "data-id": m.id },
    h("button", { type: "button", class: "hgo", title: "Show it on its page", onclick: () => jump(m) },
      dot, h("span", { class: "hpg", text: `p. ${m.page}` }), h("span", { class: "htx", text: clip(m.text || "(no text)", 140) })),
    h("div", { class: "hrow" }, pick, note, h("button", { type: "button", class: "hdel", title: "Delete this highlight", "aria-label": "Delete the highlight on page " + m.page, onclick: () => remove(m) }, "×")));
}
function draw() {
  $("hl-note").textContent = S.note || (!S.paper ? "Open a paper to see its highlights."
    : S.list.length ? "" : "No highlights yet. Select text in the PDF and choose Highlight.");
  $("stab-marks").textContent = S.list.length ? `Highlights (${S.list.length})` : "Highlights";
  const focus = document.activeElement?.closest?.("#hl-list li")?.dataset.id;
  const typing = document.activeElement?.classList?.contains("hnote");
  if (typing) return;   // a note being typed is not replaced under the reader's fingers
  $("hl-list").replaceChildren(...S.list.slice().sort(byPlace).map(item));
  if (focus) $("hl-list").querySelector(`li[data-id="${CSS.escape(focus)}"] button`)?.focus();
}

export const highlights = {
  init() { onPageRendered(drawPage); draw(); },
  async setPaper(id) {
    const seq = ++S.seq;
    S.paper = id; S.list = []; S.note = ""; reveal = null;
    draw(); drawAll();
    if (!id) return;
    try {
      const r = await api("GET", `/api/papers/${enc(id)}/highlights`);
      if (seq !== S.seq) return;
      S.list = r.highlights;
    } catch (e) { if (seq === S.seq) S.note = "The highlights could not be loaded: " + e.message; }
    draw(); drawAll();
  },
  // One highlight per quote (per block and page); returns how many were saved.
  async add(quotes) {
    const paper = S.paper;
    let saved = 0;
    for (const q of quotes) {
      try {
        const m = await api("POST", `/api/papers/${enc(paper)}/highlights`, { page: q.page, rects: q.rects, text: q.text, block_id: q.block_id ?? null, colour: "yellow" });
        if (paper !== S.paper) return saved;
        S.list.push(m); saved++; S.note = "";
        drawPage(m.page);
      } catch (e) { S.note = "Could not save the highlight: " + e.message; }
    }
    draw();
    return saved;
  },
  get count() { return S.list.length; },
};
