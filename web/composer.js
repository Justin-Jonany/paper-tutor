// The typing box: grows with its content up to a limit, can be dragged taller by its top edge,
// Enter sends and Shift+Enter adds a line. Above it sit the quoted passages and regions the reader is about to send.
import { $, clamp, h } from "./util.js";
import { models } from "./models.js";
import { pictureMark } from "./picture.js";

const AUTO_MAX = 200;   // px the box grows to on its own; past that it scrolls
const MIN_H = 44;
const clip = (s, n) => (s.length > n ? s.slice(0, n).trimEnd() + "..." : s);

export function initComposer(send, onChange) {
  const q = $("q"), grip = $("q-grip"), chips = $("q-chips");
  let manual = 0;   // the height the reader dragged it to (0: none)
  let atts = [];    // quotes and regions waiting to be sent: {type, page, ...}

  function fit() {
    q.style.height = "auto";
    const border = q.offsetHeight - q.clientHeight;
    const room = Math.max(MIN_H, $("chat").clientHeight * 0.6);
    const want = Math.max(manual, Math.min(q.scrollHeight + border, AUTO_MAX), MIN_H);
    q.style.height = Math.min(want, room) + "px";
  }

  function chip(a, i) {
    const x = h("button", { type: "button", class: "qx", "aria-label": "Remove this " + (a.type === "quote" ? "quote" : "region"),
      onclick: () => { atts.splice(i, 1); draw(); q.focus(); } }, "×");
    if (a.type === "region") {
      const mark = pictureMark(models.readsPictures() ? "sent" : models.readsPictures() === false ? "text_only" : "");
      return h("span", { class: "qchip region", title: `Region of page ${a.page}` + (mark ? ": " + mark : "") },
        a.thumb ? h("img", { class: "qthumb", src: a.thumb, alt: `The selected region of page ${a.page}` }) : null,
        h("span", { class: "qpg", text: `Region, p. ${a.page}` }), mark ? h("span", { class: "qmark", text: mark }) : null, x);
    }
    return h("span", { class: "qchip quote", title: clip(a.text, 600) },
      h("span", { class: "qpg", text: `p. ${a.page}` + (a.block_id ? ` · ${a.block_id}` : "") }), h("span", { class: "qtx", text: clip(a.text, 90) }), x);
  }
  function draw() {
    chips.replaceChildren(...atts.map(chip));
    chips.hidden = !atts.length;
    fit();
    onChange?.();
  }

  models.onChange(() => { if (atts.some((a) => a.type === "region")) draw(); });   // the mark follows the loaded model
  q.addEventListener("input", () => { fit(); onChange?.(); });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  window.addEventListener("resize", fit);

  grip.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    grip.setPointerCapture(e.pointerId);
    const y0 = e.clientY, h0 = q.offsetHeight;
    const move = (ev) => { manual = clamp(h0 + (y0 - ev.clientY), MIN_H, Math.max(MIN_H, $("chat").clientHeight * 0.6)); fit(); };
    const up = () => { grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); grip.removeEventListener("pointercancel", up); };
    grip.addEventListener("pointermove", move);
    grip.addEventListener("pointerup", up);
    grip.addEventListener("pointercancel", up);
  });
  grip.addEventListener("dblclick", () => { manual = 0; fit(); });
  fit();

  return {
    fit,
    get attachments() { return atts.slice(); },
    add(list) { atts.push(...list); draw(); },
    // What the box holds, so a draft can be put away and brought back (changing chat must not erase it).
    hasContent: () => !!q.value || atts.length > 0,
    snapshot: () => ({ text: q.value, atts: atts.slice() }),
    restore(d) { q.value = d?.text || ""; atts = d?.atts ? d.atts.slice() : []; draw(); },
    // A line above the box ("Editing ...") with a way out.
    notice(text, cancel) {
      const b = $("q-banner");
      b.replaceChildren(...(text ? [h("span", { text }), h("button", { type: "button", text: "Cancel", onclick: cancel })] : []));
      b.hidden = !text;
      fit();
    },
  };
}
