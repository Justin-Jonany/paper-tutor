// "Select region": drag a rectangle on a page; the part of the page that was drawn is cropped to a PNG and handed on.
import { $, clamp } from "./util.js";
import { pageView, currentPaper } from "./viewer.js";

const MAX_SIDE = 1600;       // longest side of the picture sent, in pixels
const MAX_PIXELS = 1_500_000;
const THUMB = 64;
const MIN_DRAG = 12;         // a smaller rectangle is a stray click

export function initRegion({ onRegion, onProblem }) {
  const cap = $("region-cap"), box = $("region-box"), button = $("v-region");
  let on = false, drag = null;

  function set(value) {
    on = value && !button.disabled;
    cap.hidden = !on;
    box.hidden = true;
    button.setAttribute("aria-pressed", String(on));
    $("vwrap").classList.toggle("selecting", on);
    drag = null;
  }
  button.addEventListener("click", () => set(!on));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && on) { e.stopPropagation(); e.preventDefault(); set(false); } }, true);
  // The overlay hides the pages from the wheel; pass it on so the reader can scroll to the next page.
  cap.addEventListener("wheel", (e) => { $("vcontainer").scrollBy(e.deltaX, e.deltaY); e.preventDefault(); }, { passive: false });
  new MutationObserver(() => { if (button.disabled && on) set(false); }).observe(button, { attributes: true, attributeFilter: ["disabled"] });

  const pageAt = (x, y) => [...document.querySelectorAll("#viewer .page[data-page-number]")].find((p) => {
    const r = p.getBoundingClientRect();
    return x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
  });

  cap.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const el = pageAt(e.clientX, e.clientY);
    if (!el) return;
    e.preventDefault();
    cap.setPointerCapture(e.pointerId);
    const r = el.getBoundingClientRect();
    drag = { el, r, x0: e.clientX, y0: e.clientY, x1: e.clientX, y1: e.clientY };
  });
  cap.addEventListener("pointermove", (e) => {
    if (!drag) return;
    drag.x1 = clamp(e.clientX, drag.r.left, drag.r.right);
    drag.y1 = clamp(e.clientY, drag.r.top, drag.r.bottom);
    const w = $("vwrap").getBoundingClientRect();
    const x = Math.min(drag.x0, drag.x1), y = Math.min(drag.y0, drag.y1);
    Object.assign(box.style, { left: x - w.left + "px", top: y - w.top + "px", width: Math.abs(drag.x1 - drag.x0) + "px", height: Math.abs(drag.y1 - drag.y0) + "px" });
    box.hidden = false;
  });
  cap.addEventListener("pointerup", async (e) => {
    if (!drag) return;
    const d = drag;
    const paper = currentPaper();   // before any await: the reader may open another paper while the crop is encoded
    drag = null;
    box.hidden = true;
    d.x1 = clamp(e.clientX, d.r.left, d.r.right);
    d.y1 = clamp(e.clientY, d.r.top, d.r.bottom);
    const x0 = Math.min(d.x0, d.x1), y0 = Math.min(d.y0, d.y1), x1 = Math.max(d.x0, d.x1), y1 = Math.max(d.y0, d.y1);
    if (x1 - x0 < MIN_DRAG || y1 - y0 < MIN_DRAG) return;
    const page = Number(d.el.dataset.pageNumber), view = pageView(page);
    const canvas = d.el.querySelector("canvas");
    if (!view || !canvas || !canvas.width) { onProblem("That page is still being drawn. Try again in a moment."); return; }
    // The crop is drawn from the PDF page itself, not copied from the canvas on screen: at high zoom PDF.js keeps that
    // canvas small (it is capped in pixels) and stretches it, so a copy would be blurry. About twice the size on screen
    // is sharp enough to read, within the same caps as before.
    const cr = canvas.getBoundingClientRect();
    // The page's place and scale are read now, with the corner above: both change if the reader scrolls or zooms
    // while the crop renders, and the box sent to the server must be the area that was dragged.
    const sc = view.viewport.scale, pr = d.el.getBoundingClientRect();
    const ox = x0 - cr.left, oy = y0 - cr.top, cw = x1 - x0, ch = y1 - y0;   // on-screen pixels, from the page's corner
    const f = Math.min(2, MAX_SIDE / Math.max(cw, ch), Math.sqrt(MAX_PIXELS / (cw * ch)));
    const out = document.createElement("canvas");
    out.width = Math.max(1, Math.round(cw * f)); out.height = Math.max(1, Math.round(ch * f));
    try {
      await view.pdfPage.render({ canvasContext: out.getContext("2d"),
        viewport: view.pdfPage.getViewport({ scale: view.viewport.scale * f, rotation: view.viewport.rotation, offsetX: -ox * f, offsetY: -oy * f }) }).promise;
    } catch { onProblem("The region could not be cut out of the page."); return; }
    const thumb = document.createElement("canvas");
    const t = Math.min(1, THUMB / Math.max(out.width, out.height));
    thumb.width = Math.max(1, Math.round(out.width * t)); thumb.height = Math.max(1, Math.round(out.height * t));
    thumb.getContext("2d").drawImage(out, 0, 0, thumb.width, thumb.height);
    const blob = await new Promise((res) => out.toBlob(res, "image/png"));
    if (!blob) { onProblem("The region could not be cut out of the page."); return; }
    // The rectangle in block units, as the blocks' bounding boxes are given.
    const boxUnits = [(x0 - pr.left) / sc, (y0 - pr.top) / sc, (x1 - pr.left) / sc, (y1 - pr.top) / sc].map((v) => Math.round(v * 10) / 10);
    onRegion({ paper, page, box: boxUnits, blob, thumb: thumb.toDataURL("image/png") });
  });
  return { leave: () => set(false), get active() { return on; } };
}
