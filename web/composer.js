// The typing box: grows with its content up to a limit, can be dragged taller by its top edge,
// Enter sends and Shift+Enter adds a line.
import { $, clamp } from "./util.js";

const AUTO_MAX = 200;   // px the box grows to on its own; past that it scrolls
const MIN_H = 44;

export function initComposer(send) {
  const q = $("q"), grip = $("q-grip");
  let manual = 0;   // the height the reader dragged it to (0: none)

  function fit() {
    q.style.height = "auto";
    const border = q.offsetHeight - q.clientHeight;
    const room = Math.max(MIN_H, $("chat").clientHeight * 0.6);
    const want = Math.max(manual, Math.min(q.scrollHeight + border, AUTO_MAX), MIN_H);
    q.style.height = Math.min(want, room) + "px";
  }

  q.addEventListener("input", fit);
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
  return { fit };
}
