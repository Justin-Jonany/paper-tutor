// Small helpers shared by the page's modules.
export const $ = (id) => document.getElementById(id);

// Build an element. Text always goes in as text, never as markup: paper titles and file names are untrusted.
export function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.filter((k) => k != null && k !== false));
  return e;
}

export function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
export const fmt = (n) => (n ?? 0).toLocaleString();

// localStorage can be blocked or full; the page then just forgets its settings.
export const store = {
  get(key, fallback = null) {
    try { const v = localStorage.getItem("pt." + key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; }
  },
  set(key, value) { try { localStorage.setItem("pt." + key, JSON.stringify(value)); } catch { /* ignore */ } },
  del(key) { try { localStorage.removeItem("pt." + key); } catch { /* ignore */ } },
};

export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
