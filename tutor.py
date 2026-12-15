#!/usr/bin/env python3
"""Local paper tutor: a small web app in front of an OpenAI-compatible engine
(llama-server). Its papers are the ready ones in the library (library.py, which
needs PyMuPDF; the rest is standard library). The only outside request is an
arXiv download the user asks for.

    python3 tutor.py --engine http://127.0.0.1:8080 --port 8765

Every token count shown to the user is measured with the engine's /tokenize,
never estimated.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
from collections import Counter
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import library

HERE = Path(__file__).parent

# ---- settings ---------------------------------------------------------------
# The engine URL is the one place that names llama.cpp. Another engine must
# also offer /tokenize and /detokenize, or token counts cannot be measured.
CFG = {
    "engine": "http://127.0.0.1:8080",
    "context_dir": HERE / "context",
    "data_dir": Path(os.environ.get("DATA_DIR") or HERE / "data"),   # the library lives in <data_dir>/library
    "ctx": 40960,
    "fixed_limit": 28000,
    "tool_cap": 2500,
    "max_tool_calls": 4,
    "max_gen": 2048,
    "temperature": 0.2,
}

# Notes files are optional: a path listed here that does not exist is reported
# as MISSING. NOTES maps a paper id to {"dir": ..., "loaded": [...], "search_only": [...]};
# a paper without an entry has no notes, and none ship. system.md is always loaded.
ALWAYS = ["system.md"]
NOTES = {}
# Sections dropped first when the fixed prompt is over its limit, in this order.
DROP_ORDER = [
    ("related work", re.compile(r"related work|prior work|literature", re.I)),
    ("statements", re.compile(r"statement|ethic|broader impact|reproducib|disclosure|declaration", re.I)),
    ("acknowledgments and AI use", re.compile(r"acknowledg|\bai use\b|use of (?:llm|ai)", re.I)),
    ("the conclusion", re.compile(r"conclusion", re.I)),
    ("the experimental setup", re.compile(r"experimental setup|experiments? setup|^\d+\s+setup", re.I)),
    ("the introduction", re.compile(r"introduction", re.I)),
]
# Last resort keeps method and results as long as anything else is left.
KEEP_LAST = re.compile(r"method|result", re.I)

RESERVE_TOOL = 2500   # room kept for one tool result when trimming history
MARGIN = 300          # chat-template overhead


class EngineError(Exception):
    pass


# ---- engine access ----------------------------------------------------------
def _engine_conn():
    u = urllib.parse.urlparse(CFG["engine"])
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600), u.path.rstrip("/")


def engine_json(path, payload=None, timeout=120):
    conn, base = _engine_conn()
    conn.timeout = timeout
    try:
        if payload is None:
            conn.request("GET", base + path)
        else:
            conn.request("POST", base + path, json.dumps(payload),
                         {"Content-Type": "application/json"})
        r = conn.getresponse()
        body = r.read()
        if r.status != 200:
            raise EngineError(f"engine {path} returned HTTP {r.status}: {body[:200]!r}")
        return json.loads(body)
    except (OSError, http.client.HTTPException) as e:
        raise EngineError(f"engine not reachable at {CFG['engine']}: {e}") from e
    finally:
        conn.close()


_tok_cache = {}


def tokens_of(text):
    key = hashlib.sha1(text.encode()).hexdigest()
    if key not in _tok_cache:
        if len(_tok_cache) > 400:
            _tok_cache.clear()
        _tok_cache[key] = engine_json("/tokenize", {"content": text})["tokens"]
    return _tok_cache[key]


def count_tokens(text):
    return len(tokens_of(text)) if text else 0


def cut_to_tokens(text, n):
    return engine_json("/detokenize", {"tokens": tokens_of(text)[:n]})["content"]


def engine_model():
    """The model name the engine reports, or None."""
    try:
        return engine_json("/v1/models", timeout=2)["data"][0]["id"]
    except (EngineError, KeyError, IndexError, TypeError):
        return None


def engine_ctx():
    """The context the engine really has; the page must not claim more."""
    try:
        props = engine_json("/props", timeout=10)
        return int(props["default_generation_settings"]["n_ctx"])
    except (EngineError, KeyError, TypeError, ValueError):
        return None


# ---- papers and notes -------------------------------------------------------
_lib = None


def lib():
    """The library under the current data dir; a new one when the data dir has changed."""
    global _lib
    root = Path(CFG["data_dir"]) / "library"
    if _lib is None or _lib.root != root:
        _lib = library.Library(root)
    return _lib


def load_paper(pid):
    return lib().load_paper(pid)


def resolve_paper(name, default_id):
    """A ready paper's id, or None. Anything that is not an id in the library is unknown."""
    if name is None:
        name = default_id
    if not isinstance(name, str):
        return None
    name = name.strip() or default_id
    return name if load_paper(name) else None


def note_state(rel):
    """('ok', text) | ('missing', None) | ('error', reason): a bad file is reported, never fatal."""
    path = CFG["context_dir"] / rel
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "missing", None
    except IsADirectoryError:
        return "missing", None
    except UnicodeDecodeError:
        return "error", "not valid UTF-8"
    except OSError as e:
        return "error", e.strerror or "unreadable"
    return ("ok", text) if text.strip() else ("missing", None)


def read_note(rel):
    st, text = note_state(rel)
    return text if st == "ok" else None


# ---- fixed prompt -----------------------------------------------------------
def build_fixed(pid):
    """Return (text, items, dropped, notices). Items are the panel rows."""
    spec = NOTES.get(pid, {})
    parts = []   # dicts: name, kind, text|None, status
    for f in ALWAYS:
        parts.append({"name": f, "kind": "file", "rel": f})
    for f in spec.get("loaded", []):
        parts.append({"name": f"{spec['dir']}/{f}", "kind": "file", "rel": f"{spec['dir']}/{f}"})
    paper = load_paper(pid)
    if paper is None:
        raise EngineError(f"paper {pid!r} is not ready")
    main_secs = [s for s in paper["sections"] if not s["appendix"]]
    parts.append({"name": "paper header", "kind": "head",
                  "text": f"=== PAPER: {paper['title']} (id {paper['id']}) ===\n"
                          "Main text only. The appendix is reachable with the tools."})
    for i, s in enumerate(main_secs):
        parts.append({"name": f"paper: {s['title']}", "kind": "section", "idx": i,
                      "text": f"## {s['title']}\n{s['text']}"})
    for p in parts:
        if p["kind"] == "file":
            st, body = note_state(p["rel"])
            if st != "ok":
                p["status"] = "missing" if st == "missing" else "error"
                p["reason"] = body
                p["text"] = None
            else:
                p["status"] = "loaded"
                p["text"] = f"=== FILE: {p['rel']} ===\n{body.strip()}"
        else:
            p["status"] = "loaded"
    for p in parts:
        p["tokens"] = count_tokens(p["text"]) if p.get("text") else 0

    def total():
        return sum(p["tokens"] for p in parts if p["status"] == "loaded")

    dropped = []

    def drop(p, reason):
        p["status"] = "dropped"
        dropped.append({"name": p["name"], "tokens": p["tokens"], "reason": reason})

    def build():
        loaded = [p for p in parts if p["status"] == "loaded"]
        missing = [p["name"] for p in parts if p["status"] == "missing"]
        broken = [f"{p['name']} ({p['reason']})" for p in parts if p["status"] == "error"]
        gone = [p["name"].replace("paper: ", "") for p in parts if p["status"] == "dropped"]
        lines = []
        if missing:
            lines.append("Notes files that do not exist, so you have no notes from them: "
                         + ", ".join(missing) + ".")
        if broken:
            lines.append("Notes files that could not be read: " + ", ".join(broken) + ".")
        if gone:
            lines.append("Paper sections NOT loaded here (use read_section to read them): "
                         + "; ".join(gone) + ".")
        notice = None
        if lines:
            notice = {"name": "loading notice", "kind": "notice", "status": "loaded",
                      "text": "=== LOADING NOTICE ===\n" + "\n".join(lines)}
            notice["tokens"] = count_tokens(notice["text"])
        texts = [p["text"] for p in loaded] + ([notice["text"]] if notice else [])
        return "\n\n".join(texts), notice

    for label, rx in DROP_ORDER:
        if total() <= CFG["fixed_limit"]:
            break
        for p in parts:
            if p["kind"] == "section" and p["status"] == "loaded" and rx.search(p["name"]):
                drop(p, f"over the {CFG['fixed_limit']:,}-token limit: {label} go first")
    # Still over: drop the remaining sections from the end, method and results last.
    for protect in (True, False):
        for p in reversed(parts):
            if total() <= CFG["fixed_limit"]:
                break
            if p["kind"] == "section" and p["status"] == "loaded" and p["idx"] > 0 \
                    and not (protect and KEEP_LAST.search(p["name"].replace("paper: ", ""))):
                drop(p, "still over the limit: least useful remaining section"
                     + ("" if protect else " (method/results; the notes need trimming)"))
    text, notice = build()
    measured = count_tokens(text)
    # The per-part sum can differ from the whole by a few join tokens; the
    # whole is what the engine sees, so enforce the limit on that.
    for p in reversed(parts):
        if measured <= CFG["fixed_limit"]:
            break
        if p["kind"] == "section" and p["status"] == "loaded" and p["idx"] > 0:
            drop(p, "whole prompt measured over the limit: dropped from the end")
            text, notice = build()
            measured = count_tokens(text)
    if measured > CFG["fixed_limit"]:
        raise EngineError(f"fixed prompt is {measured:,} tokens even with the main text cut "
                          f"to the abstract; limit {CFG['fixed_limit']:,}. Shorten the notes.")
    items = []
    for p in parts:
        if p["kind"] == "head":
            continue
        items.append({"name": p["name"], "status": p["status"], "tokens": p["tokens"],
                      **({"reason": p["reason"]} if p["status"] == "error" else {})})
    if notice:
        items.append({"name": notice["name"], "status": "loaded", "tokens": notice["tokens"]})
    for f in spec.get("search_only", []):
        st = note_state(f"{spec['dir']}/{f}")[0]
        items.append({"name": f"{spec['dir']}/{f}", "tokens": 0,
                      "status": {"ok": "search-only"}.get(st, st)})
    return text, items, dropped, measured


# ---- search index (BM25) ----------------------------------------------------
STOP = set("the a an of and or to in on for is are was were be by with as at it this that from what how "
           "does do which can".split())


def terms(text):
    out = []
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def note_chunks(rel, text, limit=200):
    chunks, buf, count, head = [], [], 0, ""
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            head = block.split("\n")[0].lstrip("# ").strip()
        w = len(block.split())
        if buf and count + w > limit:
            chunks.append("\n\n".join(buf))
            buf, count = [], 0
        buf.append(block)
        count += w
    if buf:
        chunks.append("\n\n".join(buf))
    return [{"src": f"notes {rel}", "paper": None, "notedir": rel.split("/")[0],
             "title": rel, "text": c} for c in chunks]


_index = {"sig": None, "docs": [], "df": Counter(), "avg": 1}


def index_signature():
    sig = list(lib().ready_signature())
    for p in sorted(CFG["context_dir"].glob("*/*.md")):
        sig.append((str(p), p.stat().st_mtime))
    return tuple(sig)


def get_index():
    sig = index_signature()
    if sig == _index["sig"]:
        return _index
    docs = []
    for pid, _ in lib().ready_signature():
        d = load_paper(pid)
        if d is None:
            continue
        for c in d["chunks"]:
            docs.append({"src": f"paper {d['id']}", "paper": d["id"], "notedir": None,
                         "title": c["section"], "text": c["text"]})
    for p in sorted(CFG["context_dir"].glob("*/*.md")):
        t = read_note(f"{p.parent.name}/{p.name}")
        if t is None:
            continue
        docs += note_chunks(f"{p.parent.name}/{p.name}", t)
    df = Counter()
    for d in docs:
        d["tf"] = Counter(terms(d["title"] + " " + d["text"]))
        d["len"] = sum(d["tf"].values())
        df.update(d["tf"].keys())
    _index.update(sig=sig, docs=docs, df=df, avg=(sum(d["len"] for d in docs) / len(docs)) if docs else 1)
    return _index


def bm25(query, docs, ix, k1=1.5, b=0.75):
    n = len(ix["docs"])
    qs = set(terms(query))
    scored = []
    for d in docs:
        s = 0.0
        for q in qs:
            f = d["tf"].get(q, 0)
            if not f:
                continue
            idf = math.log(1 + (n - ix["df"][q] + 0.5) / (ix["df"][q] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * d["len"] / ix["avg"]))
        if s > 0:
            scored.append((s, d))
    scored.sort(key=lambda x: -x[0])
    return scored


# ---- tools ------------------------------------------------------------------
TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Keyword search (BM25) over paper chunks and notes. Use it to find where something "
                       "is said, to check whether the paper tests something, and to load the Q&A and "
                       "background notes. Returns the best chunks with their locations.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "words to look for"},
            "scope": {"type": "string", "enum": ["selected", "notes", "papers", "all"],
                      "description": "selected = the chosen paper and its notes (default); notes = all notes; "
                                     "papers = every paper; all = everything"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_section",
        "description": "Read one full section of a paper, including appendix sections. Give a section "
                       "number such as '6.2' or words from its title. With an empty section it lists the titles.",
        "parameters": {"type": "object", "properties": {
            "paper": {"type": "string", "description": "a paper id from the library (default: the selected paper)"},
            "section": {"type": "string"},
            "part": {"type": "integer", "description": "which part of a long section (default 1); the result says how many parts exist"}},
            "required": ["section"]}}},
    {"type": "function", "function": {
        "name": "get_table",
        "description": "Get a table's caption and all of its rows by number, for example '1' or 'B.3'. "
                       "Use it before quoting any table cell.",
        "parameters": {"type": "object", "properties": {
            "paper": {"type": "string", "description": "a paper id from the library (default: the selected paper)"},
            "number": {"type": "string"},
            "rows": {"type": "string", "description": "optional: only rows containing this text, e.g. OC-SFT"},
            "part": {"type": "integer", "description": "which part of a long table (default 1); caption, header and footnotes repeat in every part"}},
            "required": ["number"]}}},
]


def tool_search(args, pid):
    query = str(args.get("query", "")).strip()
    if not query:
        return "search needs a query."
    scope = args.get("scope") or "selected"
    ix = get_index()
    notedir = NOTES.get(pid, {}).get("dir")
    if scope == "selected":
        docs = [d for d in ix["docs"] if d["paper"] == pid or (notedir and d["notedir"] == notedir)]
    elif scope == "notes":
        docs = [d for d in ix["docs"] if d["notedir"]]
    elif scope == "papers":
        docs = [d for d in ix["docs"] if d["paper"]]
    elif scope == "all":
        docs = ix["docs"]
    else:
        return f"unknown scope {scope!r}; use selected, notes, papers or all."
    hits = bm25(query, docs, ix)[:4]
    if not hits:
        return f"No matches for {query!r} in scope {scope}."
    out = []
    for s, d in hits:
        out.append(f"[{d['src']} | {d['title']} | score {s:.1f}]\n{d['text']}")
    return "\n\n---\n\n".join(out)


def match_sections(paper, q):
    q = q.strip().lower()
    secs = paper["sections"]
    exact = [s for s in secs if s["title"].lower() == q]
    if exact:
        return exact
    num = [s for s in secs if re.match(re.escape(q) + r"(?![\w.]*\d)\b", s["title"].lower()) and
           re.match(r"^[\dA-Z][\w.]*\s", s["title"], re.I)]
    if num and re.fullmatch(r"[\w.]+", q) and re.search(r"\d", q):
        return num[:1]
    return [s for s in secs if q in s["title"].lower()]


def to_int(v, default=1):
    try:
        return max(1, int(v))
    except (TypeError, ValueError):
        return default


def paginate(head, units, tail, part, hint):
    """Pack units into parts that each fit the tool cap with head and tail repeated."""
    room = CFG["tool_cap"] - 110 - count_tokens(head) - count_tokens(tail)
    if room < 200:
        room = 200
    flat = []
    for u in units:
        while count_tokens(u) > room:           # one unit alone can exceed a part
            words = u.split(" ")
            k = max(10, len(words) * room // max(count_tokens(u), 1) - 5)
            flat.append(" ".join(words[:k]))
            u = " ".join(words[k:])
            if not words[k:]:
                break
        flat.append(u)
    parts, cur, used = [], [], 0
    for u in flat:
        n = count_tokens(u) + 1
        if cur and used + n > room:
            parts.append(cur)
            cur, used = [], 0
        cur.append(u)
        used += n
    parts.append(cur)
    total = len(parts)
    if part > total:
        return f"{head.splitlines()[0]}\nThere is no part {part}: only {total} part(s)."
    body = "\n".join([head] + parts[part - 1] + ([tail] if tail else []))
    if total > 1:
        nxt = f" Next: {hint}, part={part + 1}." if part < total else " This is the last part."
        body += f"\n[Part {part} of {total}.{nxt}]"
    return body


def tool_read_section(args, default_pid):
    pid = resolve_paper(args.get("paper"), default_pid)
    if not pid:
        return f"unknown paper {args.get('paper')!r}; omit paper to use the selected one."
    paper = load_paper(pid)
    q = str(args.get("section", "")).strip()
    if not q:
        return "Sections of " + pid + ":\n" + "\n".join(
            f"- {s['title']}{' (appendix)' if s['appendix'] else ''}" for s in paper["sections"])
    found = match_sections(paper, q)
    if not found:
        return f"No section matching {q!r} in {pid}. Call read_section with an empty section to list titles."
    s = found[0]
    head = f"[{pid} | {s['title']}{' | appendix' if s['appendix'] else ''}]"
    text = paginate(head, s["text"].split("\n"), "", to_int(args.get("part")),
                    f"read_section(section={s['title']!r})")
    if len(found) > 1:
        text += "\n\n[Other sections that also matched: " + "; ".join(x["title"] for x in found[1:6]) + "]"
    return text


def tool_get_table(args, default_pid):
    pid = resolve_paper(args.get("paper"), default_pid)
    if not pid:
        return f"unknown paper {args.get('paper')!r}; omit paper to use the selected one."
    paper = load_paper(pid)
    num = re.sub(r"^\s*table\s*", "", str(args.get("number", "")), flags=re.I).strip().rstrip(".:")
    if not num:
        return "get_table needs a table number."
    rx = re.compile(r"^(?:Table)\s*" + re.escape(num) + r"\s*[:.]", re.I)
    flt = str(args.get("rows") or "").strip().lower()
    out = []
    for s in paper["sections"]:
        for block in s["text"].split("\n\n"):
            if not rx.match(block):
                continue
            lines = block.split("\n")
            rows_at = [i for i, l in enumerate(lines) if l.startswith("- ")]
            if not rows_at:
                out.append(f"[{pid} | {s['title']}]\n{block}")
                continue
            head = f"[{pid} | {s['title']}]\n" + "\n".join(lines[:rows_at[0]])   # caption and header repeat
            tail = "\n".join(lines[rows_at[-1] + 1:])                           # footnotes repeat
            rows = [lines[i] for i in rows_at]
            if flt:
                rows = [r for r in rows if flt in r.lower()]
                if not rows:
                    out.append(f"{head}\nNo row contains {flt!r}.")
                    continue
            out.append(paginate(head, rows, tail, to_int(args.get("part")),
                                f"get_table(number={num!r}" + (f", rows={flt!r}" if flt else "") + ")"))
    if not out:
        return f"Table {num} not found in {pid}. Check the number or use search."
    return "\n\n".join(out)


def run_tool(name, args, pid):
    try:
        if name == "search":
            return tool_search(args, pid)
        if name == "read_section":
            return tool_read_section(args, pid)
        if name == "get_table":
            return tool_get_table(args, pid)
        return f"unknown tool {name!r}; tools are search, read_section, get_table."
    except Exception as e:  # a bad tool call must reach the model as text, not crash the turn
        return f"tool error: {type(e).__name__}: {e}"


def capped(text):
    """Cap a tool result at CFG['tool_cap'] tokens, with a notice when cut."""
    n = count_tokens(text)
    if n <= CFG["tool_cap"]:
        return text, n, False
    body = cut_to_tokens(text, CFG["tool_cap"] - 70)   # leave room for the notice so the total stays under the cap
    note = (f"\n\n[OUTPUT CUT: this result was {n:,} tokens; only the first {CFG['tool_cap']:,} are shown. "
            "Use a narrower search, section or table.]")
    return body + note, count_tokens(body + note), True


# ---- number check -----------------------------------------------------------
# A number counts as unverified only if it appears in none of the loaded text or tool
# results. That does not prove it sits in the right cell.
NUM_RX = re.compile(r"(?:(?<![\w.])([+\-\u2212]))?(?<![\d.])(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(%|[kKmM](?![A-Za-z]))?")
LATEX_NOISE = re.compile(r"\\frac\{\d+\}\{\d+\}|[_^]\{?\d+\}?")


def num_values(m):
    """The values a matched number can mean: 97% is 97 and 0.97, 1.2k is 1200."""
    raw = m.group(2).replace(",", "")
    try:
        v = Decimal("0" + raw if raw.startswith(".") else raw)
    except InvalidOperation:
        return set()
    suf = (m.group(3) or "").lower()
    vals = {v}
    if suf == "%":
        vals.add(v / 100)
    elif suf == "k":
        vals = {v * 1000}
    elif suf == "m":
        vals = {v * 1000000}
    return {x.normalize() for x in vals}


def number_keys(text):
    pos, neg = set(), set()
    for m in NUM_RX.finditer(text):
        (neg if m.group(1) in ("-", "\u2212") else pos).update(num_values(m))
    return pos, neg


def unverified_numbers(answer, sources):
    pos, neg = set(), set()
    for s in sources:
        p, n = number_keys(s)
        pos |= p
        neg |= n
    bad = []
    for line in answer.split("\n"):
        line = re.sub(r"^\s*(?:[-*]\s+|\d+[.)]\s+)", "", line)   # list markers are not claims
        line = LATEX_NOISE.sub(" ", line)
        for m in NUM_RX.finditer(line):
            vals = num_values(m)
            sign = m.group(1)
            if sign in ("-", "\u2212"):
                ok = bool(vals & neg)
            elif sign == "+":
                ok = bool(vals & pos)
            else:
                ok = bool(vals & (pos | neg))
            surface = m.group(0)
            if not ok and surface not in bad:
                bad.append(surface)
    return bad


TOOL_TEXT = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)


def parse_text_tool_calls(answer):
    """The model sometimes writes a tool call as text instead of using the API."""
    calls = []
    for body in TOOL_TEXT.findall(answer):
        body = body.strip()
        try:
            j = json.loads(body)
            calls.append({"id": "", "name": j["name"], "args": json.dumps(j.get("arguments", {}))})
            continue
        except (ValueError, KeyError, TypeError):
            pass
        fn = re.search(r"<function=([\w.-]+)>", body)
        if fn:
            args = {k: v.strip() for k, v in re.findall(r"<parameter=([\w.-]+)>(.*?)</parameter>", body, re.S)}
            calls.append({"id": "", "name": fn.group(1), "args": json.dumps(args)})
    return calls


# ---- chat turn --------------------------------------------------------------
class Closed(Exception):
    pass


def sampling_overrides(payload):
    """Optional per-request temperature and seed (the eval runner sends them); bad values end the turn."""
    out = {}
    if payload.get("temperature") is not None:
        t = payload["temperature"]
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= 2:
            raise EngineError(f"bad request: temperature must be a number from 0 to 2, got {t!r}")
        out["temperature"] = t
    if payload.get("seed") is not None:
        s = payload["seed"]
        if isinstance(s, bool) or not isinstance(s, int):
            raise EngineError(f"bad request: seed must be an integer, got {s!r}")
        if not 0 <= s < 2 ** 32:   # llama.cpp reads a negative seed as "random"
            raise EngineError(f"bad request: seed must be from 0 to 4294967295, got {s!r}")
        out["seed"] = s
    return out


def stream_completion(messages, tools, emit, overrides=None):
    """Run one engine call; stream text to the page. Returns (text, tool_calls, finish, usage)."""
    body = {"messages": messages, "stream": True, "temperature": CFG["temperature"],
            "max_tokens": CFG["max_gen"], "stream_options": {"include_usage": True}}
    body.update(overrides or {})
    if tools:
        body["tools"] = TOOLS
    conn, base = _engine_conn()
    text, calls, finish, usage = [], {}, None, {}
    try:
        try:
            conn.request("POST", base + "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            raise EngineError(f"engine not reachable at {CFG['engine']}: {e}") from e
        if r.status != 200:
            raise EngineError(f"engine returned HTTP {r.status}: {r.read()[:300]!r}")
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content"):
                    text.append(d["content"])
                    emit({"type": "token", "text": d["content"]})
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function", {})
                    c["name"] += f.get("name") or ""
                    c["args"] += f.get("arguments") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    finally:
        conn.close()   # closing mid-stream is how Stop cancels the engine's generation
    return "".join(text), [calls[i] for i in sorted(calls)], finish, usage


def chat_turn(payload, emit):
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise EngineError("bad request: expected {paper, messages: [{role, content}]}")
    key = payload.get("paper")
    if not isinstance(key, str):
        raise EngineError("bad request: expected {paper, messages: [{role, content}]}")
    meta = lib().get(key)
    if meta is None:
        raise EngineError(f"unknown paper {key!r}")
    if meta["state"] != "ready":
        why = f": {meta['error']}" if meta.get("error") else ""
        raise EngineError(f"paper {key!r} is not ready, it is {meta['state']}{why}")
    if not all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in payload["messages"]):
        raise EngineError("bad request: every message needs a text 'content'")
    extra = [x for x in (payload.get("extra_sources") or []) if isinstance(x, str)][-30:]
    overrides = sampling_overrides(payload)
    msgs = [m for m in payload["messages"] if m.get("role") in ("user", "assistant") and m["content"]]
    if not msgs or msgs[-1]["role"] != "user":
        raise EngineError("last message must be from the user")

    ctx = CFG["ctx"]
    real = engine_ctx()
    if real and real < ctx:
        ctx = real
    fixed_text, items, dropped, fixed_tokens = build_fixed(key)

    # History: whole turns, oldest dropped first, and said out loud.
    budget = ctx - fixed_tokens - CFG["max_gen"] - RESERVE_TOOL - MARGIN
    hist = msgs[:-1]
    question = msgs[-1]
    q_tokens = count_tokens(question["content"]) + 8
    if q_tokens > budget:
        raise EngineError(f"the question alone ({q_tokens:,} tokens) does not fit the {budget:,} tokens "
                          "left after the fixed prompt")
    sizes = [count_tokens(m["content"]) + 8 for m in hist]
    dropped_turns = []
    start = 0
    while start < len(hist) and sum(sizes[start:]) + q_tokens > budget:
        end = start + 1 if hist[start]["role"] == "user" and start + 1 < len(hist) and \
            hist[start + 1]["role"] == "assistant" else start
        end += 1
        dropped_turns.append({"role": hist[start]["role"], "preview": hist[start]["content"][:80],
                              "tokens": sum(sizes[start:end])})
        start = end
    kept = hist[start:]
    hist_tokens = sum(sizes[start:])
    emit({"type": "context", "paper": key, "items": items, "dropped": dropped,
          "fixed_tokens": fixed_tokens, "fixed_limit": CFG["fixed_limit"], "ctx": ctx,
          "history_tokens": hist_tokens + q_tokens, "kept_messages": len(kept) + 1,
          "dropped_turns": dropped_turns})

    messages = [{"role": "system", "content": fixed_text}] + \
               [{"role": m["role"], "content": m["content"]} for m in kept] + \
               [{"role": "user", "content": question["content"]}]
    sources = [fixed_text] + extra + [m["content"] for m in msgs if m["role"] == "user"]
    n_calls, answer, usage, finish = 0, "", {}, None
    prompt_total = completion_total = engine_calls = 0
    gen_seconds, cap_hit = 0.0, False
    while True:
        allow = n_calls < CFG["max_tool_calls"]
        t_call = time.monotonic()
        try:
            answer, calls, finish, usage = stream_completion(messages, allow, emit, overrides)
        finally:
            gen_seconds += time.monotonic() - t_call
            engine_calls += 1
        prompt_total += usage.get("prompt_tokens") or 0
        completion_total += usage.get("completion_tokens") or 0
        if not calls and "<tool_call>" in answer:
            calls = parse_text_tool_calls(answer) if allow else []
            if calls:
                answer = TOOL_TEXT.sub("", answer).strip()
            else:
                cap_hit = cap_hit or not allow
                answer = ("[The model wrote a tool call as text instead of an answer"
                          + ("" if allow else " after the tool-call limit")
                          + ", so it is hidden. Ask again.]")
                emit({"type": "replace", "text": answer})
        if not calls:
            break
        messages.append({"role": "assistant", "content": answer,
                         "tool_calls": [{"id": c["id"] or f"call_{n_calls}_{i}", "type": "function",
                                         "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                                        for i, c in enumerate(calls)]})
        emit({"type": "tool_break"})   # the text so far belongs to a pre-tool-call remark
        for i, c in enumerate(calls):
            cid = c["id"] or f"call_{n_calls}_{i}"
            if n_calls >= CFG["max_tool_calls"]:
                result = (f"NOT RUN: the limit of {CFG['max_tool_calls']} tool calls per question "
                          "is used up. Answer now from what you have.")
                tok, cut = 0, False
                cap_hit = True
            else:
                try:
                    args = json.loads(c["args"] or "{}")
                except json.JSONDecodeError:
                    args = None
                if not isinstance(args, dict):
                    result, tok, cut = "tool arguments were not valid JSON; call again.", 0, False
                else:
                    result, tok, cut = capped(run_tool(c["name"], args, key))
                n_calls += 1
            # Never let one result overflow the context: shrink it to what fits.
            room = ctx - (usage.get("prompt_tokens", fixed_tokens + hist_tokens) +
                          usage.get("completion_tokens", 0)) - CFG["max_gen"] - MARGIN
            if tok > room > 0:
                result = cut_to_tokens(result, room) + "\n\n[OUTPUT CUT: the context window is nearly full.]"
                tok, cut = count_tokens(result), True
            elif room <= 0:
                result, tok, cut = "[context window full: result not shown. Answer from what you have.]", 0, True
            sources.append(result)
            try:
                shown_args = json.loads(c["args"] or "{}")
            except json.JSONDecodeError:
                shown_args = c["args"]
            emit({"type": "tool_call", "n": n_calls, "name": c["name"], "args": shown_args,
                  "result": result, "tokens": tok, "cut": cut})
            messages.append({"role": "tool", "tool_call_id": cid, "content": result})
    bad = unverified_numbers(answer, sources)
    emit({"type": "done", "finish": finish, "unverified": bad,
          "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
          "tool_calls": n_calls, "truncated": finish == "length",
          "prompt_tokens_total": prompt_total, "completion_tokens_total": completion_total,
          "engine_calls": engine_calls, "gen_seconds": round(gen_seconds, 3), "cap_hit": cap_hit})
    return answer


# ---- http -------------------------------------------------------------------
WEB = HERE / "web"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
         ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf", ".wasm": "application/wasm",
         ".svg": "image/svg+xml", ".gif": "image/gif", ".png": "image/png", ".json": "application/json",
         ".map": "application/json", ".bcmap": "application/octet-stream", ".pfb": "application/octet-stream",
         ".icc": "application/octet-stream"}   # PDF.js's own files under web/vendor/pdfjs/
busy = threading.Lock()


CHUNK = 1 << 16        # file bytes sent or read per step
MAX_JSON = 1 << 16     # request bodies that are JSON
MAX_CHAT = 1 << 22     # a chat request carries the whole conversation
MAX_ARXIV_IDS = 20
PAPER_ROUTE = re.compile(r"^/api/papers/([^/]+)(?:/(pdf|blocks)|/figures/([^/]+))?$")
ENTRY_KEYS = ("id", "title", "state", "progress", "error", "pages", "low_quality", "flagged_pages", "source", "added",
              "filename", "sha256")   # the last two let a client match a library paper to a file it holds


def byte_range(header, size):
    """One `Range: bytes=` spec: None (absent or not understood: send the whole file), "unsatisfiable", or (first, last)."""
    m = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if m[1]:
        first = int(m[1])
        last = int(m[2]) if m[2] else size - 1
        if m[2] and last < first:
            return None
        return "unsatisfiable" if first >= size else (first, min(last, size - 1))
    n = int(m[2])
    return "unsatisfiable" if n == 0 or size == 0 else (max(0, size - n), size - 1)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    head_only = False

    def log_message(self, fmt, *a):
        if "--quiet" not in sys.argv:
            sys.stderr.write("[tutor] " + fmt % a + "\n")

    def _host_ok(self):
        # Refuse requests whose Host is not us: blocks DNS-rebinding from web pages.
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost")

    def _origin_ok(self):
        # Only this server's own origin: a page served by another local program (another port)
        # must not be able to change the library. No Origin means a non-browser client.
        origin = self.headers.get("Origin")
        if not origin:
            return True
        port = self.server.server_address[1]
        return origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

    def _send(self, code, body, ctype="application/json", extra=()):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if code >= 400 or self.close_connection:
            # A refused request may have an unread body; on a kept connection the server would
            # parse that body as the next request (request smuggling by a cross-site POST).
            self.send_header("Connection", "close")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if not self.head_only:
            self.wfile.write(body)

    def _refuse(self, code, message):
        self._send(code, {"error": message})

    def _expect_no_body(self):
        """GET, HEAD and DELETE take no body here; one that is sent anyway is never read, so it
        must not be taken for the next request."""
        if (self.headers.get("Content-Length") or "0").strip() != "0" or self.headers.get("Transfer-Encoding"):
            self.close_connection = True

    def _send_file(self, path, ctype):
        """A file in chunks, with single-range support (the PDF viewer reads a PDF by ranges)."""
        try:
            f = open(path, "rb")
        except OSError:
            return self._send(404, {"error": "not found"})
        with f:
            size = os.fstat(f.fileno()).st_size
            want = byte_range(self.headers.get("Range"), size)
            if want == "unsatisfiable":
                return self._send(416, {"error": "range not satisfiable"}, extra=[("Content-Range", f"bytes */{size}")])
            first, last = want or (0, size - 1)
            self.send_response(206 if want else 200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if want:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.end_headers()
            if self.head_only:
                return
            f.seek(first)
            left = last - first + 1
            try:
                while left:
                    chunk = f.read(min(CHUNK, left))
                    if not chunk:   # the file shrank under us: the length promised cannot be kept
                        self.close_connection = True
                        return
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except OSError:
                self.close_connection = True

    def do_HEAD(self):
        self.head_only = True
        self._get()

    def do_GET(self):
        self.head_only = False
        self._get()

    def _get(self):
        self._expect_no_body()
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/papers":
            return self._send(200, papers_info())
        m = PAPER_ROUTE.match(path)
        if m:
            pid, kind, fig = urllib.parse.unquote(m[1]), m[2], m[3]
            found = None
            if kind == "pdf":
                found = lib().pdf_path(pid), "application/pdf"
            elif kind == "blocks":
                found = lib().blocks_path(pid), "application/json"
            elif fig:
                found = lib().figure_path(pid, urllib.parse.unquote(fig)), "image/png"
            if not found or not found[0]:
                return self._send(404, {"error": "not found"})
            return self._send_file(*found)
        if path == "/api/health":
            settings = {k: CFG[k] for k in ("temperature", "max_gen", "max_tool_calls", "tool_cap")}
            try:
                engine_json("/health", timeout=5)
                return self._send(200, {"engine": "ok", "url": CFG["engine"], "ctx": engine_ctx(),
                                        "model": engine_model(), **settings})
            except EngineError as e:
                return self._send(200, {"engine": "down", "url": CFG["engine"], "error": str(e), **settings})
        rel = "index.html" if path == "/" else path.lstrip("/")
        f = (WEB / rel).resolve()
        if WEB.resolve() not in f.parents or not f.is_file():
            return self._send(404, {"error": "not found"})
        self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"))

    def do_DELETE(self):
        self.head_only = False
        self._expect_no_body()
        if not self._host_ok():
            return self._send(403, {"error": "bad host"})
        if not self._origin_ok():
            return self._send(403, {"error": "bad origin"})
        m = PAPER_ROUTE.match(urllib.parse.urlparse(self.path).path)
        if not m or m[2] or m[3]:
            return self._send(404, {"error": "not found"})
        pid = urllib.parse.unquote(m[1])
        try:
            lib().remove(pid)
        except library.LibraryError as e:
            return self._send(e.status, {"error": str(e)})
        self._send(200, {"removed": pid})

    def _read_body(self, limit):
        """The whole request body, read in chunks, or None after an error response has been sent."""
        raw = self.headers.get("Content-Length")
        if raw is None:
            self._refuse(411, "Content-Length is required")
        elif not re.fullmatch(r"[0-9]{1,12}", raw):   # not str.isdigit: it accepts "\u00b2", which int() rejects
            self._refuse(400, "bad Content-Length")
        elif int(raw) > limit:
            self._refuse(413, f"the body is larger than {limit // 2**20 or 1} MB")
        else:
            left, parts = int(raw), []
            while left:
                chunk = self.rfile.read(min(CHUNK, left))
                if not chunk:
                    self._refuse(400, "the body ended before Content-Length bytes")
                    return None
                parts.append(chunk)
                left -= len(chunk)
            return b"".join(parts)
        return None

    def _post_pdf(self, query):
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/pdf":
            return self._refuse(415, "send the PDF as the body with Content-Type: application/pdf")
        data = self._read_body(library.MAX_PDF)
        if data is None:
            return
        name = urllib.parse.parse_qs(query).get("name", [""])[0]
        try:
            meta = lib().add_pdf(data, name)
        except library.LibraryError as e:
            return self._send(e.status, {"error": str(e)})
        self._send(200 if meta.get("duplicate") else 201, paper_entry(meta))

    def _post_arxiv(self):
        data = self._read_body(MAX_JSON)
        if data is None:
            return
        try:
            ids = json.loads(data).get("ids")
        except (ValueError, AttributeError):
            ids = None
        if not isinstance(ids, list) or not ids or len(ids) > MAX_ARXIV_IDS:
            return self._send(400, {"error": f"expected {{\"ids\": [1 to {MAX_ARXIV_IDS} arXiv ids]}}"})
        results = []
        for i in ids:
            try:
                results.append({"id": i, "added": paper_entry(lib().add_arxiv(i))})
            except library.LibraryError as e:
                results.append({"id": i, "error": str(e)})
        self._send(200, {"results": results})

    def do_POST(self):
        self.head_only = False
        parsed = urllib.parse.urlparse(self.path)
        if not self._host_ok() or parsed.path not in ("/api/chat", "/api/papers", "/api/papers/arxiv"):
            return self._send(404, {"error": "not found"})
        if not self._origin_ok():
            return self._send(403, {"error": "bad origin"})
        if parsed.path == "/api/papers":
            return self._post_pdf(parsed.query)
        if parsed.path == "/api/papers/arxiv":
            return self._post_arxiv()
        data = self._read_body(MAX_CHAT)
        if data is None:
            return
        try:
            payload = json.loads(data)
        except ValueError:
            return self._send(400, {"error": "bad json"})
        if not busy.acquire(timeout=15):
            return self._send(409, {"error": "another question is still running"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def emit(obj):
            try:
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                raise Closed() from e

        try:
            chat_turn(payload, emit)
        except Closed:
            pass   # the page pressed Stop or closed; the engine connection is closed by the finally
        except EngineError as e:
            try:
                emit({"type": "error", "message": str(e)})
            except Closed:
                pass
        except Exception as e:
            try:
                emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
            except Closed:
                pass
        finally:
            busy.release()


def paper_entry(meta):
    """What the page needs to know about one paper; notes file states only matter once it is ready."""
    entry = {k: meta.get(k) for k in ENTRY_KEYS}
    if meta.get("duplicate"):   # set by the library on an add only, so list entries never carry it
        entry["duplicate"] = True
    if meta.get("state") == "ready":
        spec = NOTES.get(meta["id"], {})
        files = [{"name": f, "status": note_state(f)[0]} for f in ALWAYS]
        files += [{"name": f"{spec['dir']}/{f}", "status": note_state(f"{spec['dir']}/{f}")[0]}
                  for f in spec.get("loaded", []) + spec.get("search_only", [])]
        entry["files"] = files
    return entry


def papers_info():
    return [paper_entry(m) for m in lib().list_papers()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=CFG["engine"], help="OpenAI-compatible engine URL (needs /tokenize)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--context-dir", default=str(CFG["context_dir"]))
    ap.add_argument("--data-dir", default=str(CFG["data_dir"]))
    ap.add_argument("--ctx", type=int, default=CFG["ctx"], help="context size the engine runs with")
    ap.add_argument("--fixed-limit", type=int, default=CFG["fixed_limit"])
    ap.add_argument("--temperature", type=float, default=CFG["temperature"])
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    CFG.update(engine=a.engine.rstrip("/"), context_dir=Path(a.context_dir),
               data_dir=Path(a.data_dir), ctx=a.ctx, fixed_limit=a.fixed_limit, temperature=a.temperature)
    lib().start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"tutor on http://127.0.0.1:{a.port}  engine {CFG['engine']}  context {CFG['context_dir']}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        srv.server_close()
        lib().stop()   # ends a parse in progress, so no child process outlives the app


if __name__ == "__main__":
    main()
