"""The paper library: one folder per paper under <data dir>/library/<id>/.

    python library.py add paper.pdf other.pdf [--arxiv 2401.00001 ...] [--data-dir DIR]
    python library.py list [--data-dir DIR]

A package holds paper.pdf, meta.json, blocks.json (written by pdfparse.py) and
figures/. meta.json says what state the paper is in:

    queued -> parsing -> ready | failed        (`low_quality` is a flag on a ready paper)

One worker thread parses the queued papers one at a time. A paper that fails
says why in meta.json and the worker moves on to the next. Papers a previous
run left queued or parsing are queued again when the worker starts.

The PDF and everything parsed from it are untrusted. An id is never joined into
a path unless it is valid and names a package folder that already exists.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pdfparse

MAX_PDF = 200 * 1024 * 1024
ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
ARXIV_RX = re.compile(r"\d{4}\.\d{4,5}(v\d+)?")   # the pattern ingest.py uses
FIGURE_RX = re.compile(r"^b\d+\.png$")
STATES = ("queued", "parsing", "ready", "failed")
CHUNK_WORDS = 220   # target when packing small paragraphs together (same rule as ingest.py)
MAX_WORDS = 350     # hard ceiling for any chunk
ROW = "- "          # table rows are the lines of a block that start with this


class LibraryError(Exception):
    """A request the library refuses; the message is one line fit to show a user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def valid_id(pid):
    return isinstance(pid, str) and bool(ID_RX.fullmatch(pid)) and ".." not in pid


def slug(name):
    stem = Path(name.replace("\\", "/")).stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:60].strip("-") or "paper"


def one_line(text, limit=300):
    return " ".join(str(text).split())[:limit]


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = False
        self._thread = None
        self._cache = {}

    # ---- ids and folders ---------------------------------------------------
    def _ids(self):
        try:
            with os.scandir(self.root) as it:
                return {e.name for e in it if e.is_dir(follow_symlinks=False)}
        except OSError:
            return set()

    def _pkg(self, pid):
        """The folder of an existing package, or None. The only way an id reaches a path."""
        if valid_id(pid) and pid in self._ids():
            return self.root / pid
        return None

    def get(self, pid):
        pkg = self._pkg(pid)
        return read_json(pkg / "meta.json") if pkg else None

    def _update(self, pid, **fields):
        with self._lock:
            pkg = self._pkg(pid)
            meta = read_json(pkg / "meta.json") if pkg else None
            if meta is None:
                return None
            meta.update(fields)
            write_json(pkg / "meta.json", meta)
            return meta

    def list_papers(self):
        with self._lock:
            metas = [m for pid in self._ids() if (m := read_json(self.root / pid / "meta.json"))]
        return sorted(metas, key=lambda m: (m.get("added", ""), m.get("id", "")))

    def ready_signature(self):
        """What the search index depends on: each ready paper and when its blocks.json last changed."""
        sig = []
        for m in self.list_papers():
            if m.get("state") == "ready":
                try:
                    sig.append((m["id"], (self.root / m["id"] / "blocks.json").stat().st_mtime))
                except OSError:
                    pass
        return tuple(sig)

    # ---- files the server hands out ----------------------------------------
    def pdf_path(self, pid):
        pkg = self._pkg(pid)
        p = pkg / "paper.pdf" if pkg else None
        return p if p and p.is_file() else None

    def blocks_path(self, pid):
        pkg = self._pkg(pid)
        meta = self.get(pid) if pkg else None
        p = pkg / "blocks.json" if meta and meta.get("state") == "ready" else None
        return p if p and p.is_file() else None

    def figure_path(self, pid, name):
        if not isinstance(name, str) or not FIGURE_RX.fullmatch(name):
            return None
        pkg = self._pkg(pid)
        meta = self.get(pid) if pkg else None
        p = pkg / "figures" / name if meta and meta.get("state") == "ready" else None
        return p if p and p.is_file() else None

    def load_paper(self, pid):
        """The paper in the shape tutor.py uses, or None unless it is ready. Cached by blocks.json's mtime."""
        path = self.blocks_path(pid)
        if path is None:
            return None
        try:
            mtime = path.stat().st_mtime
            hit = self._cache.get(pid)
            if not hit or hit[0] != mtime:
                hit = (mtime, paper_from_blocks(json.loads(path.read_text(encoding="utf-8")), pid))
                self._cache[pid] = hit
        except (OSError, ValueError):
            return None
        return hit[1]

    # ---- adding and removing -----------------------------------------------
    def add_pdf(self, data, filename, source="upload"):
        """Store a PDF and queue it. Returns the meta; `duplicate` is set when these bytes were already here."""
        if not isinstance(data, (bytes, bytearray)) or not data.startswith(b"%PDF-"):
            raise LibraryError("this is not a PDF file (it does not start with %PDF-)")
        if len(data) > MAX_PDF:
            raise LibraryError(f"the PDF is larger than {MAX_PDF // 2**20} MB", 413)
        sha = hashlib.sha256(data).hexdigest()
        with self._lock:
            for m in self.list_papers():
                if m.get("sha256") == sha:
                    return {**m, "duplicate": True}
            name = re.sub(r"[\x00-\x1f\x7f]", "", Path(str(filename or "").replace("\\", "/")).name)[:200] or "paper.pdf"
            if source == "arxiv":
                pid = Path(name).stem
            else:
                n = 8
                pid = f"{slug(name)}-{sha[:n]}"
                while pid in self._ids() and n < 64:   # a different file with the same short hash
                    n += 8
                    pid = f"{slug(name)}-{sha[:n]}"
            if not valid_id(pid) or pid in self._ids():
                raise LibraryError(f"cannot store the paper under the id {pid!r}")
            pkg = self.root / pid
            pkg.mkdir(parents=True)
            try:
                tmp = pkg / "paper.pdf.tmp"
                tmp.write_bytes(data)
                os.replace(tmp, pkg / "paper.pdf")
                meta = {"id": pid, "title": Path(name).stem or pid, "source": source, "filename": name,
                        "sha256": sha, "added": now(), "pages": None, "state": "queued", "progress": None,
                        "error": None, "low_quality": False, "flagged_pages": 0}
                write_json(pkg / "meta.json", meta)   # last: a folder without meta.json is not a paper yet
            except OSError as e:
                shutil.rmtree(pkg, ignore_errors=True)
                raise LibraryError(f"could not store the PDF: {e.strerror or e}", 500) from None
        self._wake.set()
        return meta

    def add_arxiv(self, arxiv_id):
        arxiv_id = str(arxiv_id or "").strip()
        if not ARXIV_RX.fullmatch(arxiv_id):
            raise LibraryError(f"not an arXiv id: {one_line(arxiv_id, 40)!r}")
        existing = self.get(arxiv_id)
        if existing:
            return {**existing, "duplicate": True}
        data = self._download(arxiv_id)
        return self.add_pdf(data, f"{arxiv_id}.pdf", source="arxiv")

    def _download(self, arxiv_id):
        req = Request(f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "paper-tutor"})
        too_big = LibraryError(f"the PDF from arxiv.org is larger than {MAX_PDF // 2**20} MB", 413)
        try:
            with urlopen(req, timeout=60) as r:
                length = r.headers.get("Content-Length")
                if length and length.isdigit() and int(length) > MAX_PDF:
                    raise too_big
                parts, size = [], 0
                while chunk := r.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_PDF:
                        raise too_big
                    parts.append(chunk)
        except HTTPError as e:
            if e.code == 404:
                raise LibraryError(f"arxiv.org has no paper {arxiv_id}", 404) from None
            raise LibraryError(f"arxiv.org answered HTTP {e.code} for {arxiv_id}", 502) from None
        except (OSError, ValueError):   # URLError, timeouts and dropped connections are OSErrors
            raise LibraryError("could not reach arxiv.org; add the PDF file instead", 502) from None
        data = b"".join(parts)
        if not data.startswith(b"%PDF-"):
            raise LibraryError(f"arxiv.org did not return a PDF for {arxiv_id}; add the PDF file instead", 502)
        return data

    def remove(self, pid):
        with self._lock:
            pkg = self._pkg(pid)
            meta = read_json(pkg / "meta.json") if pkg else None
            if pkg is None:
                raise LibraryError("unknown paper", 404)
            if meta and meta.get("state") == "parsing":
                raise LibraryError("this paper is being parsed; remove it when that has finished", 409)
            shutil.rmtree(pkg)
            self._cache.pop(pid, None)

    # ---- the worker --------------------------------------------------------
    def resume(self):
        """Queue again what a previous run left half-done."""
        with self._lock:
            for m in self.list_papers():
                if m.get("state") == "parsing":
                    self._update(m["id"], state="queued", progress=None)

    def start(self):
        self.resume()
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="library-worker", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=30)

    def _run(self):
        while not self._stop:
            self._wake.clear()
            if not self.parse_next():
                self._wake.wait()

    def _claim(self):
        with self._lock:
            for m in self.list_papers():
                if m.get("state") == "queued":
                    self._update(m["id"], state="parsing", progress={"done": 0, "total": m.get("pages") or 0})
                    return m["id"]
        return None

    def parse_next(self, on_progress=None):
        """Parse the oldest queued paper; returns its id, or None when nothing is queued."""
        pid = self._claim()
        if pid is None:
            return None
        pkg = self.root / pid
        last = [0.0]

        def progress(done, total):
            t = time.monotonic()
            if done == total or t - last[0] >= 0.5:   # meta.json is rewritten at most about twice a second
                last[0] = t
                self._update(pid, progress={"done": done, "total": total}, pages=total)
            if on_progress:
                on_progress(done, total)

        try:
            data = pdfparse.parse_pdf(pkg / "paper.pdf", pkg, pid, progress=progress)
        except pdfparse.PdfError as e:
            self._fail(pid, str(e))
        except Exception as e:   # one bad paper must not stop the worker
            self._fail(pid, f"parsing failed: {type(e).__name__}: {e}")
        else:
            q = data["quality"]
            self._update(pid, state="ready", title=data["title"] or self.get(pid)["title"],
                         pages=len(data["pages"]), progress={"done": len(data["pages"]), "total": len(data["pages"])},
                         error=None, low_quality=q["low_quality"], flagged_pages=len(q["flagged_pages"]))
        return pid

    def _fail(self, pid, message):
        pkg = self.root / pid
        (pkg / "blocks.json").unlink(missing_ok=True)
        shutil.rmtree(pkg / "figures", ignore_errors=True)
        self._update(pid, state="failed", progress=None, error=one_line(message) or "parsing failed")


# ---- blocks.json -> the shape tutor.py reads ---------------------------------
ABBREV = re.compile(r"(?:\bet al|\bFig|\bEq|\bSec|\bApp|\bvs|\be\.g|\bi\.e|\bcf|\bNo|\bTab|\bApprox)\.$")


def split_words(text, limit):
    """Last resort for a run with no usable boundary: cut on whitespace."""
    words = text.split()
    return [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]


def split_sentences(text, limit=MAX_WORDS):
    """Break prose on sentence ends into near-equal pieces of at most `limit` words."""
    if len(text.split()) <= limit:
        return [text]
    sents, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z$\\(\[])", text):
        if not ABBREV.search(text[start:m.start()]):
            sents.append(text[start:m.start()])
            start = m.end()
    sents.append(text[start:])
    pieces = [x for s in sents for x in (split_words(s, limit) if len(s.split()) > limit else [s])]
    total = len(text.split())
    target = total / -(-total // limit)   # balanced, so no tiny tail piece
    out, buf, count = [], [], 0
    for p in pieces:
        w = len(p.split())
        if buf and count + w > limit or buf and count >= target:
            out.append(" ".join(buf))
            buf, count = [], 0
        buf.append(p)
        count += w
    if buf:
        out.append(" ".join(buf))
    return out


def split_table(block, limit=MAX_WORDS):
    """Split a caption + rows block by row, repeating the caption on every piece."""
    lines = block.split("\n")
    first = next(i for i, l in enumerate(lines) if l.startswith(ROW))
    caption = "\n".join(lines[:first])
    rows = []
    for l in lines[first:]:
        if l.startswith(ROW) or not rows:
            rows.append(l)
        else:
            rows[-1] += "\n" + l          # wrapped row text stays with its row
    room = max(limit - len(caption.split()), 40)
    flat = []
    for r in rows:                         # one row can itself be too long
        if len(r.split()) <= room:
            flat.append(r)
        else:
            parts = r[len(ROW):].split("; ")
            cur = []
            for part in parts:
                if cur and len(" ".join(cur + [part]).split()) > room:
                    flat.append(ROW + "; ".join(cur))
                    cur = []
                cur.append(part)
            flat.append(ROW + "; ".join(cur))
    out, cur, count = [], [], 0
    for r in flat:
        w = len(r.split())
        if cur and count + w > room:
            out.append(cur)
            cur, count = [], 0
        cur.append(r)
        count += w
    out.append(cur)
    return ["\n".join(([caption] if caption else []) + g) for g in out]


def units(text):
    """Paragraph-sized pieces of a section, none over MAX_WORDS words."""
    for block in text.split("\n\n"):
        if len(block.split()) <= MAX_WORDS:
            yield block
        elif sum(l.startswith(ROW) for l in block.split("\n")) >= 2:
            yield from split_table(block)
        else:
            yield from (x for line in block.split("\n") for x in split_sentences(line))


def pack(sections):
    chunks = []
    for s in sections:
        buf, count = [], 0
        for unit in units(s["text"]):
            words = len(unit.split())
            if buf and count + words > CHUNK_WORDS:
                chunks.append({"section": s["title"], "text": "\n\n".join(buf)})
                buf, count = [], 0
            buf.append(unit)
            count += words
        if buf:
            chunks.append({"section": s["title"], "text": "\n\n".join(buf)})
    return chunks


def paper_from_blocks(data, pid):
    """Rules (the old ingest.py JSON is the model):
    - one section per heading, titled with the heading text, blocks in reading order;
      a heading with no text of its own stays, so read_section can still list and find it
    - appendix is true for blocks in the appendix zone
    - front matter is left out (the title is the paper's title); so is the references zone,
      as ingest.py dropped the bibliography
    - a table is its caption line followed by its `- ` rows, as one block; a figure is its
      caption text only (the text inside the picture is noise); equations stay as text
    - non-front blocks before any heading go in "Preamble"; front blocks after a front
      "Abstract" heading go in "Abstract"
    """
    blocks = data.get("blocks") or []
    pos = {b.get("id"): i for i, b in enumerate(blocks)}
    caption_of = {}   # table block index -> caption block index
    for i, b in enumerate(blocks):
        if b.get("type") != "table":
            continue
        j = pos.get(b.get("caption"))
        if j is None:   # unlinked: a neighbouring caption with the same label
            j = next((k for k in (i - 1, i + 1) if 0 <= k < len(blocks) and blocks[k].get("type") == "caption"
                      and b.get("label") and blocks[k].get("label") == b.get("label")), None)
        if j is not None and blocks[j].get("type") == "caption":
            caption_of[i] = j
    taken = set(caption_of.values())

    sections = []
    cur = None
    in_abstract = False
    for i, b in enumerate(blocks):
        zone, typ, text = b.get("zone"), b.get("type"), (b.get("text") or "").strip()
        if "title" in (b.get("flags") or []) or zone == "references" or i in taken:
            continue
        if zone == "front":
            if typ == "heading" and re.fullmatch(r"\W*abstract\W*", text, re.I):
                in_abstract = True
                cur = {"title": text, "parts": [], "appendix": False}
                sections.append(cur)
                continue
            if not in_abstract:
                continue
        if typ == "heading":
            if text:
                cur = {"title": text, "parts": [], "appendix": zone == "appendix"}
                sections.append(cur)
            continue
        if typ == "figure":
            continue
        if typ == "table":
            cap = (blocks[caption_of[i]].get("text") or "").strip() if i in caption_of else ""
            text = f"{cap}\n{text}" if cap and text else cap or text
        if not text:
            continue
        if cur is None:
            cur = {"title": "Preamble", "parts": [], "appendix": zone == "appendix"}
            sections.append(cur)
        cur["parts"].append(text)
    out = [{"title": s["title"], "text": "\n\n".join(s["parts"]), "appendix": s["appendix"]} for s in sections]
    return {"id": pid, "title": data.get("title") or pid, "sections": out, "chunks": pack(out)}


# ---- command line --------------------------------------------------------------
def result_line(meta):
    if meta["state"] == "ready":
        flag = f", low quality ({meta['flagged_pages']} pages flagged)" if meta["low_quality"] else ""
        return f"{meta['id']}  ready  {meta['pages']} pages{flag}  {meta['title']}"
    return f"{meta['id']}  {meta['state']}  {meta.get('error') or ''}".rstrip()


def main(argv):
    ap = argparse.ArgumentParser(description="Add papers to the library and list them.")
    ap.add_argument("--data-dir", default=os.environ.get("DATA_DIR") or str(Path(__file__).parent / "data"))
    where = argparse.ArgumentParser(add_help=False)   # also accepted after the subcommand
    where.add_argument("--data-dir", default=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", parents=[where], help="add PDF files and arXiv ids, and parse them now")
    add.add_argument("pdfs", nargs="*", metavar="PDF")
    add.add_argument("--arxiv", nargs="+", action="extend", default=[], metavar="ID")
    sub.add_parser("list", parents=[where], help="list the papers")
    args = ap.parse_args(argv)
    lib = Library(Path(args.data_dir) / "library")

    if args.cmd == "list":
        for m in lib.list_papers():
            print(result_line(m))
        return 0

    bad = 0
    for path in args.pdfs:
        try:
            with open(path, "rb") as f:
                data = f.read(MAX_PDF + 1)
            meta = lib.add_pdf(data, os.path.basename(path))
        except (OSError, LibraryError) as e:
            print(f"{path}: {getattr(e, 'strerror', None) or e}", file=sys.stderr)
            bad += 1
            continue
        print(f"{path}: {'already in the library as ' if meta.get('duplicate') else 'added as '}{meta['id']}")
    for aid in args.arxiv:
        try:
            meta = lib.add_arxiv(aid)
        except LibraryError as e:
            print(f"arxiv {aid}: {e}", file=sys.stderr)
            bad += 1
            continue
        print(f"arxiv {aid}: {'already in the library' if meta.get('duplicate') else 'added'}")

    lib.resume()
    tty = sys.stdout.isatty()
    while True:
        def show(done, total):
            if tty:
                print(f"\r  parsing page {done}/{total}", end="", flush=True)
        pid = lib.parse_next(show)
        if pid is None:
            break
        if tty:
            print("\r" + " " * 30 + "\r", end="")
        meta = lib.get(pid)
        print(result_line(meta))
        bad += meta["state"] == "failed"
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
