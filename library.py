"""The paper library: one folder per paper under <data dir>/library/<id>/.

    python library.py add paper.pdf other.pdf [--arxiv 2401.00001 ...] [--data-dir DIR]
    python library.py list [--data-dir DIR]

A package holds paper.pdf, meta.json, blocks.json (written by pdfparse.py) and
figures/. meta.json says what state the paper is in:

    queued -> parsing -> ready | failed        (`low_quality` is a flag on a ready paper)

Worker threads (`parallel` of them, a few by default) each take the oldest queued
paper and parse it in a child process (pdfparse.py) with its own time limit, so
several papers parse side by side and a PDF that hangs or kills the parser cannot
take the app down. A paper that fails says why in meta.json and its worker moves
on to the next. Papers a previous run left queued or parsing are queued
again when the worker starts, unless they were already started twice: a PDF that
kills the process every time is failed, not retried for ever.

Only one process at a time parses: it holds an exclusive lock on <library>/.lock
(the app for its whole life, `library.py add` while it parses; it parses serially). A process that
cannot get the lock only stores the PDFs; the one that holds it picks them up.

Table readings (tableread.py) replace the parser's table text once every table of a paper has one (`tables_version`
in meta.json). A ready paper made by another version of the parser is parsed again in the background and swapped in
when complete, under the app's question lock; readings, chats and highlights follow the new block ids.

The PDF and everything parsed from it are untrusted. An id is never joined into
a path unless it is valid and names a package folder that already exists.
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import select
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pdfparse
import tableread
from chats import defuse_markers

MAX_PDF = 200 * 1024 * 1024
MAX_TITLE = 200
ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
ARXIV_RX = re.compile(r"[0-9]{4}\.[0-9]{4,5}(?:v[0-9]{1,3})?")   # ASCII digits only: \d matches other scripts
FIGURE_RX = re.compile(r"^b[0-9]+\.png$")
CHUNK_WORDS = 220   # target when packing small paragraphs together (same rule as evals/ingest.py)
MAX_WORDS = 350     # hard ceiling for any chunk
ROW = "- "          # table rows are the lines of a block that start with this
PDFPARSE = Path(__file__).with_name("pdfparse.py")
REPARSE = ".reparse"
SHORT_QUOTE = 8   # letters and digits; below this a quote is matched as whole words ("6" is not in "1600")
OLD_FIGURES = "figures.old"   # in a package, only while a new parse is being swapped in   # in the library folder: where a paper parsed again is written before it replaces the old parse
PROGRESS_RX = re.compile(r"progress ([0-9]+) ([0-9]+)")
LIMIT_UNKNOWN = 600   # seconds a parse may take before its page count is known
LIMIT_BASE = 120      # ... and once it is: this plus
LIMIT_PER_PAGE = 5    # ... this many seconds per page
MAX_ATTEMPTS = 2      # parses started on a paper before an interrupted one is failed instead of retried
RESCAN = 2            # seconds between looks for papers another process queued


def parser_command(pdf, out, pid):
    return [sys.executable, str(PDFPARSE), str(pdf), str(out), "--id", pid, "--progress"]


class ParseFailed(Exception):
    """The child process did not produce a parse; the message is one line fit to show a user."""


class Stopped(Exception):
    """The library was stopped while a child was parsing."""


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


def blocks_hash(data):
    """What a paper's text is, for telling whether it was read differently since: the sha-256 of blocks.json's blocks
    (ids, types, sections, pages, boxes, text) as canonical JSON. The rest of the file, the parser's version among it,
    is left out, so a paper parsed again to the same blocks has the same hash."""
    text = json.dumps(data.get("blocks"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


class Library:
    def __init__(self, root, parallel=None, tables=None):
        """`tables` is a function returning the tableread.Store (or None while there is none): the readings of a
        paper's tables that load_paper applies once the paper's meta.json says all of them are done
        (`tables_version`). A function, so the file is only opened by an app that reads tables."""
        self.root = Path(root)
        self.tables = tables
        # Parsing is one core per child, so half the cores leaves the machine usable for the reader.
        self.parallel = max(1, int(parallel)) if parallel else min(4, max(1, (os.cpu_count() or 2) // 2))
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = False
        self._threads = []
        self._cache = {}
        self._owner_file = None   # holds the flock while this process may parse
        self._current = set()     # the papers the workers are parsing right now
        self._reparsing = threading.Lock()   # one paper at a time is parsed again: it must not crowd out the reader
        self._parsers = {}        # paper id -> (blocks.json mtime, the parser it says made it)
        self.reparsed = None      # called with the paper id after a new parse is swapped in: what points at blocks follows
        self.gate = None          # the app's question lock, held while a new parse replaces the old one
        self.swapping = False     # ... and True while it is this library that holds it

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
        """What the search index depends on: each ready paper, when its blocks.json last changed and which table
        readings are applied to it (a paper whose tables have all been read is a different text)."""
        sig = []
        for m in self.list_papers():
            if m.get("state") == "ready":
                try:
                    sig.append((m["id"], ((self.root / m["id"] / "blocks.json").stat().st_mtime, m.get("tables_version"), m.get("pack_version"))))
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

    def block_with_hash(self, pid, hashed, at):
        """The id of the block a table reading was made for (tableread.block_hash), `at` if that one still is it."""
        path = self.blocks_path(pid)
        data = read_json(path) if path else None
        found = [b.get("id") for b in (data or {}).get("blocks") or [] if tableread.block_hash(b) == hashed]
        return at if at in found else found[0] if found else None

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
        meta = self.get(pid)
        version = (meta or {}).get("tables_version")
        try:
            key = (path.stat().st_mtime, version, (meta or {}).get("pack_version"))
            hit = self._cache.get(pid)
            if not hit or hit[0] != key:
                data = json.loads(path.read_bytes())
                # a Claude pack's corrected tables go ahead of the local readings of the same blocks
                hit = (key, paper_from_blocks(data, pid, {**self._readings(pid, version, data), **self._pack_tables(pid, data)}))
                self._cache[pid] = hit
        except (OSError, ValueError):
            return None
        if meta and meta.get("title_custom") and meta.get("title"):   # the reader's title, not the parser's
            return {**hit[1], "title": meta["title"]}
        return hit[1]

    def _readings(self, pid, version, data):
        """{block id: text} of the table readings to apply: those the picture reading corrected (`replaced`) or
        could not check (`unchecked`), and the pointer of a block whose rows are in another block's reading
        (`merged`). `same` and `kept` leave the parser's text alone. Nothing when no reading
        was applied to this paper or the cache cannot be read: the parser's text is always a valid paper. A reading
        made for another text of its block (the paper was parsed again since) is not applied."""
        store = self.tables() if self.tables else None
        if not version or store is None:
            return {}
        try:
            hashes = {b["id"]: tableread.block_hash(b) for b in data.get("blocks") or []
                      if isinstance(b, dict) and isinstance(b.get("id"), str) and b.get("type") in ("table", "caption")}
            recs = store.get(pid, version, hashes, plain=True)
        except (ValueError, TypeError, sqlite3.Error):
            return {}
        return {b: r["text"] for b, r in recs.items() if r["status"] in ("replaced", "unchecked", "merged") and r["text"].strip()}

    def current_pack(self, pid, data):
        """The paper's pack when it was made from these very blocks, else None."""
        pack = read_json(self.root / pid / "pack.json")
        return pack if pack and pack.get("blocks_sha256") == blocks_hash(data) else None

    def _pack_tables(self, pid, data):
        """{block id: rows} of the corrected tables in the paper's pack (prepare.py checked each against the PDF's
        text layer before storing it), when the pack was made by Claude from these very blocks. The only part of
        a pack that a paper loaded whole uses."""
        pack = self.current_pack(pid, data)
        if not pack or pack.get("by") != "claude":
            return {}
        tables = pack.get("tables")
        return {t["block"]: t["text"] for t in (tables if isinstance(tables, list) else [])
                if isinstance(t, dict) and isinstance(t.get("block"), str) and isinstance(t.get("text"), str) and t["text"].strip()}

    def mark_pack(self, pid, version):
        """Say which corrected tables a paper's pack carries (None: none), so its text is rebuilt. True if it changed."""
        with self._lock:
            meta = self.get(pid)
            if meta is None or meta.get("pack_version") == version:
                return False
            return self._update(pid, pack_version=version) is not None

    def mark_tables(self, pid, version):
        """Say that every table of this paper has a reading for this reader version, so load_paper applies them
        (once, all together: each change of the paper's text costs the model a full re-read of it). Returns False
        when the paper is gone."""
        return self._update(pid, tables_version=version) is not None

    def rename(self, pid, title):
        """Set the title shown for a paper. The automatic one stays in `auto_title`, and a later parse never
        replaces a title set here. An empty title goes back to the automatic one."""
        if not isinstance(title, str):
            raise LibraryError("the title must be text")
        title = one_line(re.sub(r"[\x00-\x1f\x7f]", " ", title), MAX_TITLE)
        with self._lock:
            meta = self.get(pid)
            if meta is None:
                raise LibraryError("unknown paper", 404)
            auto = meta.get("auto_title") or meta.get("title") or pid
            if title:
                return self._update(pid, title=title, title_custom=True, auto_title=auto)
            return self._update(pid, title=auto, title_custom=False, auto_title=auto)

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
                    return self._retry(m)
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
            try:
                pkg.mkdir(parents=True)
            except FileExistsError:   # not a folder of ours, so nothing to clean up
                raise LibraryError(f"cannot store the paper: {pid!r} is already used by a file in the library folder", 409) from None
            except OSError as e:
                raise LibraryError(f"could not create the paper's folder: {e.strerror or e}", 500) from None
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

    def _retry(self, meta):
        """The paper these bytes already are. A failed one is queued again (the user is trying again)."""
        if meta.get("state") != "failed":
            return {**meta, "duplicate": True}
        meta = self._update(meta["id"], state="queued", error=None, progress=None, attempts=0) or meta
        self._wake.set()
        return meta

    def add_arxiv(self, arxiv_id):
        arxiv_id = str(arxiv_id or "").strip()
        if not ARXIV_RX.fullmatch(arxiv_id):
            raise LibraryError(f"not an arXiv id: {one_line(arxiv_id, 40)!r}")
        with self._lock:
            existing = self.get(arxiv_id)
            if existing:
                return self._retry(existing)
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
            if meta and meta.get("state") == "parsing" and not self._left_over(pid):
                raise LibraryError("this paper is being parsed; remove it when that has finished", 409)
            # Moved out first: a file written into the folder meanwhile (search's vectors) would leave it half removed.
            # What cannot be deleted now is in .reparse, which the next start empties.
            gone = self.root / REPARSE / f"{pid}.deleted"
            gone.parent.mkdir(exist_ok=True)
            shutil.rmtree(gone, ignore_errors=True)
            os.replace(pkg, gone)
            shutil.rmtree(gone, ignore_errors=True)
            self._cache.pop(pid, None)

    def _left_over(self, pid):
        """True for a `parsing` paper nobody is parsing: its process died. Only this process's worker
        parsing it right now, or another process that holds the lock, makes it busy."""
        if pid in self._current:
            return False
        if self._owner_file is not None:
            return True
        try:
            with open(self.root / ".lock", "a") as f:   # nobody holds the lock if we can take it
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    # ---- the worker --------------------------------------------------------
    def become_owner(self):
        """Take the lock that lets this process parse; True if it has it. The first time, whatever a
        process that died left half-done is queued again, or failed if it was started twice already."""
        with self._lock:   # a second worker must not claim a paper before resume() has put the old ones back
            if self._owner_file is not None:
                return True
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                f = open(self.root / ".lock", "a")
            except OSError:
                return False
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                return False
            self._owner_file = f
            self.resume()
            return True

    def release(self):
        f, self._owner_file = self._owner_file, None
        if f:
            f.close()

    def resume(self):
        with self._lock:
            for pid in self._ids():
                if (self.root / pid / OLD_FIGURES).is_dir():   # a stop in the middle of swapping a new parse in
                    # Told by blocks.json and not by what is left of the new parse: a run that could not move the
                    # old figures back has cleared that away, and these are then the only ones.
                    if self._parser_of(pid) != pdfparse.PARSER:   # ... before blocks.json was replaced
                        restore_figures(self.root / pid)
                    else:
                        shutil.rmtree(self.root / pid / OLD_FIGURES, ignore_errors=True)
            shutil.rmtree(self.root / REPARSE, ignore_errors=True)   # a new parse the last run did not finish
            for m in self.list_papers():
                if m.get("state") in ("parsing", "queued"):
                    if (m.get("attempts") or 0) >= MAX_ATTEMPTS:
                        self._update(m["id"], state="failed", progress=None, error="parsing was interrupted twice")
                    elif m["state"] == "parsing":
                        self._update(m["id"], state="queued", progress=None)

    def start(self):
        self._stop = False
        self._threads = []
        for i in range(self.parallel):
            t = threading.Thread(target=self._run, name=f"library-worker-{i}", daemon=True)
            self._threads.append(t)   # listed before it starts: a stop that lands in between still sees it
            t.start()

    def stop(self):
        self._stop = True
        self._wake.set()
        end = time.monotonic() + 30
        for t in self._threads:
            try:
                t.join(timeout=max(0.1, end - time.monotonic()))
            except RuntimeError:   # listed but never started: a stop landed inside start()
                pass
        self.release()

    def _run(self):
        try:
            self.finish_reparsed()
        except Exception as e:
            print(f"[library] could not finish parsing a paper again: {one_line(e)}", file=sys.stderr, flush=True)
        while not self._stop:
            try:
                self._wake.clear()
                if not self.parse_next() and not self.reparse_next():
                    self._wake.wait(RESCAN)   # also looks again for papers another process queued
            except Exception as e:   # whatever happens, the worker must keep going
                print(f"[library] worker error: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self._wake.wait(1)

    def _claim(self):
        if not self.become_owner():
            return None
        with self._lock:
            for m in self.list_papers():
                if m.get("state") == "queued":
                    self._update(m["id"], state="parsing", progress={"done": 0, "total": m.get("pages") or 0},
                                 attempts=(m.get("attempts") or 0) + 1)
                    self._current.add(m["id"])
                    return m["id"]
        return None

    def parse_next(self, on_progress=None):
        """Parse the oldest queued paper; returns its id, or None when nothing is queued or this process
        may not parse (another one holds the lock)."""
        pid = self._claim()
        if pid is None:
            return None
        last = [0.0]

        def progress(done, total):
            t = time.monotonic()
            if done == total or t - last[0] >= 0.5:   # meta.json is rewritten at most about twice a second
                last[0] = t
                self._update(pid, progress={"done": done, "total": total}, pages=total)
            if on_progress:
                on_progress(done, total)

        try:
            try:
                data = self._run_parser(pid, progress)
            except ParseFailed as e:
                self._fail(pid, str(e))
            except Stopped:   # not the paper's fault: it goes back in line without using up an attempt
                with self._lock:
                    meta = self.get(pid) or {}
                    self._update(pid, state="queued", progress=None, attempts=max(0, (meta.get("attempts") or 1) - 1))
            else:
                q = data["quality"]
                with self._lock:   # read and write as one step: a rename in between would be overwritten
                    meta = self.get(pid)
                    auto = data["title"] or meta.get("auto_title") or meta["title"]
                    self._update(pid, state="ready", auto_title=auto,
                                 title=meta["title"] if meta.get("title_custom") else auto,
                                 pages=len(data["pages"]), progress={"done": len(data["pages"]), "total": len(data["pages"])},
                                 error=None, low_quality=q["low_quality"], flagged_pages=len(q["flagged_pages"]))
        except Exception as e:   # not the parser: a full disk while writing meta.json, a vanished folder
            print(f"[library] {pid}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            try:
                self._fail(pid, f"internal error: {type(e).__name__}: {e}")
            except Exception as e2:
                print(f"[library] {pid}: could not mark it failed: {type(e2).__name__}: {e2}", file=sys.stderr, flush=True)
        finally:
            self._current.discard(pid)
        return pid

    # ---- parsing again after the parser changed ------------------------------
    def _parser_of(self, pid):
        path = self.root / pid / "blocks.json"
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return None
        hit = self._parsers.get(pid)
        if not hit or hit[0] != mtime:
            hit = self._parsers[pid] = (mtime, (read_json(path) or {}).get("parser"))
        return hit[1]

    def _claim_stale(self):
        """A ready paper whose blocks.json was made by another version of this parser, or None (a package some other
        program wrote is not ours to rebuild). One that failed with this version, or was interrupted MAX_ATTEMPTS
        times, is left as it is until the version changes again."""
        with self._lock:
            for m in self.list_papers():
                if m.get("state") != "ready":
                    continue
                made = self._parser_of(m["id"])
                tried = m.get("reparse") or {}
                attempts = tried.get("attempts", 0) if tried.get("parser") == pdfparse.PARSER else 0
                ours = made and made.get("name") == pdfparse.PARSER["name"]
                if ours and made != pdfparse.PARSER and attempts < MAX_ATTEMPTS:
                    # refused for an id that is not a package of this library: nothing is done under such a name
                    if self._update(m["id"], reparse={"parser": pdfparse.PARSER, "attempts": attempts + 1}) is not None:
                        return m["id"]
        return None

    def reparse_next(self):
        """Parse one out-of-date ready paper again; returns its id, or None. The paper stays ready, with its old
        text, until the new parse is complete; it is written outside the package so a delete meanwhile is safe."""
        if not self.become_owner() or not self._reparsing.acquire(blocking=False):
            return None
        pid = out = None
        try:
            pid = self._claim_stale()
            if pid is None:
                return None
            out = self.root / REPARSE / pid
            shutil.rmtree(out, ignore_errors=True)
            sha = (self.get(pid) or {}).get("sha256")
            try:
                data = self._run_parser(pid, lambda done, total: None, out)
                if data.get("parser") != pdfparse.PARSER:   # would be out of date again at once, for ever
                    raise ParseFailed("the parser changed since the app started; restart the app")
                self._swap_parse(pid, out, data, sha)
            except Stopped:   # not the paper's fault: the attempt is given back
                self._give_back(pid)
            except Exception as e:   # the old parse stays; not tried again with this parser
                print(f"[library] {pid}: parsing it again failed, the old text stays: {one_line(e)}", file=sys.stderr, flush=True)
                self._update(pid, reparse={"parser": pdfparse.PARSER, "attempts": MAX_ATTEMPTS})
            return pid
        finally:
            if out is not None:
                shutil.rmtree(out, ignore_errors=True)
            self._reparsing.release()

    def _give_back(self, pid):
        with self._lock:
            tried = (self.get(pid) or {}).get("reparse")
            if tried:
                self._update(pid, reparse={**tried, "attempts": max(0, tried.get("attempts", 1) - 1)})

    def _swap_parse(self, pid, out, data, sha=None):
        """Put a new parse in place of the old one. Under the app's question lock as well as the library's: an answer
        reads the paper's text more than once, and every reading must be of one parse."""
        while self.gate is not None and not self.gate.acquire(timeout=0.25):
            if self._stop:
                raise Stopped()
        self.swapping = True
        try:
            with self._lock:
                meta = self.get(pid)
                if meta is None or meta.get("state") != "ready" or (sha and meta.get("sha256") != sha):
                    return   # deleted (and perhaps added again) while it was being parsed
                pkg = self.root / pid
                old = read_json(pkg / "blocks.json") or {}
                check_not_worse(old, data)
                store = self.tables() if self.tables else None
                if store is not None:   # before the swap, so no load sees the new blocks without their readings
                    try:
                        store.rekey(pid, {b["id"]: tableread.block_hash(b) for b in data.get("blocks") or []
                                          if b.get("type") in ("table", "caption")})
                    except (ValueError, TypeError, KeyError, sqlite3.Error) as e:
                        print(f"[library] {pid}: the table readings could not be moved: {one_line(e)}", file=sys.stderr, flush=True)
                swap_files(pkg, out)
                try:
                    self._note_parsed(pid, meta, data)
                except OSError as e:   # the new blocks are in all the same, so what points at them follows now
                    print(f"[library] {pid}: the new text is in, but meta.json could not be written (again at the next "
                          f"start): {one_line(e)}", file=sys.stderr, flush=True)
            self._tell_reparsed(pid)
        finally:
            self.swapping = False
            if self.gate is not None:
                self.gate.release()

    def _note_parsed(self, pid, meta, data):
        """What meta.json says of a paper whose new parse is in. `remap` stays until what points at its blocks has
        followed, so a stop in between is made up for at the next start."""
        q = data["quality"]
        auto = data.get("title") or meta.get("auto_title") or meta["title"]
        meta.update(auto_title=auto, title=meta["title"] if meta.get("title_custom") else auto,
                    pages=len(data["pages"]), progress={"done": len(data["pages"]), "total": len(data["pages"])},
                    low_quality=q["low_quality"], flagged_pages=len(q["flagged_pages"]), remap=True)
        meta.pop("reparse", None)
        self._cache.pop(pid, None)
        write_json(self.root / pid / "meta.json", meta)

    def _tell_reparsed(self, pid):
        if self.reparsed is None:
            return
        try:
            self.reparsed(pid)
        except Exception as e:   # the new parse is in; whoever listens must not undo that, and is told again next start
            print(f"[library] {pid}: after parsing it again: {one_line(e)}", file=sys.stderr, flush=True)
            return
        with self._lock:
            meta = self.get(pid)
            if meta and meta.pop("remap", None):
                write_json(self.root / pid / "meta.json", meta)

    def finish_reparsed(self):
        """Once at start-up: a run that stopped after a new parse was swapped in, but before meta.json or the chats
        had followed."""
        if not self.become_owner():
            return
        for m in self.list_papers():
            if m.get("state") != "ready":
                continue
            half = (m.get("reparse") or {}).get("parser") == pdfparse.PARSER and self._parser_of(m["id"]) == pdfparse.PARSER
            if half:   # blocks.json is the new one, meta.json still the old
                data = read_json(self.root / m["id"] / "blocks.json")
                with self._lock:
                    self._note_parsed(m["id"], m, data)
            if half or m.get("remap"):
                self._tell_reparsed(m["id"])

    def _run_parser(self, pid, progress, out=None):
        """Run pdfparse.py on a paper in a child process and return its blocks.json, written into `out` (the
        package itself when omitted). Ends the child when it takes longer than the limit or the library is stopped."""
        pkg = self.root / pid
        out = out or pkg
        started = time.monotonic()
        total, buf, why = 0, b"", None
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(parser_command(pkg / "paper.pdf", out, pid), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=err, bufsize=0)
            try:
                fd = proc.stdout.fileno()
                while why is None:
                    limit = LIMIT_BASE + LIMIT_PER_PAGE * total if total else LIMIT_UNKNOWN
                    if self._stop:
                        why = "stop"
                    elif time.monotonic() - started > limit:
                        why = "timeout"
                    elif select.select([fd], [], [], 0.2)[0]:
                        chunk = os.read(fd, 65536)
                        if not chunk:
                            break
                        *lines, buf = (buf + chunk).split(b"\n")
                        buf = buf[-200:]   # a child that never ends a line must not fill memory
                        for line in lines:
                            m = PROGRESS_RX.fullmatch(line.decode("ascii", "replace").strip())
                            if m:
                                total = int(m[2])
                                progress(int(m[1]), total)
                if why is None:   # stdout closed: the child is ending
                    try:
                        proc.wait(timeout=max(1, LIMIT_BASE + LIMIT_PER_PAGE * total - (time.monotonic() - started)))
                    except subprocess.TimeoutExpired:
                        why = "timeout"
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                proc.stdout.close()
            if why == "stop":
                raise Stopped()
            if why == "timeout":
                raise ParseFailed("the parser took too long")
            if proc.returncode != 0:
                err.seek(0, os.SEEK_END)
                err.seek(max(0, err.tell() - 65536))
                said = [l[len("error:"):].strip() for l in err.read().decode("utf-8", "replace").splitlines()
                        if l.startswith("error:")]
                raise ParseFailed(one_line(said[-1]) if said and said[-1] else "the parser stopped unexpectedly")
        data = read_json(out / "blocks.json")
        if not data or not isinstance(data.get("pages"), list) or not isinstance(data.get("quality"), dict):
            raise ParseFailed("the parser stopped unexpectedly")
        return data

    def _fail(self, pid, message):
        pkg = self.root / pid
        (pkg / "blocks.json").unlink(missing_ok=True)
        shutil.rmtree(pkg / "figures", ignore_errors=True)
        self._update(pid, state="failed", progress=None, error=one_line(message) or "parsing failed")


# ---- blocks.json -> the shape tutor.py reads ---------------------------------
def restore_figures(pkg):
    shutil.rmtree(pkg / "figures", ignore_errors=True)
    os.replace(pkg / OLD_FIGURES, pkg / "figures")


def swap_files(pkg, out):
    """The figures and blocks.json in `out` replace the package's. blocks.json goes last and in one step; until it has,
    the old figures wait inside the package and come back if anything fails (resume() does the same after a kill)."""
    had = (pkg / "figures").exists()
    shutil.rmtree(pkg / OLD_FIGURES, ignore_errors=True)
    if had:
        os.replace(pkg / "figures", pkg / OLD_FIGURES)
    try:
        if (out / "figures").exists():
            os.replace(out / "figures", pkg / "figures")
        os.replace(out / "blocks.json", pkg / "blocks.json")
    except BaseException:
        if had:
            restore_figures(pkg)
        else:
            shutil.rmtree(pkg / "figures", ignore_errors=True)
        raise
    shutil.rmtree(pkg / OLD_FIGURES, ignore_errors=True)


def check_not_worse(old, new):
    """Raise ParseFailed when a new parse has plainly lost the paper: the old one then stays."""
    def words(data):
        return sum(len((b.get("text") or "").split()) for b in data.get("blocks") or [])
    if not new.get("blocks"):
        raise ParseFailed("the new parse is empty")
    if new["quality"].get("low_quality") and not (old.get("quality") or {}).get("low_quality"):
        raise ParseFailed("the new parse is of low quality and the old one was not")
    if words(new) * 2 < words(old):
        raise ParseFailed("the new parse has less than half the words of the old one")


def letters(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())


def tokens(text):
    """The words and numbers of a text, a number with its decimal point or thousands marks as one."""
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", unicodedata.normalize("NFKC", text or "").casefold())


def place_block(page, quoted, blocks, rects=None):
    """The id of the block that `quoted` text on `page` lies in, going by the text and not by an id that a new parse
    may have given to another block: the only block of the page that contains the text, else None. `rects` (boxes in
    the frame of `bbox`), when known, must touch the block: two blocks may read the same, and when nothing tells them
    apart neither is given, the one it named before included (that id may now be the other one). A very short quote counts only as whole
    words and numbers. A table's text is rewritten as rows that name their columns, so for a table the words of the
    quote need only all be in it."""
    want, words = letters(quoted), tokens(quoted)
    if not want:   # nothing, or only symbols: every block would contain it
        return None

    def holds(b):
        text = b.get("text") or ""
        have = tokens(text)
        if len(want) < SHORT_QUOTE:
            found = any(have[i:i + len(words)] == words for i in range(len(have)))
        else:   # inside words too: a line break may have split or joined them
            found = want in letters(text)
        return found or b.get("type") == "table" and set(words) <= set(have)

    def touches(b):
        x0, y0, x1, y1 = b.get("bbox") or (0, 0, 0, 0)
        return any(min(x1, r[2]) > max(x0, r[0]) and min(y1, r[3]) > max(y0, r[1]) for r in rects)

    found = [b["id"] for b in blocks if b.get("id") and b.get("page") == page and holds(b) and (not rects or touches(b))]
    return found[0] if len(found) == 1 else None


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


def unique_titles(sections, parent_of):
    """Rename repeated titles in place (see paper_from_blocks)."""
    original = {s["sid"]: s["title"] for s in sections if s.get("sid")}
    count = Counter(s["title"] for s in sections)
    for s in sections:
        parent = original.get(parent_of.get(s.get("sid")))
        if count[s["title"]] > 1 and parent:
            s["title"] = f"{parent} › {s['title']}"
    seen = Counter()
    for s in sections:
        seen[s["title"]] += 1
        if seen[s["title"]] > 1:
            s["title"] = f"{s['title']} ({seen[s['title']]})"


def paper_from_blocks(data, pid, readings=None):
    """`readings` maps a block id to the rows a picture reading gave for it (tableread.py, in the parser's own row
    shape). Rules (the JSON of evals/ingest.py is the model):
    - one section per heading, titled with the heading text, blocks in reading order;
      a heading with no text of its own stays, so read_section can still list and find it
    - appendix is true for blocks in the appendix zone
    - front matter is left out (the title is the paper's title); so is the references zone,
      as evals/ingest.py drops the bibliography
    - a table is its caption line followed by its `- ` rows, as one block; a figure is its
      caption text only (the text inside the picture is noise); equations stay as text
    - non-front blocks before any heading go in "Preamble"; front blocks after a front
      "Abstract" heading go in "Abstract"
    - a reading replaces the text of the table block it is stored under; one stored under a "Table N" caption
      that has no table block (the reader found the table anyway) follows that caption, so the caption and the
      rows read as one table block, as a parsed table does
    - each section also keeps its blocks ({id, page, type, text}, a table also the id of its caption as `caption`):
      what a citation points into (citations.py); the model is shown none of it
    - section titles are unique, so a tool can name one: a repeated title is qualified with its
      parent heading's ("Parent › Title"), and what is still repeated gets " (2)", " (3)"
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

    parent_of = {s.get("id"): s.get("parent") for s in data.get("sections") or [] if isinstance(s, dict)}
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
                cur = {"title": text, "parts": [], "appendix": False, "sid": b.get("section")}
                sections.append(cur)
                continue
            if not in_abstract:
                continue
        if typ == "heading":
            if text:
                cur = {"title": text, "parts": [], "appendix": zone == "appendix", "sid": b.get("section")}
                sections.append(cur)
            continue
        if typ == "figure":
            continue
        if readings and readings.get(b.get("id")):
            if typ == "table":
                text = readings[b["id"]].strip()
            elif typ == "caption":   # a caption with no table block: its rows follow it
                text = f"{text}\n{readings[b['id']].strip()}" if text else readings[b["id"]].strip()
        if typ == "table":
            cap = (blocks[caption_of[i]].get("text") or "").strip() if i in caption_of else ""
            if not cap and b.get("label"):   # no caption block: the label alone, so get_table can find it by number
                cap = f"{str(b['label']).strip()}:"
            text = f"{cap}\n{text}" if cap and text else cap or text
        if not text:
            continue
        if cur is None:
            cur = {"title": "Preamble", "parts": [], "appendix": zone == "appendix"}
            sections.append(cur)
        part = {"id": b.get("id"), "page": b.get("page"), "type": typ, "text": text}
        if typ == "table" and i in caption_of:
            part["caption"] = blocks[caption_of[i]].get("id")
        cur["parts"].append(part)
    unique_titles(sections, parent_of)
    # The one place paper text becomes what the app shows a model: sections, chunks and the title all come from here.
    out = [{"title": defuse_markers(s["title"]), "text": defuse_markers("\n\n".join(p["text"] for p in s["parts"])),
            "appendix": s["appendix"], "sid": s.get("sid"),
            "blocks": [{**p, "text": defuse_markers(p["text"])} for p in s["parts"]]}
           for s in sections]
    return {"id": pid, "title": defuse_markers(data.get("title") or pid), "sections": out, "chunks": pack(out)}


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

    if not lib.become_owner():   # the app (or another `add`) is parsing: it reads what was stored
        waiting = sum(m["state"] in ("queued", "parsing") for m in lib.list_papers())
        print(f"another process is running the library; {waiting} paper(s) are waiting for it to parse")
        return 1 if bad else 0
    tty = sys.stdout.isatty()
    try:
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
            bad += meta["state"] != "ready"
    finally:
        lib.release()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
