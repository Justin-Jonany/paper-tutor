"""The table-reading queue: every table of every ready paper is read from a picture by the small model, in the
background, and only while nobody is using the model.

One worker thread. Each table is one request to the engine, made while holding the app's question lock (`gate`):
the engine has one slot, and a table request replaces what it holds, so a table and an answer can never overlap.
The lock is taken without waiting, and only when no question has come for `idle` seconds, the model loaded is the
reading model with pictures on, and no switch is under way. A question or a model switch calls `yield_now()` before
it takes the lock: the queue then closes its connection to the engine (llama-server stops computing for a client
that went away), stores nothing for that table, lets go of the lock and puts the table back in line. Chat always wins,
and a table of 15 to 150 s on the real model is never waited for.

Readings are cached by `tableread.Store`. The paper's text changes once, when its last table has a record: the queue
then tells the library (`mark_tables`), which applies the readings from then on. Until that, the model sees the
parser's text for every table, because each change of the text costs the model a full re-read of the paper.

Nothing here loads, switches or stops a model. Standard library only (tableread brings PyMuPDF).
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import tableread

IDLE = 10.0           # seconds without a question before a table may be read
RETRY_PAUSE = 15.0    # seconds before a table whose reading failed (engine down, error answer) is tried again
MAX_FAILURES = 3      # real failures of one table before it keeps the parser's text, so the paper can finish
POLL = 0.5            # seconds between looks when there is nothing to do
YIELD_WAIT = 10.0     # the longest a question waits for the queue to let go of the lock
JOBS_LIMIT = 120      # seconds the child that lists a paper's tables may take
RENDER_LIMIT = 60     # ... and the child that makes one picture
JOBS_PAUSE = 300.0    # seconds before a paper whose tables could not be listed is tried again
MAX_PLANS = 3         # tries at listing a paper's tables; after that the paper counts as having none
MAX_OUT = 64 * 1024 * 1024   # bytes of a child's answer (the jobs) that are read
MAX_PNG = 16 * 1024 * 1024   # bytes of a picture that are read
TABLEREAD = Path(__file__).with_name("tableread.py")
HTTP_TIMEOUT = 600    # seconds the engine may stay silent: a table took up to 150 s on the 9B

# What a kept table's reason says, in words a reader of the context panel understands.
KEPT_WHY = {"unverified_numbers": "a number did not match the PDF", "lost_numbers": "numbers were missing from the reading",
            "length": "the reading ran too long", "degenerate": "the reading ran on with empty or repeated rows", "empty": "the reading was empty", "not_a_table": "the reading was not a table",
            "ragged": "the reading was not a clean table", "shifted_columns": "values sat under the wrong column names",
            "lost_header": "words of the table's header were missing from the reading",
            "reader_failed": "the reader failed",
            "render_failed": "the picture could not be made", "too_large": "the table was too large to read",
            "unknown": "no reason was kept"}


def jobs_command(pdf, blocks):
    return [sys.executable, str(TABLEREAD), "jobs", str(pdf), str(blocks)]


def render_command(pdf, out, job):
    return [sys.executable, str(TABLEREAD), "render", str(pdf), str(out), str(job["page"]), *(repr(float(v)) for v in job["box"])]


class ChildFailed(Exception):
    """The child that does the PDF work failed; the message is a fixed phrase, never the child's own words."""


class Aborted(Exception):
    """The request was cut off on purpose (a question, a switch or the app stopping): not an error."""


class ReadError(Exception):
    """The engine answered, but not with a reading."""


def _read_stream(r):
    """The streamed answer as the reply a non-streamed one would be: {"choices": [{"finish_reason", "message"}]}.
    A reading that runs away (tableread.degenerate) is cut here: the reply carries finish_reason "degenerate", and
    the caller closing the socket is what tells the engine to stop computing."""
    text, finish = [], None
    for raw in r:
        line = raw.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        try:
            ev = json.loads(payload)
        except ValueError:
            raise ReadError("the engine's stream was not JSON") from None
        for ch in ev.get("choices") or []:
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                text.append(piece)
                if "\n" in piece and tableread.degenerate("".join(text)):
                    return {"choices": [{"finish_reason": "degenerate", "message": {"content": "".join(text)}}]}
            finish = ch.get("finish_reason") or finish
    if finish is None:
        raise ReadError("the engine's stream ended before the reading was complete")
    return {"choices": [{"finish_reason": finish, "message": {"content": "".join(text)}}]}


def post_chat(url, body, stop, timeout=HTTP_TIMEOUT):
    """POST the (streamed) request to the engine's chat endpoint and return the reply. The call runs in a helper
    thread while this one looks at `stop()` every 0.1 s: when it turns true the socket is shut down, which ends the
    request at once (the engine sees the client go away) and raises Aborted."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    conn.connect()   # first, and the socket kept: an answer that says "Connection: close" makes conn drop its own reference
    sock = conn.sock
    box, done = {}, threading.Event()

    def work():
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            if r.status == 200:
                box["reply"] = _read_stream(r)
            else:
                box["status"], box["data"] = r.status, r.read()
        except BaseException as e:   # reported to the caller below, whatever it is
            box["error"] = e
        finally:
            done.set()

    threading.Thread(target=work, daemon=True, name="table-post").start()
    try:
        while not done.wait(0.1):
            if stop():
                end = time.monotonic() + 5
                while not done.is_set() and time.monotonic() < end:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    done.wait(0.05)
                raise Aborted()
    finally:
        conn.close()
        sock.close()   # also what ends a request the stream was cut off from
    if "error" in box:
        raise box["error"]
    if "reply" not in box:
        raise ReadError(f"HTTP {box['status']}: {box['data'][:200].decode('utf-8', 'replace')}")
    return box["reply"]


def one_line(e):
    return " ".join(f"{type(e).__name__}: {e}".split())[:200]


class TableQueue:
    def __init__(self, *, library, store, gate, engine_url, engine_state, identity, forget=None, idle=IDLE,
                 retry_pause=RETRY_PAUSE, post=None, hold_off=None, applied=None, open_paper=None, skip=None):
        """`library`: library.Library (ready papers, their files, mark_tables). `store`: tableread.Store. `gate`:
        the question lock. `engine_url()`: where the engine is. `engine_state()` -> (ok, why): whether the reading
        model is loaded with pictures on and no switch is under way, and if not, why in plain words. `identity()`:
        what the READING model's files are (see tableread.reader_version), None when they cannot be read; it
        names no launch, so it is known while another model is loaded. `forget()`: called under the lock before a
        table is sent, to say the slot no longer holds the paper (papercache.PaperCache.forget). `post(body, stop)`
        replaces the engine call (tests). `hold_off()`: true while something that outranks table reading (a warm-up)
        is pending or running; no table is started then. `applied(pid)`: called, without waiting, when the paper's
        readings were just applied, so its text is no longer the one the model has read. `open_paper()`: the id of the
        paper the reader has open (None when unknown); its unread tables are chosen before the others, table by table.
        `skip(pid)`: true for a paper whose tables need no reading (prepare.py: a Claude pack settled them all)."""
        self.lib, self.store, self.gate = library, store, gate
        self._url, self._engine_state, self._identity, self._forget = engine_url, engine_state, identity, forget
        self._hold_off, self._applied, self._open_paper = hold_off, applied, open_paper
        self._skip = skip
        self.idle, self.retry_pause = idle, retry_pause
        self._post = post or (lambda body, stop: post_chat(self._url(), body, stop))
        self._cond = threading.Condition()
        self._last_activity = float("-inf")   # when a question or a switch last asked the queue to give way
        self._holding = False                 # the worker holds the question lock for a table
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self._mutex = threading.Lock()        # a record is stored, or a paper's rows deleted, never both at once
        self._plans = {}                      # paper id -> {"key", "jobs" (None until listed), "tries", "retry_at", "why"}
        self._child = None                    # the child process doing PDF work right now, so stop() can end it
        self._child_lock = threading.Lock()
        self._failures = {}                   # (paper, block) -> real failures so far
        self._version = None
        self._why = ""                        # why the worker is not reading right now ("" while it is busy)
        self._working = None                  # the paper whose tables are being read, between tables too
        self._pause_until = 0.0
        self._problem = ""

    # ---- lifecycle ---------------------------------------------------------------
    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="table-queue", daemon=True)
        self._thread.start()

    def stop(self):
        """End the worker: a request in flight is cut off (it comes back as an abort), so this returns quickly."""
        self._stop.set()
        self._wake.set()
        with self._child_lock:
            if self._child is not None and self._child.poll() is None:
                self._child.terminate()   # the worker's own loop notices the stop and kills it if it does not end
        t, self._thread = self._thread, None
        if t is not None:
            t.join(30)

    # ---- giving way ----------------------------------------------------------------
    def note_activity(self):
        """A question just ended: the quiet time counts from now."""
        with self._cond:
            self._last_activity = time.monotonic()

    def yield_now(self, timeout=YIELD_WAIT):
        """Called before taking the question lock (a question, a switch, a delete): the queue cuts off a table in
        flight and holds nothing back for `idle` seconds. Returns once the queue no longer holds the lock (False
        if it still does after `timeout`)."""
        end = time.monotonic() + timeout
        with self._cond:
            self._last_activity = time.monotonic()
            while self._holding and time.monotonic() < end:
                self._cond.wait(max(0.01, end - time.monotonic()))
            return not self._holding

    def yield_if_reading(self, timeout=YIELD_WAIT):
        """`yield_now` for a caller that is not a question (the warm-up): cuts a table in flight, but when none is,
        starts no quiet time, so the tables are not held back for nothing."""
        with self._cond:
            if not self._holding:
                return True
        return self.yield_now(timeout)

    # ---- what the page shows -----------------------------------------------------------
    def paper_state(self, pid):
        """The `tables` object of a ready paper (None for a paper that is not ready or unknown): counts and a
        plain-words reason, never table text."""
        plan = self._plans.get(pid)
        version = self._version
        empty = {"done": 0, "total": 0, "replaced": 0, "same": 0, "kept": 0, "unchecked": 0, "merged": 0, "kept_why": []}
        if self._skip is not None and self._skip(pid):
            return {**empty, "state": "none", "why": "the tables come from the prepared pack"}
        if plan is None:
            m = self.lib.get(pid)
            if not m or m.get("state") != "ready":
                return None
            return {**empty, "state": "waiting", "total": None, "why": "counting the tables"}
        if plan["jobs"] is None:   # its tables could not be listed yet; tried again later
            return {**empty, "state": "waiting", "total": None, "why": plan["why"]}
        ids = [j["block"] for j in plan["jobs"]]
        if not ids:
            return {**empty, "state": "none", "why": plan["why"]}
        if version is None:
            return {**empty, "state": "off", "total": len(ids), "why": "the reading model's files cannot be read"}
        try:
            hashes = {j["block"]: j["hash"] for j in plan["jobs"]}
            pending = len(self.store.pending(pid, ids, version, hashes))
            counts = self.store.counts(pid, version, hashes)
            reasons = self.store.kept_reasons(pid, version, hashes)
        except Exception as e:   # a cache that cannot be read must not break the library list
            print(f"[tables] the table cache cannot be read: {one_line(e)}", file=sys.stderr, flush=True)
            return {**empty, "state": "off", "total": len(ids), "why": "the table cache could not be read"}
        out = {**empty, **{k: counts[k] for k in tableread.STATUSES}, "done": len(ids) - pending, "total": len(ids),
               "kept_why": sorted({KEPT_WHY.get(r, KEPT_WHY["unknown"]) for r in reasons})}
        if not pending:
            return {**out, "state": "done", "why": ""}
        if self._working == pid and not self._why:
            return {**out, "state": "reading", "why": ""}
        why = self._why or (f"waiting for the tables of an earlier paper" if self._working else "waiting to start")
        return {**out, "state": "waiting", "why": why}

    # ---- the worker ---------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            worked = False
            try:
                worked = self._step()
            except Exception as e:   # whatever happens, the queue keeps going and no question is ever failed by it
                self._why = "the table reader hit an error; trying again"
                print(f"[tables] {one_line(e)}", file=sys.stderr, flush=True)
            if not worked:
                self._working = None
                self._wake.wait(POLL)
                self._wake.clear()

    def _papers(self):
        return [m for m in self.lib.list_papers() if m.get("state") == "ready"]

    def _jobs(self, m):
        """The paper's table jobs, planned once per (PDF, blocks.json). A PDF that cannot be planned has none."""
        pid = m["id"]
        bp, pdf = self.lib.blocks_path(pid), self.lib.pdf_path(pid)
        if bp is None or pdf is None:
            return []
        try:
            key = (m.get("sha256"), bp.stat().st_mtime_ns)
        except OSError:
            return []
        plan = self._plans.get(pid)
        if plan is None or plan["key"] != key:
            plan = self._plans[pid] = {"key": key, "jobs": None, "tries": 0, "retry_at": 0.0, "why": "counting the tables"}
        if plan["jobs"] is None and time.monotonic() >= plan["retry_at"]:
            try:
                plan["jobs"] = self._list_jobs(pdf, bp)
            except Aborted:
                return []
            except ChildFailed as e:
                plan["tries"] += 1
                print(f"[tables] {pid}: could not list its tables (try {plan['tries']} of {MAX_PLANS}): {e}",
                      file=sys.stderr, flush=True)
                if plan["tries"] >= MAX_PLANS:   # give up: the paper counts as having no readable tables
                    plan["jobs"], plan["why"] = [], "the PDF's tables could not be listed"
                else:
                    plan["retry_at"] = time.monotonic() + JOBS_PAUSE
                    plan["why"] = "the PDF's tables could not be listed; trying again later"
        return plan["jobs"] or []

    def _list_jobs(self, pdf, blocks):
        out = self._child_run(jobs_command(pdf, blocks), JOBS_LIMIT, MAX_OUT)
        try:
            jobs = json.loads(out)
        except ValueError:
            raise ChildFailed("the PDF reader's answer was not JSON") from None
        ok = (isinstance(jobs, list) and all(
            isinstance(j, dict) and isinstance(j.get("block"), str) and isinstance(j.get("page"), int)
            and isinstance(j.get("box"), list) and len(j["box"]) == 4 and isinstance(j.get("words"), list)
            and isinstance(j.get("spans"), list) and len(j["spans"]) == len(j["words"])
            and isinstance(j.get("text"), str) and isinstance(j.get("fallback"), bool) and isinstance(j.get("hash"), str)
            and (j.get("shares") is None or isinstance(j["shares"], str))
            for j in jobs))
        if not ok:
            raise ChildFailed("the PDF reader's answer had the wrong shape")
        jobs = [j for j in jobs if tableread.BLOCK_RX.fullmatch(j["block"])]
        ids = {j["block"] for j in jobs}
        # a job that shares a picture needs the job it shares it with, which is always an earlier one
        return [j if j.get("shares") in ids else {**j, "shares": None} for j in jobs]

    def _child_run(self, cmd, limit, cap):
        """Run `cmd` (no shell, stdin closed) with a time limit and return what it wrote to stdout (at most `cap`
        bytes). PDFs are untrusted, so MuPDF never runs in this process: a crash or a hang ends only the child. The
        child is ended (terminate, then kill) on the limit and when the queue stops. Raises ChildFailed with a fixed
        phrase (the child's last stderr line goes to this app's stderr only) and Aborted on a stop."""
        why = None
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
            with self._child_lock:
                self._child = proc
            end = time.monotonic() + limit
            try:
                while why is None:
                    try:
                        proc.wait(0.1)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if self._stop.is_set():
                        why = "stop"
                    elif time.monotonic() > end:
                        why = "timeout"
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                with self._child_lock:
                    self._child = None
            if why == "stop":
                raise Aborted()
            if why == "timeout":
                raise ChildFailed("the PDF reader took too long")
            if proc.returncode != 0:
                err.seek(0, os.SEEK_END)
                err.seek(max(0, err.tell() - 4096))
                lines = err.read().decode("utf-8", "replace").strip().splitlines()
                print(f"[tables] the PDF reader failed: {' '.join(lines[-1].split())[:200] if lines else 'no message'}",
                      file=sys.stderr, flush=True)
                raise ChildFailed("the PDF reader stopped unexpectedly")
            if os.fstat(out.fileno()).st_size > cap:
                raise ChildFailed("the PDF reader's answer was too large")
            out.seek(0)
            return out.read()

    def _render(self, pdf, job):
        """PNG bytes of the job's box, made by a child process (see _child_run)."""
        fd, path = tempfile.mkstemp(prefix="table-", suffix=".png")
        os.close(fd)
        try:
            self._child_run(render_command(pdf, path, job), RENDER_LIMIT, 0)
            if os.path.getsize(path) > MAX_PNG:
                raise ChildFailed("the picture was too large")
            with open(path, "rb") as f:
                png = f.read()
            if not png:
                raise ChildFailed("the picture was empty")
            return png
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _step(self):
        """One look at the whole library; reads at most one table. True when it did something (look again at once)."""
        ident = self._identity()
        version = tableread.reader_version(ident) if ident is not None else None
        self._version = version
        papers = self._papers()
        for gone in set(self._plans) - {m["id"] for m in papers}:
            self._plans.pop(gone, None)
        todo, open_todo = None, None
        open_id = self._open_paper() if self._open_paper is not None else None
        for m in papers:
            if self._skip is not None and self._skip(m["id"]):
                continue
            jobs = self._jobs(m)
            if not jobs or version is None:
                continue
            if self._share(m, jobs, version):
                return True   # records were stored; look again
            pending = set(self.store.pending(m["id"], [j["block"] for j in jobs], version, {j["block"]: j["hash"] for j in jobs}))
            if pending and m.get("tables_version") == version:
                # a reading went stale (the paper was parsed again): readings apply all together or not at all
                self._mark(m["id"], None)
            if not pending:
                if m.get("tables_version") != version:   # a stop between the last record and the mark, or a new reader
                    self._mark(m["id"], version)
                continue
            first = next((j for j in jobs if j["block"] in pending and not j.get("shares")), None)   # a shared table waits for its first
            if todo is None and first:
                todo = (m, first)
            if first and m["id"] == open_id:
                open_todo = (m, first)
        # chosen per table, so a paper opened mid-way gets the next table; a deleted or unknown id is never in `papers`
        todo = open_todo or todo
        if todo is None:
            self._why = ""
            return False
        if self._hold_off is not None and self._hold_off():
            self._why = "waiting while the open paper is read into the model"
            return False
        ok, why = self._engine_state()
        if not ok:
            self._why = why
            return False
        now = time.monotonic()
        if now < self._pause_until:
            self._why = self._problem or "waiting before trying again"
            return False
        if now - self._last_activity < self.idle:
            self._why = "waiting until questions have paused"
            return False
        return self._read(*todo, version, now)

    def _read(self, m, job, version, decided):
        pid = m["id"]
        self._working = pid
        if not tableread.fits(job["words"]):   # it would run into the token ceiling after minutes of the engine's time
            self._keep(m, job, version, "too_large")
            self._why = ""
            return True
        try:
            png = self._render(self.lib.pdf_path(pid), job)
        except Aborted:
            return False   # the queue is stopping
        except Exception as e:
            print(f"[tables] {pid}/{job['block']}: could not make the picture: {one_line(e)}", file=sys.stderr, flush=True)
            self._keep(m, job, version, "render_failed")
            self._why = ""
            return True
        if not self.gate.acquire(blocking=False):
            self._why = "an answer is being written"
            return False
        with self._cond:
            if self._last_activity >= decided:   # a question came while the picture was made
                self.gate.release()
                self._why = "waiting until questions have paused"
                return False
            self._holding = True
        try:
            self._why = ""
            if self._forget:
                self._forget()   # the slot is about to hold a picture, not the paper
            stop = lambda: self._stop.is_set() or self._last_activity >= decided   # noqa: E731
            try:
                rec = tableread.read_one(job, png, lambda body: self._post(body, stop))
            except Aborted:
                return True   # not a failure and not counted: the table stays first in line
            except Exception as e:
                self._failed(m, job, version, e)
                return True
            self._store(m, job, version, rec)
            self._problem = ""
            return True
        finally:
            self.gate.release()   # before the waiter is told, or its non-blocking take would still find it held
            with self._cond:
                self._holding = False
                self._cond.notify_all()

    def _failed(self, m, job, version, error):
        key = (m["id"], job["block"])
        self._failures[key] = n = self._failures.get(key, 0) + 1
        print(f"[tables] {m['id']}/{job['block']}: reading failed ({n} of {MAX_FAILURES}): {one_line(error)}",
              file=sys.stderr, flush=True)
        if n >= MAX_FAILURES:
            self._problem = ""
            self._keep(m, job, version, "reader_failed")
        else:
            self._problem = "the picture reader failed; trying again"
            self._pause_until = time.monotonic() + self.retry_pause

    def _keep(self, m, job, version, reason):
        """The parser's text stays for this table, and the paper can finish."""
        self._store(m, job, version, {"block": job["block"], "status": "kept", "text": job["text"], "raw": "", "reason": reason,
                                      "unverified": [], "missing": [], "fallback": job["fallback"], "seconds": 0})

    def _store(self, m, job, version, rec):
        """Keep a record, unless the paper was deleted (or replaced) while its table was being read. When this was
        the paper's last table, tell the library to apply the readings."""
        pid = m["id"]
        with self._mutex:
            cur = self.lib.get(pid)
            if cur is None or cur.get("sha256") != m.get("sha256") or cur.get("state") != "ready":
                return
            self.store.put(pid, version, {**rec, "jobhash": job["hash"]})
            self._failures.pop((pid, job["block"]), None)
            plan = self._plans.get(pid)
            if plan and plan["jobs"] is not None:
                self._share_records(pid, plan["jobs"], version)
            if plan and plan["jobs"] is not None and not self.store.pending(
                    pid, [j["block"] for j in plan["jobs"]], version, {j["block"]: j["hash"] for j in plan["jobs"]}):
                self._mark(pid, version)

    def _mark(self, pid, version):
        if self.lib.mark_tables(pid, version) and self._applied is not None:
            self._applied(pid)

    def _share_records(self, pid, jobs, version):
        """Store the record of every job that shares its picture with another one, made from the record of that other
        job (tableread.shared_record), when it has one and the stored record is not that already. Returns whether
        anything was stored. The caller holds `_mutex`. Never reads the engine: a table whose picture was read just
        needs the pointer or the parser's text, so a restart between the two records finishes it here."""
        sharers = [j for j in jobs if j.get("shares")]
        if not sharers:
            return False
        hashes = {j["block"]: j["hash"] for j in jobs}
        have = self.store.get(pid, version, hashes)
        stored = False
        for j in sharers:
            root = have.get(j["shares"])
            if root is None:
                continue
            rec = tableread.shared_record(j, root)
            mine = have.get(j["block"])
            if not mine or any(mine[k] != rec[k] for k in ("status", "text", "reason")):
                self.store.put(pid, version, {**rec, "jobhash": j["hash"]})
                stored = True
        return stored

    def _share(self, m, jobs, version):
        pid = m["id"]
        if not any(j.get("shares") for j in jobs):
            return False
        with self._mutex:
            cur = self.lib.get(pid)
            if cur is None or cur.get("sha256") != m.get("sha256") or cur.get("state") != "ready":
                return False
            return self._share_records(pid, jobs, version)

    def discard(self, pid):
        """The paper was deleted: its readings go, and one that comes back late from the engine is dropped."""
        with self._mutex:
            self.store.delete_paper(pid)
            self._plans.pop(pid, None)
            for k in [k for k in self._failures if k[0] == pid]:
                del self._failures[k]
