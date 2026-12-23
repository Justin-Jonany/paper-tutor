"""The table-reading queue: every table of every ready paper is read from a picture by the small model, in the
background, and only while nobody is using the model.

One worker thread chooses the tables and makes their pictures; each request to the engine then runs in its own thread.
The engine has several slots on one shared context window: slot 0 is the chat's and keeps its paper, the tables pin the
others (`id_slot`), so up to as many tables as there are such slots are read at once. No table takes the app's question
lock. One is started only while that lock is free (no answer, warm-up or switch), no question has come for `idle`
seconds, and the model loaded is the reading model with pictures on. A question or a warm-up calls `yield_now()`: all
tables in flight but the one furthest along are cut off (the connection is closed and llama-server stops computing for
a client that went away), nothing is stored for them and they are back in line; the one left goes on beside the answer.
A switch, a delete and the app stopping cut all of theirs and wait until the requests have ended. With an engine whose
slots the app does not know (`slots()` is 0) there is one table at a time, and a question cuts it too.

Readings are cached by `tableread.Store`. The paper's text changes once, when its last table has a record: the queue
then tells the library (`mark_tables`), which applies the readings from then on. Until that, the model sees the
parser's text for every table, because each change of the text costs the model a full re-read of the paper.

Nothing here loads, switches or stops a model. Standard library only (tableread brings PyMuPDF; regionpic the size of
a picture in tokens).
"""
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import regionpic
import tableread

IDLE = 10.0           # seconds without a question before a table may be read
RETRY_PAUSE = 15.0    # seconds before a table whose reading failed (engine down, error answer) is tried again
MAX_FAILURES = 3      # real failures of one table before it keeps the parser's text, so the paper can finish
POLL = 0.5            # seconds between looks when there is nothing to do
# memory_pressure() from here on reads one table at a time. Critical, not warning: a Mac with the 9B loaded sits at
# warning much of the time, and the shared window is allocated at load, so four tables cost little more than one.
PRESSURE_SHORT = 4
YIELD_WAIT = 10.0     # the longest a question waits for the queue to let go of the lock
JOBS_LIMIT = 120      # seconds the child that lists a paper's tables may take
RENDER_LIMIT = 60     # ... and the child that makes one picture
JOBS_PAUSE = 300.0    # seconds before a paper whose tables could not be listed is tried again
MAX_PLANS = 3         # tries at listing a paper's tables; after that the paper counts as having none
MAX_OUT = 64 * 1024 * 1024   # bytes of a child's answer (the jobs) that are read
MAX_PNG = 16 * 1024 * 1024   # bytes of a picture that are read
TABLEREAD = Path(__file__).with_name("tableread.py")
HTTP_TIMEOUT = 600    # seconds the engine may stay silent: a table took up to 150 s on the 9B
ERASE_LIMIT = 5       # seconds to empty a table's slot afterwards
PROMPT_TOKENS = 600   # a table request's text beside its picture: the prompt and the chat template, rounded up


def table_tokens(job):
    """The most one table can occupy of the shared window: its picture at the size tableread.render gives this box
    (counted as regionpic.image_tokens does, the finest tiling), the prompt, and the answer's own cap."""
    x0, y0, x1, y1 = job["box"]
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    scale = min(tableread.DPI / 72, math.sqrt(tableread.MAX_PIXELS / (w * h)), tableread.MAX_SIDE / max(w, h))
    picture = math.ceil(w * scale / regionpic.TOKEN_SIDE) * math.ceil(h * scale / regionpic.TOKEN_SIDE) + regionpic.TOKEN_EXTRA
    return picture + PROMPT_TOKENS + tableread.request_body(b"", job["words"])["max_tokens"]


def memory_pressure():
    """macOS's own level: 1 normal, 2 warning, 4 critical. Anything that cannot be asked counts as normal."""
    try:
        return int(subprocess.run(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                  capture_output=True, text=True, timeout=5).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1

HELD_WHY = "waiting while Claude prepares this paper"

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


def _read_stream(r, progress=None):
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
                if progress:
                    progress()
                if "\n" in piece and tableread.degenerate("".join(text)):
                    return {"choices": [{"finish_reason": "degenerate", "message": {"content": "".join(text)}}]}
            finish = ch.get("finish_reason") or finish
    if finish is None:
        raise ReadError("the engine's stream ended before the reading was complete")
    return {"choices": [{"finish_reason": finish, "message": {"content": "".join(text)}}]}


def post_chat(url, body, stop, timeout=HTTP_TIMEOUT, progress=None):
    """POST the (streamed) request to the engine's chat endpoint and return the reply. The call runs in a helper
    thread while this one looks at `stop()` every 0.1 s: when it turns true the socket is shut down, which ends the
    request at once (the engine sees the client go away) and raises Aborted. `progress()` is called for every piece
    of the answer."""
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
                box["reply"] = _read_stream(r, progress)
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


def erase_slot(url, slot):
    """Empty a slot, so a finished table does not go on occupying the shared window. A failure costs nothing but
    room, so it is ignored."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=ERASE_LIMIT)
    try:
        conn.request("POST", f"/slots/{int(slot)}?action=erase", "{}", {"Content-Type": "application/json"})
        conn.getresponse().read()
    except (OSError, http.client.HTTPException):
        pass
    finally:
        conn.close()


class Flight:
    """One table request under way."""
    def __init__(self, pid, job, slot):
        self.pid, self.job, self.slot = pid, job, slot
        self.tokens = table_tokens(job)
        self.expect = tableread.estimate_tokens(job["words"]) if job["words"] else tableread.MAX_TOKENS
        self.got = 0                 # pieces of the answer so far, about one token each
        self.started = time.monotonic()
        self.cut = threading.Event()
        self.done = False            # the request has ended; only its slot is still being emptied
        self.company = False         # another table was being read at some time during this one

    def piece(self):
        self.got += 1

    def along(self):
        """How far along it is, for choosing the one that goes on: share of the expected answer, then age."""
        return self.got / self.expect, -self.started


class TableQueue:
    def __init__(self, *, library, store, gate, engine_url, engine_state, identity, forget=None, idle=IDLE,
                 retry_pause=RETRY_PAUSE, post=None, hold_off=None, applied=None, open_paper=None, slots=None,
                 room=None, pressure=memory_pressure, skip=None, preparing=None, hold=None, at_work=None):
        """`library`: library.Library (ready papers, their files, mark_tables). `store`: tableread.Store. `gate`:
        the question lock. `engine_url()`: where the engine is. `engine_state()` -> (ok, why): whether the reading
        model is loaded with pictures on and no switch is under way, and if not, why in plain words. `identity()`:
        what the READING model's files are (see tableread.reader_version), None when they cannot be read; it
        names no launch, so it is known while another model is loaded. `slots()`: how many slots beside the chat's
        the loaded model has for tables (engine.ModelManager.table_slots); 0: one table at a time, on whatever slot
        the engine picks. `room()`: the tokens of the shared window free beside a full chat (None: no limit known).
        `pressure()`: memory_pressure; from PRESSURE_SHORT on, one table at a time. `forget()`: called before a table is sent to an
        engine with `slots()` 0, to say the slot no longer holds the paper (papercache.PaperCache.forget).
        `post(body, stop, progress)` replaces the engine call (tests). `hold_off()`: true while something that outranks table reading (a warm-up)
        is pending or running; no table is started then. `applied(pid)`: called, without waiting, when the paper's
        readings were just applied, so its text is no longer the one the model has read. `open_paper()`: the id of the
        paper the reader has open (None when unknown); its unread tables are chosen before the others, table by table.
        `skip(pid)`: true for a paper whose tables need no reading (prepare.py: a Claude pack settled them all).
        `hold(pid)`: true for a paper to leave alone for now (prepare.py: Claude is preparing it, tables included).
        `preparing()`: true while the offline writer holds the question lock. `at_work()`: true while it has a paper to
        write; then no second table is started, and it lets one start between two of its requests (`turn`)."""
        self.lib, self.store, self.gate = library, store, gate
        self._url, self._engine_state, self._identity, self._forget = engine_url, engine_state, identity, forget
        self._hold_off, self._applied, self._open_paper = hold_off, applied, open_paper
        self._skip, self._preparing, self._hold = skip, preparing, hold
        self._at_work = at_work
        self._next = self._reached = False    # whether the last look found a table it would start, the lock being free
        self.idle, self.retry_pause = idle, retry_pause
        self._slots, self._room, self._pressure = slots or (lambda: 0), room or (lambda: None), pressure
        self._post = post or (lambda body, stop, progress: post_chat(self._url(), body, stop, progress=progress))
        self._cond = threading.Condition()
        self._last_activity = float("-inf")   # when a question or a switch last asked the queue to give way
        self._flights = {}                    # (paper, block) -> Flight
        self._alone = False                   # a read failed beside others: one at a time until one succeeds
        self._yielding = 0                    # callers waiting for cut requests to end: no table is started meanwhile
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
        """End the worker: requests in flight are cut off (they come back as aborts), so this returns quickly."""
        self._stop.set()
        self._wake.set()
        with self._child_lock:
            if self._child is not None and self._child.poll() is None:
                self._child.terminate()   # the worker's own loop notices the stop and kills it if it does not end
        t, self._thread = self._thread, None
        if t is not None:
            t.join(30)
        self._next = False
        self.yield_all()

    # ---- giving way ----------------------------------------------------------------
    def note_activity(self):
        """A question just ended: the quiet time counts from now."""
        with self._cond:
            self._last_activity = time.monotonic()

    def yield_now(self, timeout=YIELD_WAIT):
        """Called before a question or a warm-up takes the question lock: every table in flight but the one furthest
        along is cut off and none is started for `idle` seconds. Returns once the cut requests have ended (False if
        they have not after `timeout`). With `slots()` 0 the one table is cut as well: it has the chat's slot."""
        keep = 1 if self._slots() else 0
        with self._cond:
            self._last_activity = time.monotonic()
            going = sorted((f for f in self._flights.values() if not f.cut.is_set() and not f.done), key=Flight.along, reverse=True)
            return self._cut(going[keep:], timeout)

    def yield_all(self, paper=None, timeout=YIELD_WAIT):
        """Cut off every table in flight (of one paper only, when given) and wait until the requests have ended: a
        model switch, a paper delete and the app stopping."""
        with self._cond:
            self._last_activity = time.monotonic()
            return self._cut([f for f in self._flights.values() if paper is None or f.pid == paper], timeout)

    def _cut(self, flights, timeout):
        """The caller holds `_cond`."""
        for f in flights:
            f.cut.set()
        end = time.monotonic() + timeout
        self._yielding += 1
        try:
            while True:
                left = [f for f in self._flights.values() if f.cut.is_set()]
                if not left or time.monotonic() >= end:
                    return not left
                self._cond.wait(max(0.01, end - time.monotonic()))
        finally:
            self._yielding -= 1
            if flights:   # the quiet time counts from when they had ended
                self._last_activity = time.monotonic()

    def _held_why(self):
        """Who has the question lock: an answer, unless the offline writer says it does."""
        if self._preparing is not None and self._preparing():
            return "waiting while a paper is being prepared"
        return "an answer is being written"

    def holds_chat_slot(self):
        """Whether a table is being read on the slot the chat uses: only when the model has no slots for tables."""
        with self._cond:
            return bool(self._flights) and not self._slots()

    def turn(self, picture):
        """Asked by the offline writer before it takes the question lock for its next request: true while it should
        wait. With no table in flight, while there is one to start; with one, only for a request with a picture while
        the table's own is not yet taken in; with more (started before the writer was), until one is left. Never with
        an engine whose slots are not known: there a table takes the chat's slot, and the writer goes first."""
        if not self._slots():
            return False
        with self._cond:
            going = [f for f in self._flights.values() if not f.done]
            if not going:
                return self._next
            return len(going) > 1 or picture and not going[0].got

    def yield_if_reading(self, timeout=YIELD_WAIT):
        """`yield_now` for a caller that is not a question (the warm-up): cuts tables in flight, but when there is
        none, starts no quiet time, so the tables are not held back for nothing."""
        with self._cond:
            if not self._flights:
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
        if self._hold is not None and self._hold(pid):
            return {**out, "state": "waiting", "why": HELD_WHY}
        if any(f.pid == pid for f in list(self._flights.values())) or self._working == pid and not self._why:
            return {**out, "state": "reading", "why": ""}
        why = self._why or (f"waiting for the tables of an earlier paper" if self._working else "waiting to start")
        return {**out, "state": "waiting", "why": why}

    # ---- the worker ---------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            worked, self._reached = False, False
            try:
                worked = self._step()
                self._next = self._reached
            except Exception as e:   # whatever happens, the queue keeps going and no question is ever failed by it
                self._next = False
                self._why = "the table reader hit an error; trying again"
                print(f"[tables] {one_line(e)}", file=sys.stderr, flush=True)
            if not worked:
                if not self._flights:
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
            self._next = False   # listing takes a while: the offline writer does not wait on it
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
        """One look at the whole library; starts at most one table. True when it did something (look again at once)."""
        ident = self._identity()
        version = tableread.reader_version(ident) if ident is not None else None
        self._version = version
        papers = self._papers()
        for gone in set(self._plans) - {m["id"] for m in papers}:
            self._plans.pop(gone, None)
        todo, open_todo = None, None
        open_id = self._open_paper() if self._open_paper is not None else None
        # Taken before the pending tables are looked up: a flight stores its record and only then leaves, so a table
        # is either still listed here or no longer pending.
        with self._cond:
            flying = set(self._flights)
        if flying:   # a pack that settled a paper's tables arrived, or Claude began on it, while they were being read
            left = {pid for pid, _ in flying if (self._skip is not None and self._skip(pid))
                    or (self._hold is not None and self._hold(pid))}
            with self._cond:
                for f in self._flights.values():
                    if f.pid in left:
                        f.cut.set()
        for m in papers:
            if self._skip is not None and self._skip(m["id"]):
                continue
            jobs = self._jobs(m)   # also of a held paper: its card shows how many it has
            if not jobs or version is None or (self._hold is not None and self._hold(m["id"])):
                continue
            if self._share(m, jobs, version):
                return True   # records were stored; look again
            pending = set(self.store.pending(m["id"], [j["block"] for j in jobs], version, {j["block"]: j["hash"] for j in jobs}))
            if pending and m.get("tables_version") == version:
                # a reading went stale (the paper was parsed again): readings apply all together or not at all
                self._mark_between_answers(m["id"], None)
            if not pending:
                if m.get("tables_version") != version:   # the last record is in, or a new reader
                    self._mark_between_answers(m["id"], version)
                continue
            first = next((j for j in jobs if j["block"] in pending and not j.get("shares")   # a shared table waits for its first
                          and (m["id"], j["block"]) not in flying), None)
            if todo is None and first:
                todo = (m, first)
            if first and m["id"] == open_id:
                open_todo = (m, first)
        # chosen per table, so a paper opened mid-way gets the next table; a deleted or unknown id is never in `papers`
        todo = open_todo or todo
        if todo is None:
            if not flying:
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
        self._reached = True
        return self._start(*todo, version, now)

    def _mark_between_answers(self, pid, version):
        """Marking changes the paper's text, and an answer reads it more than once: only while none is being written
        (a table beside an answer may be the paper's last). Refused, it is tried again at the next look."""
        if not self.gate.acquire(blocking=False):
            return
        try:
            with self._mutex:
                self._mark(pid, version)
        finally:
            self.gate.release()

    def _may_add(self, job):
        """Whether one more table may go beside those in flight. The first always may."""
        with self._cond:
            flights = list(self._flights.values())
        if not flights:
            return True
        if self._at_work is not None and self._at_work() and any(not f.done for f in flights):
            return False   # beside the offline writer, as beside a chat: one
        # One picture at a time is taken in: while the engine encodes one it serves nothing else, not even a question,
        # and cutting the request does not stop it, so pictures sent together make a question wait for all of them.
        if any(not f.got and not f.done for f in flights):
            return False
        if self._alone or len(flights) >= self._slots() or self._pressure() >= PRESSURE_SHORT:
            return False
        # The window arithmetic. The chat's slot may fill up to its own limit (40,960 of 65,536 tokens for the 9B),
        # so the tables together, each at its worst (table_tokens: at most about 5,100 for a 4 Mpx picture, 600 of
        # text and a 4,096 answer), must fit the rest (24,576): two of the largest, or the usual four of about 2,700.
        room = self._room()
        return room is None or sum(f.tokens for f in flights) + table_tokens(job) <= room

    def _start(self, m, job, version, decided):
        pid = m["id"]
        if not tableread.fits(job["words"]):   # it would run into the token ceiling after minutes of the engine's time
            self._working = pid
            self._keep(m, job, version, "too_large")
            self._why = ""
            return True
        if not self._may_add(job):
            return False
        if self.gate.locked():   # before the picture: it would only be thrown away
            self._why = self._held_why()
            return False
        self._working = pid
        try:
            png = self._render(self.lib.pdf_path(pid), job)
        except Aborted:
            return False   # the queue is stopping
        except Exception as e:
            print(f"[tables] {pid}/{job['block']}: could not make the picture: {one_line(e)}", file=sys.stderr, flush=True)
            self._keep(m, job, version, "render_failed")
            self._why = ""
            return True
        # The question lock is only looked at, never kept: holding it for an instant means no answer, warm-up or
        # switch is under way at the moment the table joins the ones a later yield cuts.
        if not self.gate.acquire(blocking=False):
            self._why = self._held_why()
            return False
        try:
            ok, why = self._engine_state()   # again: a switch may have begun while the picture was made
            with self._cond:
                if self._stop.is_set() or self._yielding or self._last_activity >= decided:   # a question came meanwhile
                    self._why = "waiting until questions have paused"
                    return False
                if not ok:
                    self._why = why
                    return False
                n = self._slots()
                used = {f.slot for f in self._flights.values()}
                slot = next((i for i in range(1, n + 1) if i not in used), None)
                if n and slot is None:
                    return False
                if slot is None and self._forget:
                    self._forget()   # the chat's own slot is about to hold a picture, not the paper
                others = [f for f in self._flights.values() if not f.done]
                flight = self._flights[pid, job["block"]] = Flight(pid, job, slot)
                if others:
                    for f in [flight, *others]:
                        f.company = True
                self._why = ""
            threading.Thread(target=self._fly, args=(flight, m, version, png), daemon=True, name="table-read").start()
        finally:
            self.gate.release()
        return True

    def _fly(self, flight, m, version, png):
        job = flight.job
        def piece():
            flight.piece()
            if flight.got == 1:   # its picture is in: the next one may be sent
                self._wake.set()

        stop = lambda: self._stop.is_set() or flight.cut.is_set()   # noqa: E731
        post = lambda body: self._post(body if flight.slot is None else {**body, "id_slot": flight.slot}, stop, piece)   # noqa: E731
        try:
            try:
                try:
                    rec = tableread.read_one(job, png, post)
                finally:
                    with self._cond:
                        flight.done = True
            except Aborted:
                return   # not a failure and not counted: the table stays in line
            except Exception as e:
                if not flight.cut.is_set():
                    self._failed(m, job, version, e, flight.company)
                return
            if flight.cut.is_set() and rec["status"] == "kept":
                return   # an answer that ended while being cut off (the engine may be going away) says nothing of the table
            self._store(m, job, version, rec)
            self._problem, self._alone = "", False
        except Exception as e:   # storing it failed: it is read again after a pause
            self._pause_until = time.monotonic() + self.retry_pause
            print(f"[tables] {flight.pid}/{job['block']}: {one_line(e)}", file=sys.stderr, flush=True)
        finally:
            # Emptying a cut request's slot can take seconds (the engine finishes encoding the picture first), so
            # nobody waits for that; a finished one is emptied while its flight still holds the slot.
            erase = flight.slot is not None and not self._stop.is_set()
            cut = flight.cut.is_set()
            if erase and not cut:
                erase_slot(self._url(), flight.slot)
            with self._cond:
                del self._flights[flight.pid, job["block"]]
                self._cond.notify_all()
            if erase and cut:
                erase_slot(self._url(), flight.slot)
            self._wake.set()

    def _failed(self, m, job, version, error, company=False):
        if company:   # one bad table can end every request on the server: it is found by reading one at a time
            print(f"[tables] {m['id']}/{job['block']}: reading failed beside others, not counted: {one_line(error)}",
                  file=sys.stderr, flush=True)
            self._alone = True
            self._problem = "the picture reader failed; trying again"
            self._pause_until = time.monotonic() + self.retry_pause
            return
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
        """Keep a record, unless the paper was deleted (or replaced) while its table was being read."""
        pid = m["id"]
        if self._skip is not None and self._skip(pid):   # settled by a pack meanwhile: its tables are the ones used
            return
        with self._mutex:
            cur = self.lib.get(pid)
            if cur is None or cur.get("sha256") != m.get("sha256") or cur.get("state") != "ready":
                return
            if not self._put(pid, version, rec, job["hash"]):
                return
            self._failures.pop((pid, job["block"]), None)
            plan = self._plans.get(pid)
            if plan and plan["jobs"] is not None:
                self._share_records(pid, plan["jobs"], version)

    def _put(self, pid, version, rec, jobhash):
        """Store a record under the block its reading was made for, which a new parse may have moved; False when no
        block reads like that any more."""
        with self.lib._lock:
            block = self.lib.block_with_hash(pid, jobhash.split(":")[0], rec["block"])
            if block is None:
                return False
            self.store.put(pid, version, {**rec, "block": block, "jobhash": jobhash})
        return True

    def _mark(self, pid, version):
        cur = self.lib.get(pid)
        if cur is not None and cur.get("tables_version") == version:
            return   # already said: two tables of a paper can finish at once, and it is applied once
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
                stored = self._put(pid, version, rec, j["hash"]) or stored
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
