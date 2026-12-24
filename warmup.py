"""Warm-up: when a paper is opened (or the model switched), the model reads the paper's fixed prompt in the background,
so the first question does not have to. What it does for the loaded model and the open paper is `run` (tutor.warm_paper):
nothing if the engine already holds the paper, a restore if a saved state exists, else one read of the same prompt a
question would send, with a one-token answer, and a save.

One worker thread. It takes the app's question lock (`gate`) without waiting, so it never overlaps a question or a
switch, and it gives way to them the way the table queue does: a question, a switch or a delete calls `yield_now()`
before it takes the lock, and the read in flight is cut off at once (the socket is shut; see tablequeue.post_chat).
Chat beats warm-up, and warm-up beats table reading: opening a paper cuts the table reads in progress (all but the one
furthest along, which has a slot of its own and goes on beside it, as beside an answer), and the table queue asks
`blocking()` and starts none while a warm-up is pending or running.

Only the most recently opened paper is remembered; a newer one replaces an older pending or running warm-up. A warm-up
that was cut is not retried until the next trigger, with one exception: after a cut by a question, a switch or a delete
it is armed again, to start when the app has been quiet for `idle` seconds (what the table queue waits too). Each such
arming needs a real cut and then the quiet time, so it cannot repeat by itself. A warm-up that finds the engine holding
the paper then does nothing, so this costs nothing after a question about the same paper. A failure is logged and
dropped: the next question simply takes the normal path.

Nothing here loads or switches a model, and nothing it says to the page carries the engine's words. Standard library only.
"""
import sys
import threading
import time

from tablequeue import Aborted, one_line

IDLE = 10.0   # seconds without a question before a cut warm-up starts again
POLL = 0.5    # seconds between looks when there is nothing to do
YIELD_WAIT = 10.0   # the longest a question waits for the warm-up to let go of the lock


class WarmUp:
    def __init__(self, *, gate, run, cut_tables=None, idle=IDLE, token=None):
        """`gate`: the question lock. `run(paper, stop, reading)` does the work under the lock and returns True when the
        engine holds the paper afterwards, False when there was nothing to do (no model, no saved states, unknown
        paper); it raises Aborted when `stop()` turned true and calls `reading()` just before the long read. `cut_tables()`
        makes the table queue let go of the lock (tablequeue.TableQueue.yield_now). `token()` says which model state
        is loaded (None when none): "ready" is only reported while it is the one the paper was read into."""
        self.gate, self._run_job, self._cut_tables, self.idle = gate, run, cut_tables, idle
        self._token = token or (lambda: None)
        self._cond = threading.Condition()
        self._open = None          # the paper most recently opened (a ready paper's id)
        self._pending = None       # the paper to warm, if any
        self._gen = 0              # counts requests, so one that arrives while a warm-up runs is not forgotten
        self._after_quiet = False  # the pending warm-up was cut: it waits for `idle` seconds without a question
        self._running = None       # the paper being warmed right now (the lock is held)
        self._reading = False      # ... and it has begun the long read
        self._result = None        # (paper, token of the loaded model) after a finished warm-up
        self._cut_at = float("-inf")        # when a question, a switch or a delete last asked it to give way
        self._last_activity = float("-inf")  # ... or when a question last ended: the quiet time counts from the later
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None

    # ---- lifecycle ---------------------------------------------------------------
    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="warm-up", daemon=True)
        self._thread.start()

    def stop(self):
        """End the worker; a read in flight is cut off, so this returns quickly."""
        self._stop.set()
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(30)

    # ---- triggers --------------------------------------------------------------------
    def request(self, paper):
        """The reader opened this paper (or a model finished loading while it is open): warm it. Never blocks."""
        with self._cond:
            self._open = paper
            self._ask(paper)

    def reread(self, paper):
        """The paper's text changed under the model (its table readings were applied): warm it again if it is the
        open one. Called from the table queue's worker, so it must not wait for anything."""
        with self._cond:
            if paper == self._open:
                self._ask(paper)

    def _ask(self, paper):
        self._gen += 1
        self._pending, self._after_quiet = paper, False
        self._result = None   # whatever it said before is about an older read; a skipped one must not leave "ready"
        self._wake.set()

    def note_activity(self):
        """A question just ended: the quiet time counts from now."""
        with self._cond:
            self._last_activity = time.monotonic()

    def yield_now(self, timeout=YIELD_WAIT):
        """Called before taking the question lock (a question, a switch, a delete): a warm-up in flight is cut off.
        Returns once the warm-up no longer holds the lock (False if it still does after `timeout`)."""
        end = time.monotonic() + timeout
        with self._cond:
            self._cut_at = self._last_activity = time.monotonic()
            while self._running is not None and time.monotonic() < end:
                self._cond.wait(max(0.01, end - time.monotonic()))
            return self._running is None

    # ---- what the table queue and the page ask ----------------------------------------------
    def blocking(self):
        """Whether a warm-up is pending or running: the table queue starts no read meanwhile."""
        return self._pending is not None or self._running is not None

    def state(self):
        """{"paper", "state"} for the open paper: "reading" while the model reads it, "waiting" while a warm-up is
        pending or has not begun reading, "ready" after one that finished while the same model is still loaded, else
        "none"."""
        with self._cond:
            paper = self._open
            if paper is not None and self._running == paper and self._reading:
                st = "reading"
            elif paper is not None and (self._pending == paper or self._running == paper):
                st = "waiting"
            elif paper is not None and self._result == (paper, self._token()):
                st = "ready"
            else:
                st = "none"
            return {"paper": paper, "state": st}

    # ---- the worker ------------------------------------------------------------------------
    def _loop(self):
        while not self._stop.is_set():
            try:
                went = self._attempt()
            except Exception as e:   # whatever happens, the worker keeps going and no question is ever failed by it
                print(f"[warm-up] {one_line(e)}", file=sys.stderr, flush=True)
                went = False
            if not went:
                self._wake.wait(POLL)
                self._wake.clear()

    def _attempt(self):
        """Look once; warm the pending paper if it may start now. True when a warm-up ran (look again at once)."""
        with self._cond:
            paper, gen = self._pending, self._gen
            if paper is None:
                return False
            decided = time.monotonic()
            if self._after_quiet and decided - self._last_activity < self.idle:
                return False
        if self._cut_tables is not None:
            self._cut_tables()   # the reader opening a paper is intent: the tables in flight give way
        if not self.gate.acquire(blocking=False):
            return False   # a question or a switch has it; tried again at the next look
        with self._cond:
            if self._cut_at >= decided or self._pending != paper:   # a question came meanwhile
                self.gate.release()
                return False
            self._running, self._reading = paper, False
        stop = lambda: self._stop.is_set() or self._cut_at >= decided or self._pending != paper   # noqa: E731
        outcome, token = "skipped", self._token()
        try:
            if self._run_job(paper, stop, self._began):
                outcome = "ready"
        except Aborted:
            outcome = "cut"
        except Exception as e:
            outcome = "failed"
            print(f"[warm-up] {paper}: {one_line(e)}", file=sys.stderr, flush=True)
        finally:
            self.gate.release()   # before the waiter is told, or its non-blocking take would still find it held
            with self._cond:
                self._running, self._reading = None, False
                if self._pending == paper:
                    if outcome == "cut" and not self._stop.is_set():
                        self._after_quiet = True   # armed once more, for when questions have paused
                    elif self._gen == gen:
                        self._pending = None
                    else:
                        self._after_quiet = False   # asked again while it ran: the new request starts at once
                if outcome == "ready" and self._open == paper and self._gen == gen:
                    self._result = (paper, token)
                self._cond.notify_all()
        return True

    def _began(self):
        with self._cond:
            self._reading = True
