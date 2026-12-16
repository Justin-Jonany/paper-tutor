"""Saved processed papers: llama-server can write what it computed for a prompt to a file and read it back
(`--slot-save-path DIR`, `POST /slots/0?action=save|restore`). After a model switch or a paper change the model would
otherwise read the paper's whole fixed prompt again (tens of seconds); with the file it starts from where it was saved.

One file per (model, fixed prompt). Its name is a hash of everything that makes the state valid and nothing else, so no
request text, title or path part ever reaches a file name: the loaded model's files (path, size, mtime), the flags it
runs with (context size, template, draft, pictures), the program's build when it reports one, the tool definitions and
the exact fixed prompt text. A change to any of them is simply another key; the old file stays until the size cap
removes it (least recently used first). The cache never fails an answer: every problem is recorded in the `paper_cache`
dict that goes with the answer, and the model reads the prompt itself.

Everything here runs while the app's question lock is held (see tutor.chat_turn), so a save or restore never overlaps a
generation on the slot. Standard library only.
"""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

NAME = re.compile(r"^[0-9a-f]{64}\.bin$")   # the only files this module creates, reads or removes


class SlotError(Exception):
    """A slot call that did not work; the message says why in one line."""


class Use:
    """What the cache did for one question; `info` is what the page and the stored answer carry."""
    def __init__(self, key=None, start=None):
        self.key, self.start, self.notes = key, start, []
        self.info = {"used": False, "restored": False, "saved": False, "seconds": None, "tokens_reused": None, "reason": ""}

    def note(self, text):
        self.notes.append(text)
        self.info["reason"] = "; ".join(self.notes)


def off(reason):
    """The `paper_cache` of an answer when the cache is not in use at all."""
    u = Use()
    u.note(reason)
    return u


class PaperCache:
    def __init__(self, folder, cap_bytes, identity, post, extra=""):
        """`identity()` is the model manager's state_identity (None: nothing to key on); `post(path, payload)` sends
        a JSON POST to the engine and raises SlotError; `extra` is text that also decides validity (the tool
        definitions the engine renders into the prompt)."""
        self.folder, self.cap, self._identity, self._post, self._extra = Path(folder), cap_bytes, identity, post, extra
        self._lock = threading.Lock()
        self._held = None        # (start, key) of the fixed prompt the slot holds since the engine's last start
        self._unsaveable = {}    # key -> why a save failed, so a full disk is not tried again on every answer
        self.last_problem = ""   # the last failure of either call, for the model list

    # -- keys and files ---------------------------------------------------------
    def key(self, ident, prompt):
        state = {k: v for k, v in ident.items() if k != "start" and v is not None}   # no build string: left out, not "None"
        text = json.dumps({"v": 1, "state": state, "tools": self._extra, "prompt": prompt}, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def _file(self, key):
        return self.folder / f"{key}.bin"

    def _files(self):
        try:
            return [p for p in self.folder.iterdir() if NAME.match(p.name)]
        except OSError:
            return []

    def status(self):
        sizes = []
        for p in self._files():
            try:
                sizes.append(p.stat().st_size)
            except OSError:
                pass
        return {"enabled": True, "reason": "", "cap_bytes": self.cap, "files": len(sizes), "bytes": sum(sizes),
                "problem": self.last_problem}

    def _evict(self, keep):
        """Remove the least recently used files until the folder fits the cap; `keep` is the one just written.
        Returns False when `keep` alone is over the cap (and removes it)."""
        entries = []
        for p in self._files():
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime_ns, p.name, p, st.st_size))
        total = sum(e[3] for e in entries)
        for _, _, p, size in sorted(entries):
            if total <= self.cap:
                break
            if p == keep:
                continue
            p.unlink(missing_ok=True)
            total -= size
        if total > self.cap:
            keep.unlink(missing_ok=True)
            return False
        return True

    # -- one question -----------------------------------------------------------
    def before(self, prompt):
        """Restore the saved state for `prompt` when the slot does not hold it already. Returns a Use."""
        ident = self._identity()
        if ident is None:
            return off("off: no model state to key on")
        use = Use(self.key(ident, prompt), ident["start"])
        with self._lock:
            held, self._held = self._held, (use.start, use.key)   # the request that follows puts this prompt in the slot
        if held == (use.start, use.key):
            use.note("the engine already holds this paper")
            return use
        f = self._file(use.key)
        if not f.is_file():
            use.note("no saved state for this model and paper yet")
            return use
        t0 = time.monotonic()
        try:
            self._post("/slots/0?action=restore", {"filename": f.name})
        except SlotError as e:
            f.unlink(missing_ok=True)   # damaged or unreadable: the next answer saves a good one
            self.last_problem = f"restoring a saved paper state failed: {e}"
            use.note(f"restoring the saved state failed ({e}); it was deleted and the paper is read again")
            return use
        use.info.update(restored=True, seconds=round(time.monotonic() - t0, 3))
        try:
            os.utime(f)   # now the most recently used
        except OSError:
            pass
        use.note("restored from the saved state")
        return use

    def after(self, use, cache_n, finished):
        """Record how many leading tokens the engine reused from what it held (`cache_n`, None when it did not
        say) and, if the answer `finished`, save the state when this (model, prompt) has none. Never raises."""
        if use.key is None:
            return
        use.info["tokens_reused"] = cache_n
        if use.info["restored"]:
            use.info["used"] = bool(cache_n)
            if cache_n is None:
                use.note("the engine did not say how much of it it reused")
            elif not cache_n:
                use.note("but the engine reused none of it")
        if not finished:
            return   # a stopped or cut answer: the slot is fine, but it is not worth holding the lock longer
        ident = self._identity()
        if ident is None or ident["start"] != use.start:
            return   # the engine was restarted since the question began: the slot no longer holds the prompt
        f = self._file(use.key)
        if f.is_file():
            return
        with self._lock:
            earlier = self._unsaveable.get(use.key)
        if earlier:
            use.note(f"not saved: an earlier save failed ({earlier})")
            return
        t0 = time.monotonic()
        try:
            self._post("/slots/0?action=save", {"filename": f.name})
        except SlotError as e:
            f.unlink(missing_ok=True)   # a half-written file would only fail to restore later
            self._give_up(use, f"saving the state failed: {e}")
            return
        seconds = round(time.monotonic() - t0, 3)
        if not self._evict(f):
            self._give_up(use, "the saved state is larger than the whole size cap, so it was removed")
            return
        use.info.update(saved=True, seconds=seconds if use.info["seconds"] is None else use.info["seconds"])
        use.note(f"saved after this answer ({seconds} s)")

    def _give_up(self, use, reason):
        with self._lock:
            self._unsaveable[use.key] = reason
        self.last_problem = reason
        use.note(reason)
