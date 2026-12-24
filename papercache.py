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
import sys
import threading
import time
from pathlib import Path

NAME = re.compile(r"^[0-9a-f]{64}\.bin$")   # the only files this module creates, reads or removes


REUSE_MIN = 0.5   # a restored state counts as useful when the engine reused at least this share of the fixed prompt


class SlotError(Exception):
    """A slot call that did not work; the message says why in one line. `status` is the engine's HTTP status when it
    answered at all (400: it says the file itself is bad), None for a transport error or a timeout."""
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class Use:
    """What the cache did for one question; `info` is what the page and the stored answer carry."""
    def __init__(self, key=None, start=None, fixed_tokens=None, paper=None):
        self.key, self.start, self.fixed_tokens, self.notes = key, start, fixed_tokens, []
        self.paper = paper   # the paper's id, noted beside a saved file so deleting the paper finds it
        self.held = False   # `before` found the engine already holding this prompt: nothing to restore or read
        self.info = {"used": False, "restored": False, "saved": False, "seconds": None, "tokens_reused": None, "reason": ""}

    def note(self, text):
        self.notes.append(text)
        self.info["reason"] = "; ".join(self.notes)


def off(reason):
    """The `paper_cache` of an answer when the cache is not in use at all."""
    u = Use()
    u.note(reason)
    return u


def _side(f):
    return f.with_suffix(".json")


def delete_paper(folder, paper):
    """Remove the saved states noted as this paper's. A state from before the note was written stays until the size
    cap removes it. A file that cannot be removed is logged, never raised."""
    try:
        sides = list(Path(folder).glob("*.json"))
    except OSError:
        return
    for side in sides:
        state = side.with_suffix(".bin")
        if not NAME.match(state.name):
            continue
        try:
            if json.loads(side.read_text(encoding="utf-8")).get("paper") != paper:
                continue
            state.unlink(missing_ok=True)
            side.unlink(missing_ok=True)
        except (OSError, ValueError, AttributeError) as e:
            print(f"[papercache] could not remove a saved paper state: {e}", file=sys.stderr, flush=True)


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
    def key(self, ident, prompt, tools=None):
        state = {k: v for k, v in ident.items() if k != "start" and v is not None}   # no build string: left out, not "None"
        text = json.dumps({"v": 1, "state": state, "tools": self._extra if tools is None else tools, "prompt": prompt}, sort_keys=True)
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

    def _remove(self, p):
        """Delete a file; housekeeping must never fail an answer, so an OSError is logged and recorded. True when
        the file is gone."""
        try:
            p.unlink(missing_ok=True)
            _side(p).unlink(missing_ok=True)
            return True
        except OSError as e:
            self.last_problem = f"could not remove a saved paper state: {e}"
            print(f"[papercache] {self.last_problem}", file=sys.stderr, flush=True)
            return False

    def _evict(self, keep):
        """Remove the least recently used files until the folder fits the cap; `keep` is the one just written and is
        never the one trimmed to make room. Returns False when `keep` alone is over the cap (it is removed, and the
        others stay: removing them could not make it fit). A cap of 0 therefore keeps nothing."""
        entries = []
        for p in self._files():
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime_ns, p.name, p, st.st_size))
        total = sum(e[3] for e in entries)
        own = next((e[3] for e in entries if e[2] == keep), 0)
        if own > self.cap:
            self._remove(keep)
            return False
        for _, _, p, size in sorted(entries):
            if total <= self.cap:
                break
            if p == keep:
                continue
            if self._remove(p):
                total -= size
        return True

    def forget(self):
        """The slot no longer holds any paper prompt (something else, such as a table picture, was sent to it), so
        the next `before` restores the saved state instead of trusting the engine's memory. Needs no more than
        this: `after` only saves for the key its own `before` made, and `before` sets `_held` again."""
        with self._lock:
            self._held = None

    # -- one question -----------------------------------------------------------
    def before(self, prompt, fixed_tokens=None, paper=None, tools=None):
        """Restore the saved state for `prompt` when the slot does not hold it already. `fixed_tokens` is the
        prompt's size in tokens, what `after` judges the reuse against; `tools` stands for `extra` when this prompt
        goes with other tool definitions than the usual ones. Returns a Use."""
        ident = self._identity()
        if ident is None:
            return off("off: no model state to key on")
        use = Use(self.key(ident, prompt, tools), ident["start"], fixed_tokens, paper)
        with self._lock:
            held, self._held = self._held, (use.start, use.key)   # the request that follows puts this prompt in the slot
        if held == (use.start, use.key):
            use.held = True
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
            self.last_problem = f"restoring a saved paper state failed: {e}"
            if e.status == 400:   # the engine says the file itself is bad: the next answer saves a good one
                self._remove(f)
                use.note(f"restoring the saved state failed ({e}); it was deleted and the paper is read again")
            else:   # a timeout, a dropped connection or a server error says nothing about the file
                use.note(f"restoring the saved state failed ({e}); the file was kept and the paper is read again")
            return use
        use.info.update(restored=True, seconds=round(time.monotonic() - t0, 3))
        use.note("restored from the saved state")
        return use

    def _useful(self, use, cache_n):
        """Whether the engine reused enough of the prompt for the restored file to be worth keeping as it is. An
        engine that did not report a count gets the benefit of the doubt."""
        if cache_n is None:
            return True
        if use.fixed_tokens:
            return cache_n >= REUSE_MIN * use.fixed_tokens
        return bool(cache_n)

    def after(self, use, cache_n, finished, images=False):
        """Record how many leading tokens the engine reused from what it held (`cache_n`, None when it did not
        say) and, if the answer `finished`, save the state when this (model, prompt) has none, or has one that a
        restore showed to be useless. Not while the request carried a picture (`images`): whether a slot that holds
        image tokens restores soundly is not known, so the state is saved after an answer without one. Never raises."""
        if use.key is None:
            return
        f = self._file(use.key)
        use.info["tokens_reused"] = cache_n
        stale = False
        if use.info["restored"]:
            use.info["used"] = bool(cache_n)
            if cache_n is None:
                use.note("the engine did not say how much of it it reused")
            elif self._useful(use, cache_n):
                try:
                    os.utime(f)   # now the most recently used: only a restore that helped counts as a use
                except OSError:
                    pass
            else:
                stale = True
                use.note("but the engine reused little of it, so the file is stale" if cache_n else
                         "but the engine reused none of it, so the file is stale")
        if not finished:
            return   # a stopped or cut answer: the slot is fine, but it is not worth holding the lock longer
        ident = self._identity()
        if ident is None or ident["start"] != use.start:
            return   # the engine was restarted since the question began: the slot no longer holds the prompt
        if f.is_file() and not stale:
            return
        if images:
            use.note("not saved after this answer: its question carried a picture; the next one without a picture saves it")
            return
        with self._lock:
            earlier = self._unsaveable.get(use.key)
        if earlier:
            use.note(f"not saved: an earlier save failed ({earlier})")
            return
        if use.paper is not None:
            try:   # before the save: a state must never be on disk without the note that lets a delete find it
                fd = os.open(_side(f), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    json.dump({"paper": use.paper}, out)
            except OSError as e:
                self._give_up(use, f"saving the state failed: its note could not be written: {e}")
                return
        t0 = time.monotonic()
        try:
            self._post("/slots/0?action=save", {"filename": f.name})
        except SlotError as e:
            self._remove(f)   # a half-written file would only fail to restore later
            self._give_up(use, f"saving the state failed: {e}")
            return
        try:
            os.chmod(f, 0o600)   # llama-server writes it with the umask's mode; nobody else has a reason to read it
        except OSError:
            pass
        seconds = round(time.monotonic() - t0, 3)
        if not self._evict(f):
            self._give_up(use, "the saved state is larger than the whole size cap, so it was removed")
            return
        use.info.update(saved=True, seconds=seconds if use.info["seconds"] is None else use.info["seconds"])
        use.note(f"saved again after this answer ({seconds} s)" if stale else f"saved after this answer ({seconds} s)")

    def _give_up(self, use, reason):
        with self._lock:
            self._unsaveable[use.key] = reason
        self.last_problem = reason
        use.note(reason)
