"""The model manager: the app owns the one `llama-server` it launched and can swap the model it serves.

`REGISTRY` is plain data, one dict per known local model; a new model is one more entry. `ModelManager` starts and
stops only the child process it launched (it remembers the pid; it never kills by name or by port), keeps one model
loaded at a time, and reports every model's state for the picker (`describe`). `External` stands in when the app is
pointed at an engine that is already running: nothing is started or stopped, and the picker shows one fixed entry.
`EmbedServer` is the second, small llama-server that search by meaning runs on (on the CPU, its own port and log), and
`ExternalEmbed` its stand-in for one that is already running. Standard library only.
"""
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

GB = 1024 ** 3     # a "GB" of memory as macOS shows it, so a 24 GB Mac reads as 24 here too (memory figures only)
RESERVE = 4 * GB   # memory kept for the system and the rest of the app
TIGHT = 2 * GB     # a model that fits with less than this to spare loads with a warning

# What start.sh passed to llama-server before the app took that over (evals/bench_speed.py copies the same flags).
BASE_FLAGS = ["-np", "1", "--reasoning", "off", "--jinja"]

# dir: "cache" (~/.cache/klavis-models) or "models" (the models folder). draft and vision are optional files:
# draft_default / vision_default say whether they are used when present. ctx_memory is an allowance, in bytes, for
# the context window's cache on top of the files.
# ctx is what one conversation may use. slots > 1: the server runs that many side by side on one shared cache of
# `window` tokens (slot 0 is the chat's, the others read tables); no slot may pass ctx, and window - ctx is what the
# table slots can count on beside a full chat.
REGISTRY = [
    {"id": "9b", "label": "Fast (9B)", "default": True,
     "description": "Answers quickly and needs less memory. Good for most questions.",
     "dir": "cache", "file": "Qwen3.5-9B-Q4_K_M.gguf", "draft": None, "vision": "mmproj-Qwen3.5-9B-F16.gguf",
     "draft_default": False, "vision_default": True, "draft_flags": [],
     "ctx": 40960, "slots": 5, "window": 65536, "ctx_memory": 4_500_000_000, "flags": BASE_FLAGS},
    {"id": "27b", "label": "Slower, better (27B)",
     "description": "Takes longer to load and to answer and needs much more memory, but is more accurate on hard questions.",
     "dir": "models", "file": "Qwen3.8-27B-UD-IQ3_S.gguf", "draft": "mtp-Qwen3.8-27B-Q4_0.gguf",
     "vision": "mmproj-Qwen3.8-27B-F16.gguf", "draft_default": True, "vision_default": False,
     "draft_flags": ["--spec-type", "draft-mtp"],   # the draft file itself follows as `-md FILE`
     "ctx": 40960, "ctx_memory": 4_000_000_000, "flags": BASE_FLAGS},
]


# The embedding model of search by meaning (retrieval.py), in the models folder. Optional: without it search works on
# words alone. -ngl 0 and --device none keep it off the GPU; without the larger -ub an input over 512 tokens is refused.
EMBED_FILE = "embeddinggemma-300M-Q8_0.gguf"
EMBED_FLAGS = ["--embedding", "-c", "2048", "-np", "1", "-b", "2048", "-ub", "2048", "--cache-ram", "0",
               "--device", "none", "-ngl", "0"]
EMBED_MEMORY = 800_000_000   # bytes; measured 0.41-0.45 GB footprint and up to 0.75 GB resident (the file included)


class Refused(Exception):
    """A request the manager will not carry out; `status` is the HTTP status, `code` says why in one word."""
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


class NoModel(Exception):
    """Chat needs a model and none is ready; the message says what to do."""


# ---- files ------------------------------------------------------------------
# (elements per block, bytes per block) by ggml type id, and the size of the scalar metadata types
_BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
           10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
           16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
           23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2)}
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_problem(path):
    """Why `path` is not a complete GGUF file, or None if it is. Parses the header and checks that the file reaches
    the end of the last tensor, which is what a download cut short fails."""
    path = str(path)
    if not os.path.isfile(path):
        return f"missing: {path}"
    size = os.path.getsize(path)
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return f"not a GGUF file: {path}"

            def rd(fmt):
                n = struct.calcsize(fmt)
                b = f.read(n)
                if len(b) < n:
                    raise EOFError
                return struct.unpack(fmt, b)

            def rstr():
                (n,) = rd("<Q")
                if len(f.read(n)) < n:
                    raise EOFError

            def skip(t):
                if t == 8:
                    rstr()
                elif t == 9:
                    (et,) = rd("<I")
                    (n,) = rd("<Q")
                    for _ in range(n):
                        skip(et)
                else:
                    f.seek(_SCALAR[t], 1)
                    if f.tell() > size:
                        raise EOFError

            _, n_tensors, n_kv = rd("<IQQ")
            align = 32
            for _ in range(n_kv):
                (klen,) = rd("<Q")
                key = f.read(klen)
                if len(key) < klen:
                    raise EOFError
                (t,) = rd("<I")
                if key == b"general.alignment" and t == 4:
                    (align,) = rd("<I")
                else:
                    skip(t)
            end = 0
            for _ in range(n_tensors):
                rstr()
                (nd,) = rd("<I")
                dims = rd(f"<{nd}Q")
                (ty,) = rd("<I")
                (off,) = rd("<Q")
                if ty not in _BLOCKS:
                    return f"unknown tensor type {ty}; cannot verify the size of {path}"
                n = 1
                for d in dims:
                    n *= d
                per, by = _BLOCKS[ty]
                end = max(end, off + n // per * by)
            start = (f.tell() + align - 1) // align * align
    except (EOFError, struct.error):
        return f"incomplete GGUF (header cut off, {size / 1e9:.2f} GB on disk): {path}"
    except KeyError:
        return f"unknown metadata type; cannot verify the size of {path}"
    except OSError as e:
        return f"cannot read {path}: {e}"
    if size < start + end:
        return f"incomplete GGUF: {size / 1e9:.2f} of {(start + end) / 1e9:.2f} GB downloaded: {path}"
    return None


def physical_memory():
    """The machine's physical memory in bytes, or None if the system will not say."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def port_busy(port, host="127.0.0.1"):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


def healthy(host, port):
    c = http.client.HTTPConnection(host, port, timeout=2)
    try:
        c.request("GET", "/health")
        return c.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        c.close()


def props(host, port):
    """What the server at this address says of itself (/props), or {} when it does not."""
    c = http.client.HTTPConnection(host, port, timeout=5)
    try:
        c.request("GET", "/props")
        r = c.getresponse()
        said = json.loads(r.read()) if r.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError):
        return {}
    finally:
        c.close()
    return said if isinstance(said, dict) else {}


def log_tail(path, n=15):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def _gb(n):
    return f"{n / GB:.1f} GB"


# ---- the manager ------------------------------------------------------------
MAX_CACHE_MIB = 131072   # 128 GiB: far above any Mac this runs on, so a typo in bytes is refused


def check_cache_mib(v):
    """The value of --engine-cache-mib: an int of whole MiB, 0 to MAX_CACHE_MIB (llama-server's -1, "no limit", is
    refused: it is the opposite of what the option is for), or None for "default" (pass nothing, so llama-server's own
    default applies). Raises ValueError with the reason."""
    if v is None or str(v).strip().lower() == "default":   # None: an already-checked "default"
        return None
    try:
        n = int(str(v).strip())
    except ValueError:
        raise ValueError(f"needs a whole number of MiB, not {v!r}") from None
    if not 0 <= n <= MAX_CACHE_MIB:
        raise ValueError(f"needs a number from 0 to {MAX_CACHE_MIB} MiB, not {n}")
    return n


class ModelManager:
    managed = True

    def __init__(self, registry, *, dirs, port, data_dir, log_dir, ctx=None, binary="llama-server", gate=None,
                 memory=physical_memory, reserve=RESERVE, use_draft=None, health_timeout=240.0, stop_timeout=10.0,
                 poll=0.5, host="127.0.0.1", cache_mib=0, beside=lambda: 0):
        """dirs maps a registry `dir` to a folder; `ctx` overrides every model's context size; `gate` is the
        lock an answer being written holds (a switch is refused while it is held); `memory` returns the physical
        memory in bytes (injected by tests); use_draft=False turns every draft model off; cache_mib is
        passed as llama-server's --cache-ram (its own in-memory prompt cache): 0 (the default) turns it off, N limits it
        to N MiB, "default" or None passes nothing. Off because the saved paper states (papercache.py) already do its
        work, and with it on the server grew to about 11 GB instead of 3. `beside` returns the bytes the app's other
        model server needs (EmbedServer.memory); they count in every model's fit."""
        cache_mib = check_cache_mib(cache_mib)
        self.beside = beside
        self.registry = {m["id"]: m for m in registry}
        self.dirs, self.port, self.host = {k: Path(v) for k, v in dirs.items()}, port, host
        self.slot_dir = Path(data_dir) / "slots"   # llama-server's --slot-save-path: the saved processed prompts (papercache.py)
        self.log_dir, self.ctx, self.binary, self.gate = Path(log_dir), ctx, binary, gate
        self.memory, self.reserve, self.use_draft, self.cache_mib = memory, reserve, use_draft, cache_mib
        self.health_timeout, self.stop_timeout, self.poll = health_timeout, stop_timeout, poll
        self._lock = threading.RLock()
        self._child = None       # the Popen of the llama-server this app launched
        self._loaded = None      # id of the model that answered /health
        self._plan_on = None     # the plan the loaded model runs with
        self._warning = ""       # a low-memory warning for the loaded model
        self._switch = None      # {"to", "since"} while a model is being loaded
        self._fail = {}          # id -> {"reason", "log"} of the last failed load
        self._notice = ""        # one plain sentence about what the last switch did, when it was not plain success
        self._closing = False
        self._procs = []         # every child launched and not yet reaped, so shutdown can end one a load thread still holds
        self._thread = None
        self.before_stop = None  # called before a switch stops the loaded model's program (tutor.py: the table queue)
        self._checks = {}        # (path, size, mtime) -> gguf_problem, so polling does not re-read headers
        self._ident = None       # what a saved processed prompt of the loaded model depends on (see state_identity)
        self._starts = 0         # how many times a llama-server has been launched; a new one starts with an empty slot

    def log_path(self, mid):
        """One log per model, so a failed 27B's log is not lost when the 9B is started again; each is cut at the
        start of that model."""
        return self.log_dir / f"llama-{mid}.log"

    # -- files and plans ------------------------------------------------------
    def _path(self, m, key):
        return self.dirs[m["dir"]] / m[key]

    def _problem(self, path):
        try:
            st = path.stat()
            key = (str(path), st.st_size, st.st_mtime_ns)
        except OSError:
            return f"missing: {path}"
        if key not in self._checks:
            self._checks[key] = gguf_problem(path)
        return self._checks[key]

    def _plan(self, m):
        """What loading `m` would run with: the flags, which optional files are used, and why one is not."""
        flags, ctx, slots = list(m["flags"]), self.ctx or m["ctx"], m.get("slots", 1)
        if slots > 1:
            flags[flags.index("-np") + 1] = str(slots)
            # Unified: every slot draws on one cache instead of getting an equal share. Idle slots are not moved out
            # to the RAM cache (with --engine-cache-mib that would take the paper out of slot 0).
            flags += ["--kv-unified", "--kv-unified-per-slot", str(ctx), "--no-cache-idle-slots",
                      "-c", str(ctx + m["window"] - m["ctx"])]
        else:
            flags += ["-c", str(ctx)]
        files, notes, on = [self._path(m, "file")], [], {"draft": False, "vision": False}
        if m.get("draft") and m["draft_default"] and self.use_draft is not False:
            p = self._path(m, "draft")
            reason = self._problem(p)
            if reason:
                notes.append(f"The draft model is not used, so answers will be slower: {reason}")
            else:
                flags += [*m["draft_flags"], "-md", str(p)]
                files.append(p)
                on["draft"] = True
        if m.get("vision") and m["vision_default"]:
            p = self._path(m, "vision")
            reason = self._problem(p)
            if reason:
                notes.append(f"Pictures are not read by this model: {reason}")
            else:
                flags += ["--mmproj", str(p)]
                files.append(p)
                on["vision"] = True
        return {"flags": flags, "files": files, "notes": notes, "on": on}

    def _fit(self, m, plan):
        """Whether the files plus the context allowance fit the memory left after the reserve."""
        phys = self.memory()
        sizes = sum(p.stat().st_size for p in plan["files"] if p.exists())
        beside = self.beside()
        need = sizes + m["ctx_memory"] + beside
        if not phys:
            return {"status": "unknown", "need": need, "available": None, "message": ""}
        avail = phys - self.reserve
        base = (f"{m['label']} needs about {_gb(need)} (files {_gb(sizes)}, context {_gb(m['ctx_memory'])}"
                + (f", search by meaning {_gb(beside)}" if beside else "") + "); "
                f"this machine has {_gb(phys)}, of which {_gb(self.reserve)} stay free for the system, "
                f"so {_gb(max(avail, 0))} can be used")
        if need > avail:
            return {"status": "too_big", "need": need, "available": avail,
                    "message": base + ". It would not fit, so it is not loaded."}
        if avail - need < TIGHT:
            return {"status": "tight", "need": need, "available": avail,
                    "message": base + ". It fits, but only just: other programs may slow down or the system may swap."}
        return {"status": "ok", "need": need, "available": avail, "message": ""}

    # -- reading state --------------------------------------------------------
    def _reap(self):
        """A loaded model whose program has stopped on its own is no longer loaded."""
        with self._lock:
            c = self._child
            if self._loaded and c is not None and c.poll() is not None and not self._switch:
                mid, self._loaded, self._child, self._warning = self._loaded, None, None, ""
                reason = f"the model program stopped by itself (exit code {c.returncode})"
                self._fail[mid] = {"reason": reason, "log": log_tail(self.log_path(mid))}
                self._notice = f"{self.registry[mid]['label']} stopped: {reason}"

    def describe(self):
        self._reap()
        with self._lock:
            sw, loaded = self._switch, self._loaded
            models = []
            for m in self.registry.values():
                mid = m["id"]
                bad = self._problem(self._path(m, "file"))
                plan = self._plan(m) if not bad else None
                e = {"id": mid, "label": m["label"], "description": m["description"], "state": "available",
                     "reason": "", "elapsed": None, "log": [], "warning": "", "memory": None,
                     "features": {k: {"on": False, "note": ""} for k in ("draft", "vision")}}
                if plan:
                    e["memory"] = self._fit(m, plan)
                    on = self._plan_on if loaded == mid else plan["on"]
                    e["features"] = {k: {"on": on[k], "note": ""} for k in on}
                    for note in plan["notes"]:
                        e["features"]["draft" if note.startswith("The draft") else "vision"]["note"] = note
                if bad:
                    e.update(state="unavailable", reason=bad)
                elif loaded == mid:
                    e.update(state="loaded", warning=self._warning)
                elif sw and sw["to"] == mid:
                    e.update(state="loading", elapsed=int(time.monotonic() - sw["since"]))
                elif mid in self._fail:
                    e.update(state="failed", reason=self._fail[mid]["reason"], log=self._fail[mid]["log"])
                models.append(e)
            return {"managed": True, "loaded": loaded, "loading": sw["to"] if sw else None,
                    "message": self._notice, "vision": bool(loaded and self._plan_on["vision"]),
                    "slot_dir": str(self.slot_dir), "models": models}

    def current(self):
        """The loaded model as {id, label}, or None."""
        with self._lock:
            return {"id": self._loaded, "label": self.registry[self._loaded]["label"]} if self._loaded else None

    def loaded_has_vision(self):
        with self._lock:
            return bool(self._loaded and self._plan_on["vision"])

    def table_slots(self):
        """How many slots of the loaded model are free for tables, beside slot 0 (the chat's)."""
        with self._lock:
            return self.registry[self._loaded].get("slots", 1) - 1 if self._loaded else 0

    def table_room(self):
        """The tokens of the shared window that stay free when the chat slot is full, or None with one slot."""
        with self._lock:
            m = self.registry[self._loaded] if self._loaded else {}
            return m["window"] - m["ctx"] if m.get("slots", 1) > 1 else None

    def state_identity(self):
        """What makes a saved processed prompt valid for the loaded model, or None when none is loaded: its files
        (path, size, mtime), the flags it was started with (context size, template, draft, pictures) and the program's
        build when it says one. `start` counts launches: it is not part of the validity, it tells a caller that the
        slot was emptied."""
        with self._lock:
            return {**self._ident, "start": self._starts} if self._loaded and self._ident else None

    def files_identity(self, mid):
        """What a reading made by model `mid` depends on, loaded or not: its main file and its vision file as
        [file name, size, mtime] (not the folder, so moving the models folder re-reads no table), and nothing that changes per launch (flags, build, launch count). None for an unknown
        model or a main file that cannot be read."""
        m = self.registry.get(mid)
        if m is None:
            return None
        out = []
        for key in ("file", "vision"):
            if not m.get(key):
                continue
            p = self._path(m, key)
            try:
                st = p.stat()
                out.append([p.name, st.st_size, st.st_mtime_ns])
            except OSError:
                if key == "file":
                    return None
                out.append([p.name, None, None])
        return {"model": mid, "files": out}

    def check_ready(self):
        """Raise NoModel, with what to do about it, unless a model is loaded and running."""
        self._reap()
        with self._lock:
            if self._loaded:
                return
            if self._switch:
                m = self.registry[self._switch["to"]]
                raise NoModel(f"{m['label']} is still loading ({int(time.monotonic() - self._switch['since'])} s). "
                              "Ask again when it has loaded.")
            why = f" {self._notice}" if self._notice else ""
            raise NoModel(f"No model is loaded.{why} Choose one in the model menu at the top of the chat.")

    # -- switching ------------------------------------------------------------
    def select(self, mid):
        """Start loading `mid` in the background; returns at once with whether a switch began. Raises Refused."""
        m = self.registry.get(mid)
        if m is None:
            raise Refused(404, "unknown", f"unknown model: {mid!r}")
        self._reap()
        with self._lock:
            if self._closing:
                raise Refused(409, "closing", "The app is stopping.")
            if self._switch:
                if self._switch["to"] == mid:
                    return False
                raise Refused(409, "switching", "A model is already loading. Wait until it has finished.")
            if self._loaded == mid:
                return False
            try:
                bad = self._problem(self._path(m, "file"))
                if bad:
                    raise Refused(409, "unavailable", f"{m['label']} cannot be loaded: {bad}")
                fit = self._fit(m, self._plan(m))
                if fit["status"] == "too_big":
                    raise Refused(409, "memory", fit["message"])
            except Refused as e:
                if not self._loaded:
                    self._notice = str(e)   # with nothing loaded, this is why
                raise
            # Taken and given back at once: a question that holds it already makes this a refusal, and one that
            # arrives after finds the model "loading" and is turned away there. No answer is cut off by a switch.
            if self.gate is not None and not self.gate.acquire(blocking=False):
                raise Refused(409, "busy", "An answer is being written. Wait for it to end, or press Stop, then switch models.")
            try:
                prev, self._loaded = self._loaded, None   # from here on no question may go to the old model
                self._notice = ""
                self._switch = {"to": mid, "since": time.monotonic()}
            finally:
                if self.gate is not None:
                    self.gate.release()
            self._thread = threading.Thread(target=self._run_switch, args=(mid, prev), daemon=True)
            self._thread.start()
            return True

    def _run_switch(self, target, prev):
        try:
            if self.before_stop is not None:
                self.before_stop()   # requests still in flight on the old model end before it is stopped
            self._stop_child()
            with self._lock:
                if self._closing:   # the stop that ended the old child may have been the app's own
                    return
            ok = self._start(target)
            if not ok and not self._closing and prev and prev != target:
                why = self._fail[target]["reason"]
                label = self.registry[prev]["label"]
                if self._start(prev):
                    self._notice = f"{self.registry[target]['label']} could not be loaded ({why}). {label} is loaded again."
                else:
                    self._notice = (f"{self.registry[target]['label']} could not be loaded ({why}), and {label} "
                                    f"could not be loaded again ({self._fail[prev]['reason']}). No model is loaded.")
            elif not ok and not self._loaded:
                self._notice = f"{self.registry[target]['label']} could not be loaded: {self._fail[target]['reason']}. No model is loaded."
        finally:
            with self._lock:
                self._switch = None

    def _start(self, mid):
        """Launch the model's llama-server and wait for it; True if it is loaded. Failures are recorded, not raised."""
        m = self.registry[mid]
        with self._lock:
            self._switch = {"to": mid, "since": time.monotonic()}
            self._loaded = None
        plan = self._plan(m)

        def fail(reason):
            with self._lock:
                self._fail[mid] = {"reason": reason, "log": log_tail(self.log_path(mid))}
            self._stop_child()
            return False

        if port_busy(self.port, self.host):
            return fail(f"port {self.port} is already used by another program, so nothing was started and nothing was "
                        "stopped. Close that program, or start the app with another LLAMA_PORT")
        exe = shutil.which(self.binary)
        if not exe:
            return fail(f"{self.binary} was not found on PATH (brew install llama.cpp)")
        cmd = [exe, "-m", str(plan["files"][0]), "--host", self.host, "--port", str(self.port), *plan["flags"],
               "--slot-save-path", str(self.slot_dir)]
        if self.cache_mib is not None:   # outside the plan's flags: it changes no saved state, so it must not change state_identity
            cmd += ["--cache-ram", str(self.cache_mib)]
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.slot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.slot_dir, 0o700)   # also a folder an earlier version made with the default mode
            with open(self.log_path(mid), "wb") as log:
                # Checked and stored under the lock that shutdown takes: a stop that lands here either keeps the
                # child from being launched or finds it stored, never a child nobody knows about.
                with self._lock:
                    if self._closing:
                        return fail("the app is stopping")
                    child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    self._child = child
                    self._procs.append(child)
        except OSError as e:
            return fail(f"{self.binary} could not be started: {e}")
        deadline = time.monotonic() + self.health_timeout
        while True:
            if self._closing:
                return fail("the app is stopping")
            code = child.poll()
            if code is not None:
                return fail(f"{self.binary} stopped with exit code {code} before it was ready")
            if healthy(self.host, self.port):
                break
            if time.monotonic() > deadline:
                return fail(f"not ready after {self.health_timeout:g} s")
            time.sleep(self.poll)
        files = []
        for p in plan["files"]:
            try:
                st = p.stat()
                files.append([str(p), st.st_size, st.st_mtime_ns])
            except OSError:
                files.append([str(p), None, None])   # gone since the load: a state saved now can never match a file that is back
        ident = {"model": mid, "files": files, "flags": plan["flags"], "build": self._build()}
        with self._lock:
            self._starts += 1
            self._ident = ident
            self._loaded, self._plan_on, self._fail = mid, plan["on"], {k: v for k, v in self._fail.items() if k != mid}
            fit = self._fit(m, plan)
            self._warning = fit["message"] if fit["status"] == "tight" else ""
        return True

    def _build(self):
        """The build string llama-server reports in /props, or None when it does not say (it is then left out of
        what a saved state depends on)."""
        build = props(self.host, self.port).get("build_info")
        return build if isinstance(build, str) and build else None

    def _stop_child(self):
        """Stop the program this app launched, and only it: SIGTERM, a wait, then SIGKILL to the same pid."""
        with self._lock:
            child, self._child, self._loaded, self._warning = self._child, None, None, ""
        if child is None:
            return
        if child.poll() is not None:
            self._forget(child)
            return
        child.terminate()
        try:
            child.wait(self.stop_timeout)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        self._forget(child)

    def _forget(self, child):
        with self._lock:
            if child in self._procs:
                self._procs.remove(child)

    def shutdown(self):
        """The app is ending: stop a load in progress and the child. When it returns no child of this manager is
        alive, even one the load thread was still stopping when the wait for it ran out."""
        with self._lock:
            self._closing = True
            t = self._thread
        if t is not None and t.is_alive():
            t.join(self.stop_timeout + 5)
        self._stop_child()
        with self._lock:
            left, self._procs = self._procs, []
        for child in left:   # killed through its own Popen (its pid, never a name or a port)
            if child.poll() is None:
                child.kill()
                child.wait()


# ---- the embedding server ---------------------------------------------------
def free_port(host="127.0.0.1"):
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class EmbedServer:
    """The llama-server that search by meaning runs on: started once, on a port that is free, and stopped only by the
    app, through its own Popen (its pid). Nothing about it is an error for the reader: when it cannot run, `status`
    says why, the log says so once, and search works on words alone."""

    def __init__(self, path, log_dir, *, binary="llama-server", health_timeout=60.0, stop_timeout=10.0, poll=0.2,
                 host="127.0.0.1"):
        self.path, self.log_path = Path(path), Path(log_dir) / "llama-search.log"
        self.name = self.path.name   # decides how queries are worded and names the vector cache
        self.binary, self.host = binary, host
        self.health_timeout, self.stop_timeout, self.poll = health_timeout, stop_timeout, poll
        self._lock = threading.RLock()
        self._child, self._port, self._thread, self._closing = None, None, None, False
        self._state, self._why = "off", "not started"

    def _off(self, why):
        with self._lock:
            if self._closing or (self._state, self._why) == ("off", why):
                return
            self._state, self._why = "off", why
        print(f"[search] search by meaning is off, so search works on words alone: {why}", file=sys.stderr, flush=True)

    def start(self):
        """Begin in the background and return at once."""
        bad = gguf_problem(self.path)
        if bad:
            return self._off(bad)
        with self._lock:
            self._state, self._why = "starting", ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        exe = shutil.which(self.binary)
        if not exe:
            return self._off(f"{self.binary} was not found on PATH")
        # Twice: another program can take the free port between finding it and the server listening on it.
        why, again = self._launch(exe)
        if again and not self._closing:
            self._end()
            why, again = self._launch(exe)
        if why:
            self._off(why)
            self._end()

    def _launch(self, exe):
        """Start the program on a free port and wait for it. (None, False) when it is on or the app is stopping, else
        why not and whether another port could help."""
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            port = free_port(self.host)
            with open(self.log_path, "wb") as log, self._lock:   # as for the chat model: a stop sees every child
                if self._closing:
                    return None, False
                child = subprocess.Popen(
                    [exe, "-m", str(self.path), "--host", self.host, "--port", str(port), *EMBED_FLAGS],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                self._child, self._port = child, port
        except OSError as e:
            return f"{self.binary} could not be started: {e}", False
        deadline = time.monotonic() + self.health_timeout
        while not self._closing:
            code = child.poll()
            if code is not None:
                return f"its program stopped with exit code {code} before it was ready (log {self.log_path})", True
            if healthy(self.host, port):
                # Paper text goes to this address: it must be our model that answers, not whatever got the port first.
                said = props(self.host, port).get("model_path")
                if not isinstance(said, str) or os.path.realpath(said) != os.path.realpath(self.path):
                    return f"another program answers on the port it was given (log {self.log_path})", True
                with self._lock:
                    if not self._closing:
                        self._state = "on"
                return None, False
            if time.monotonic() > deadline:
                return f"not ready after {self.health_timeout:g} s (log {self.log_path})", False
            time.sleep(self.poll)
        return None, False

    def status(self):
        with self._lock:
            child, state = self._child, self._state
        if state == "on" and child is not None and child.poll() is not None:
            self._off(f"its program stopped by itself with exit code {child.returncode} (log {self.log_path})")
        with self._lock:
            return {"meaning": self._state, "why": self._why}

    def url(self):
        """Where to ask for vectors, or None when it cannot be asked now."""
        return f"http://{self.host}:{self._port}" if self.status()["meaning"] == "on" else None

    def memory(self):
        """The bytes it takes, or will take, beside the chat model."""
        return EMBED_MEMORY if self.status()["meaning"] != "off" else 0

    def _end(self):
        with self._lock:
            child, self._child = self._child, None
        if child is None or child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(self.stop_timeout)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def shutdown(self):
        """The app is ending. When this returns the child is gone."""
        with self._lock:
            self._closing = True
            self._state, self._why = "off", "the app is stopping"
        self._end()
        if self._thread is not None:
            self._thread.join(self.stop_timeout + 5)   # it may be the one ending a child


class ExternalEmbed:
    """An embedding server that is already running (`--embed-url`), or none: used as it is, never started or stopped."""

    def __init__(self, url=None, name=EMBED_FILE, why="no embedding server was given"):
        self._url, self.name, self._why = url and url.rstrip("/"), name, why

    def start(self):
        pass

    def status(self):
        return {"meaning": "on", "why": ""} if self._url else {"meaning": "off", "why": self._why}

    def url(self):
        return self._url

    def memory(self):
        return 0

    def shutdown(self):
        pass


# ---- an engine the app did not start ----------------------------------------
class External:
    """The app was pointed at an engine that is already running: it is used as it is, never started or stopped."""
    managed = False
    id = "external"

    def __init__(self, url, name):
        self._url, self._name, self._seen = url, name, None   # url and name are callables

    def describe(self):
        self._seen = self._name() or self._seen
        entry = {"id": self.id, "label": self._seen or "External engine",
                 "description": f"An engine that was already running at {self._url()}. The app does not start or stop it.",
                 "state": "loaded", "reason": "", "elapsed": None, "log": [], "warning": "", "memory": None,
                 "features": {k: {"on": False, "note": ""} for k in ("draft", "vision")}}
        return {"managed": False, "loaded": self.id, "loading": None, "message": "", "vision": False,
                "slot_dir": None, "models": [entry]}

    def select(self, mid):
        if mid != self.id:
            raise Refused(404, "unknown", f"unknown model: {mid!r}")
        return False

    def current(self):
        return {"id": self.id, "label": self._seen or "External engine"}

    def loaded_has_vision(self):
        return False

    def table_slots(self):
        return 0   # its slots are not known: tables are read one at a time, never beside a question

    def table_room(self):
        return None

    def state_identity(self):
        return None   # the engine's save folder is not known, so nothing can be saved or restored

    def check_ready(self):
        pass

    def shutdown(self):
        pass
