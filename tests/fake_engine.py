"""A scripted stand-in for llama-server, speaking only what tutor.py uses:
GET /health, GET /props, GET /v1/models, POST /tokenize, POST /detokenize, a streaming
POST /v1/chat/completions, and POST /v1/embeddings (the embedding server of search by meaning: a text's vector counts
its words, so texts that share words are near each other; `embed_delay` makes it slow). Tests queue Turns; each chat request consumes one.

A chat request that carries an image and no system message is a table reading (tableread.py): it is answered, not streamed, from `tables`
(a queue of TableReply, or callables taking the request body) or else `table_default`. A reply with a `gate` is held
until the test sets it, and a client that goes away meanwhile is noticed (as llama-server does, which then stops
computing); `table_log` has one ("start" | "done" | "cut" | "error") entry per request, and `table_log_file` gets
the same words, a line each.

A question (a request with a system message) may carry image parts in its user messages (a region's picture): they are
decoded, counted as tokens (`image_tokens`: the rule measured on the real 9B, one per 32 x 32 pixels plus 2 and at least 11;
it is a model of that one measurement, not a bound: a coarser fake could never show that the app's own bound is high enough,
so the tests check the bound against this rule over a grid of sizes) and kept in the slot's prompt as one token per image; `images(body)`
lists them and `chat_log_file` gets one JSON line per question (the roles, the image sizes, a hash of the system
message), so a test can see what was sent.

The tokenizer is one token per word or punctuation mark and round-trips
exactly, so token budgets can be reasoned about without a real model.

Like llama-server with one slot it remembers the tokens of the last prompt it was sent, reports how many of the next
prompt's leading tokens it already held as `timings.cache_n`, and with `slot_dir` set (llama-server's
`--slot-save-path`) saves that memory to a file and restores it (POST /slots/0?action=save|restore). Without
`slot_dir` the slot calls answer 501, as llama-server does without the flag.

It has several slots, as llama-server with `-np`: a request's `id_slot` says which one it uses (0 when it names none),
`slots[i]` is what each holds, `slot_tokens` is slot 0's, and `POST /slots/<i>?action=erase` empties one.
`table_slots` records the id_slot of every table request.
"""
import base64
import hashlib
import json
import math
import re
import select
import socket
import threading
import time
import urllib.parse
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PIECE = re.compile(r"\s*\w{1,6}|\s*[^\w\s]|\s+")   # long words take several tokens, as with a real vocabulary


@dataclass
class Turn:
    text: str = ""
    tool_calls: list = field(default_factory=list)   # [(name, args dict)], sent as structured deltas
    finish: str = None                               # default: "tool_calls" if any, else "stop"
    usage: dict = None                               # default: measured from the request
    chunk_words: int = 1                             # words per content delta
    delay: float = 0.0                               # seconds before every delta
    first_delay: float = 0.0                         # seconds before the first byte
    die_after: int = None                            # stop sending after this many deltas
    die_mode: str = "eof"                            # "eof": close after a whole event; "torn": close in the middle of one
    status: int = 200                                # anything else sends an error body instead
    body: str = ""                                   # error body text for status != 200
    raw: bytes = None                                # send these bytes as the whole stream instead
    pause_after: int = None                          # hold the stream after this many deltas ...
    gate: threading.Event = None                     # ... until the test sets this


@dataclass
class TableReply:
    text: str = ""                   # the model's markdown
    finish: str = "stop"             # "length": a runaway the engine cut at max_tokens
    status: int = 200                # anything else is an error body
    gate: threading.Event = None     # hold the answer until this is set (or the client goes away)
    endless: str = None              # a streamed reading goes on with this line until the client goes away (logged "cut")
    reached: threading.Event = None  # set once a streamed reading has sent its text ...
    hold: threading.Event = None     # ... and held there until this is set (or the client goes away)


def image_parts(body):
    """[(message index, role, width, height, png bytes)] of the images in a request, in prompt order."""
    out = []
    for i, m in enumerate(body.get("messages", [])):
        if not isinstance(m.get("content"), list):
            continue
        for part in m["content"]:
            if part.get("type") == "image_url":
                png = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
                out.append((i, m["role"], w, h, png))
    return out


def image_tokens(png):
    return max(11, math.ceil(int.from_bytes(png[16:20], "big") / 32) * math.ceil(int.from_bytes(png[20:24], "big") / 32) + 2)


def message_text(m):
    """The text of a message: its content, or the text parts of a content list."""
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if p.get("type") == "text")
    return c or ""


def say(text, **kw):
    return Turn(text=text, **kw)


def call(name, **args):
    return Turn(tool_calls=[(name, args)])


def calls(*pairs):
    return Turn(tool_calls=list(pairs))


class FakeEngine:
    slot_tokens = property(lambda self: self.slots.get(0, []), lambda self, v: self.slots.__setitem__(0, v))

    def __init__(self, n_ctx=40960):
        self.default_ctx = n_ctx
        self.vocab, self.pieces = {}, []
        self.slot_dir = None   # where a slot save goes; None: the server was started without --slot-save-path
        self._lock = threading.Lock()
        self.reset()
        self._srv = None
        self.port = None

    # -- control surface for tests ------------------------------------------
    def reset(self):
        with self._lock:
            self.queue, self.requests = [], []
            self.n_ctx = self.default_ctx
            self.model = "fake-model-q4"
            self.default_text = "Default fake answer."   # what a chat request gets when no turn is scripted
            self.default_delay = 0.0                     # seconds before every delta of that answer
            self.default_pause_after = None              # hold that answer after this many deltas ...
            self.default_gate = None                     # ... until this (anything with wait(timeout)) is set
            self.health_status = 200
            self.models_delays = []                       # seconds to hold the next /v1/models answers, one entry per request
            self.disconnects = 0
            self.overflows = 0
            self.slots = {}                               # what each slot holds: the token ids of its last prompt
            self.table_slots = []
            self.slot_fault = None                        # callable(action) -> error message or None, to make a slot call fail
            self.slot_log = None                          # a file that gets one JSON line per slot call
            self.active_chats = 0                         # chat requests being answered right now
            self.build_info = None                        # what /props reports as the program's build, if anything
            self.tables = []                              # TableReply (or callables of the request body) for the next table readings
            self.table_default = TableReply(text="| Item | Value |\n| --- | --- |\n| Item A | 1 |")
            self.table_log, self.table_log_file = [], None
            self.chat_log_file = None                     # a file that gets one JSON line per question
            self.embed_delay = 0
            self.model_path = None                        # what /props says the model file is (llama-server does)

    def script(self, *turns):
        with self._lock:
            self.queue.extend(turns)

    def chat_requests(self):
        with self._lock:
            return [r for r in self.requests if r["path"] == "/v1/chat/completions"]

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        eng = self

        class H(_Handler):
            engine = eng

        class Srv(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._srv = Srv(("127.0.0.1", self.port or 0), H)
        self.port = self._srv.server_address[1]
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def stop(self):
        """Engine down: the port refuses connections until start() is called again."""
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None

    # -- tokenizer ------------------------------------------------------------
    def tokenize(self, text):
        out = []
        with self._lock:
            for p in PIECE.findall(text):
                if p not in self.vocab:
                    self.vocab[p] = len(self.pieces)
                    self.pieces.append(p)
                out.append(self.vocab[p])
        return out

    def detokenize(self, ids):
        with self._lock:
            return "".join(self.pieces[i] for i in ids if 0 <= i < len(self.pieces))

    def count(self, text):
        return len(self.tokenize(text or ""))

    def prompt_tokens(self, body):
        """What a real engine would count for the request, with a little template overhead per message."""
        n = self.count(json.dumps(body["tools"])) if body.get("tools") else 0   # llama-server renders tools into the prompt
        for m in body.get("messages", []):
            n += self.count(message_text(m)) + 8
            n += sum(image_tokens(png) for *_, png in image_parts({"messages": [m]}))
            for tc in m.get("tool_calls") or []:
                n += self.count(tc["function"]["name"] + tc["function"]["arguments"])
        return n

    def prompt_ids(self, body):
        """The prompt as tokens, in the order a real engine reads it: tools, then every message in turn, so a prompt
        that starts with the same messages starts with the same tokens. They are the pieces themselves, not this
        process's vocabulary ids, so a state saved by one process restores in another (a real vocabulary is fixed)."""
        toks = PIECE.findall(json.dumps(body["tools"])) if body.get("tools") else []
        for m in body.get("messages", []):
            for *_, png in image_parts({"messages": [m]}):
                toks += [f"<image:{hashlib.sha1(png).hexdigest()[:12]}>"] * image_tokens(png)
            toks += PIECE.findall(f"<{m.get('role')}>" + message_text(m))
            for tc in m.get("tool_calls") or []:
                toks += PIECE.findall(tc["function"]["name"] + tc["function"]["arguments"])
        return toks


class _Handler(BaseHTTPRequestHandler):
    engine = None

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        e = self.engine
        e.requests.append({"path": self.path, "body": None})
        if self.path == "/health":
            return self._json(e.health_status, {"status": "ok" if e.health_status == 200 else "loading model"})
        if self.path == "/props":
            return self._json(200, {"default_generation_settings": {"n_ctx": e.n_ctx},
                                    **({"build_info": e.build_info} if e.build_info else {}),
                                    **({"model_path": e.model_path} if e.model_path else {})})
        if self.path == "/v1/models":
            if e.models_delays:
                time.sleep(e.models_delays.pop(0))
            return self._json(200, {"object": "list", "data": [{"id": e.model, "object": "model"}]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        e = self.engine
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        e.requests.append({"path": self.path, "body": body})
        if self.path == "/tokenize":
            return self._json(200, {"tokens": e.tokenize(body["content"])})
        if self.path == "/detokenize":
            return self._json(200, {"content": e.detokenize(body["tokens"])})
        if self.path == "/v1/chat/completions":
            return self._chat(body)
        if self.path == "/v1/embeddings":
            time.sleep(e.embed_delay)
            data = []
            for i, text in enumerate(body["input"]):
                vector = [0.01] * 32
                for word in re.findall(r"[a-z]+", text.lower()):
                    vector[zlib.crc32(word.encode()) % 32] += 1
                data.append({"index": i, "embedding": vector})
            return self._json(200, {"data": data})
        url = urllib.parse.urlparse(self.path)
        m = re.fullmatch(r"/slots/([0-9]+)", url.path)
        if m:
            return self._slot(int(m[1]), urllib.parse.parse_qs(url.query).get("action", [""])[0], body)
        self._json(404, {"error": "not found"})

    def _slot(self, slot, action, body):
        e = self.engine
        err = lambda code, msg: self._json(code, {"error": {"code": code, "message": msg, "type": "invalid_request_error"}})
        if e.slot_dir is None:
            return err(501, "This server does not support slots action. Start it with `--slot-save-path`")
        if action == "erase":
            n = len(e.slots.pop(slot, []))
            return self._json(200, {"id_slot": slot, "n_erased": n})
        name = body.get("filename")
        if action not in ("save", "restore") or not isinstance(name, str) or not name or "/" in name or ".." in name:
            return err(400, "Invalid slot action or filename")
        with e._lock:
            if e.slot_log:
                with open(e.slot_log, "a") as f:
                    f.write(json.dumps({"action": action, "filename": name, "active": e.active_chats,
                                        **({"slot": slot} if slot else {})}) + "\n")
        why = e.slot_fault(action) if e.slot_fault else None
        if why:
            return err(500, why)
        path = Path(e.slot_dir) / name
        if action == "save":
            try:
                path.write_text(json.dumps({"tokens": e.slots.get(slot, [])}))
            except OSError as ex:
                return err(500, f"failed to write {name}: {ex}")
            return self._json(200, {"id_slot": slot, "filename": name, "n_saved": len(e.slots.get(slot, [])),
                                    "n_written": path.stat().st_size, "timings": {"save_ms": 1.0}})
        try:
            tokens = json.loads(path.read_text())["tokens"]
            assert isinstance(tokens, list)
        except (OSError, ValueError, KeyError, TypeError, AssertionError):
            return err(400, f"failed to restore slot from {name}")
        e.slots[slot] = tokens
        return self._json(200, {"id_slot": slot, "filename": name, "n_restored": len(tokens),
                                "n_read": path.stat().st_size, "timings": {"restore_ms": 1.0}})

    def _gone(self):
        """True when the client has closed its end. The request body is already read, so anything readable on the
        socket is the end of the stream."""
        try:
            if not select.select([self.connection], [], [], 0)[0]:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _table(self, body):
        e = self.engine

        def log(what):
            e.table_log.append(what)
            if e.table_log_file:
                with open(e.table_log_file, "a") as f:
                    f.write(what + "\n")
        with e._lock:
            reply = e.tables.pop(0) if e.tables else e.table_default
        if callable(reply):
            reply = reply(body)
        log("start")
        e.table_slots.append(body.get("id_slot"))
        e.slots[body.get("id_slot") or 0] = ["<table>"]   # the picture replaced what that slot held
        if reply.gate is not None:
            end = time.monotonic() + 60
            while time.monotonic() < end and not reply.gate.wait(0.02):
                if self._gone():
                    return log("cut")
        if reply.status != 200:
            log("error")
            return self._json(reply.status, {"error": reply.text or "scripted failure"})
        if body.get("stream"):
            return self._table_stream(reply, log)
        log("done")
        self._json(200, {"object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": reply.text}, "finish_reason": reply.finish}],
            "usage": {"prompt_tokens": 300, "completion_tokens": e.count(reply.text)}})

    def _table_stream(self, reply, log):
        """The reading as server-sent events, one line per event, as llama-server streams it."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(delta, finish=None):
            ev = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            self.wfile.flush()
        try:
            for line in reply.text.splitlines(keepends=True):
                send({"content": line})
            if reply.reached is not None:
                reply.reached.set()
            while reply.hold is not None and not reply.hold.wait(0.02):
                if self._gone():
                    return log("cut")
            if reply.endless is not None:
                for _ in range(5000):   # a safety stop: a client that never cuts the reading ends it here, as "done"
                    send({"content": reply.endless + "\n"})
                    time.sleep(0.002)
            send({}, reply.finish)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return log("cut")
        log("done")

    def _chat(self, body):
        e = self.engine
        msgs = body.get("messages", [])
        if image_parts(body) and not any(m.get("role") == "system" for m in msgs):
            return self._table(body)
        if e.chat_log_file:
            with open(e.chat_log_file, "a") as f:
                f.write(json.dumps({"roles": [m.get("role") for m in msgs],
                                    "images": [[i, w, h] for i, _, w, h, _ in image_parts(body)],
                                    "system": hashlib.sha1(message_text(msgs[0]).encode()).hexdigest() if msgs else "",
                                    "last": message_text(msgs[-1]) if msgs else ""}) + "\n")
        with e._lock:
            turn = e.queue.pop(0) if e.queue else Turn(text=e.default_text, delay=e.default_delay,
                                         pause_after=e.default_pause_after, gate=e.default_gate)
        if callable(turn):
            turn = turn(body)
        prompt = e.prompt_tokens(body)
        if prompt >= e.n_ctx:   # llama-server refuses a prompt that does not fit
            e.overflows += 1
            return self._json(400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                              "message": f"request ({prompt} tokens) exceeds the available context size ({e.n_ctx} tokens)"}})
        if turn.status != 200:
            return self._json(turn.status, {"error": turn.body or "scripted failure"})
        ids = e.prompt_ids(body)
        slot, held = body.get("id_slot") or 0, 0
        before = e.slots.get(slot, [])
        while held < min(len(ids), len(before)) and ids[held] == before[held]:
            held += 1
        timings = {"cache_n": held, "prompt_n": len(ids) - held}
        e.slots[slot] = ids   # the prompt is in the slot from here on, whether or not the answer is finished
        with e._lock:
            e.active_chats += 1
        counted = [True]

        def generation_over():   # the slot is free the moment the last token is out, before the client has read it
            with e._lock:
                if counted[0]:
                    counted[0] = False
                    e.active_chats -= 1
        if turn.first_delay:
            time.sleep(turn.first_delay)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if turn.raw is not None:
            self.wfile.write(turn.raw)
            self.close_connection = True
            return
        sent = 0

        def emit(delta, finish=None):
            nonlocal sent
            if turn.die_after is not None and sent >= turn.die_after:
                raise _Die()
            if turn.gate is not None and sent == turn.pause_after:
                turn.gate.wait(30)
            if turn.delay:
                time.sleep(turn.delay)
            ev = {"id": "fake", "object": "chat.completion.chunk",
                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
            self.wfile.flush()
            sent += 1

        try:
            words = re.findall(r"\s*\S+|\s+", turn.text)
            limit = body.get("max_tokens")   # one word is one token here: an answer past the cap ends as "length", as llama-server's does
            if isinstance(limit, int) and 0 < limit < len(words):
                words, turn.finish = words[:limit], turn.finish or "length"
            for i in range(0, len(words), max(1, turn.chunk_words)):
                emit({"content": "".join(words[i:i + turn.chunk_words])})
            for i, (name, args) in enumerate(turn.tool_calls):
                raw = json.dumps(args)
                mid = len(raw) // 2   # arguments arrive in pieces, as from a real engine
                emit({"tool_calls": [{"index": i, "id": f"call_f{i}", "type": "function",
                                      "function": {"name": name, "arguments": ""}}]})
                emit({"tool_calls": [{"index": i, "function": {"arguments": raw[:mid]}}]})
                emit({"tool_calls": [{"index": i, "function": {"arguments": raw[mid:]}}]})
            emit({}, turn.finish or ("tool_calls" if turn.tool_calls else "stop"))
            generation_over()
            usage = turn.usage or {"prompt_tokens": prompt, "completion_tokens": e.count(turn.text) + 10 * len(turn.tool_calls)}
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage, "timings": timings}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except _Die:
            if turn.die_mode == "torn":   # a half-written event can never be mistaken for a clean end of stream
                self.wfile.write(b'data: {"choices": [{"index": 0, "delta": {"content": "The ans')
                self.wfile.flush()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            e.disconnects += 1   # the tutor closed its side: that is how Stop cancels generation
        finally:
            generation_over()


class _Die(Exception):
    pass
