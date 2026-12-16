"""A scripted stand-in for llama-server, speaking only what tutor.py uses:
GET /health, GET /props, GET /v1/models, POST /tokenize, POST /detokenize and a streaming
POST /v1/chat/completions. Tests queue Turns; each chat request consumes one.

The tokenizer is one token per word or punctuation mark and round-trips
exactly, so token budgets can be reasoned about without a real model.
"""
import json
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


def say(text, **kw):
    return Turn(text=text, **kw)


def call(name, **args):
    return Turn(tool_calls=[(name, args)])


def calls(*pairs):
    return Turn(tool_calls=list(pairs))


class FakeEngine:
    def __init__(self, n_ctx=40960):
        self.default_ctx = n_ctx
        self.vocab, self.pieces = {}, []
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
            n += self.count(m.get("content") or "") + 8
            for tc in m.get("tool_calls") or []:
                n += self.count(tc["function"]["name"] + tc["function"]["arguments"])
        return n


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
            return self._json(200, {"default_generation_settings": {"n_ctx": e.n_ctx}})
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
        self._json(404, {"error": "not found"})

    def _chat(self, body):
        e = self.engine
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
            usage = turn.usage or {"prompt_tokens": prompt, "completion_tokens": e.count(turn.text) + 10 * len(turn.tool_calls)}
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except _Die:
            if turn.die_mode == "torn":   # a half-written event can never be mistaken for a clean end of stream
                self.wfile.write(b'data: {"choices": [{"index": 0, "delta": {"content": "The ans')
                self.wfile.flush()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            e.disconnects += 1   # the tutor closed its side: that is how Stop cancels generation


class _Die(Exception):
    pass
