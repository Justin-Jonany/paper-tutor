"""A tiny stand-in for llama-server for tests/test_bench_speed.py: the endpoints evals/bench_speed.py uses,
with deterministic timings (500 prompt tokens/s, 100 generated tokens/s) and a one-slot prompt cache.

    python stub_llama.py --port P --slot-save-path DIR
"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROMPT_MS_PER_TOKEN = 2.0
PREDICT_MS_PER_TOKEN = 10.0
BYTES_PER_TOKEN = 1000

vocab = {}
cache = []   # the tokens the one slot holds
slot_dir = None


class H(BaseHTTPRequestHandler):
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
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/props":
            return self._json(200, {"model_alias": "stub", "total_slots": 1})
        self._json(404, {})

    def do_POST(self):
        global cache
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        path = self.path.split("?")[0]
        if path == "/tokenize":
            return self._json(200, {"tokens": [vocab.setdefault(w, len(vocab) + 1000) for w in body["content"].split()]})
        if path == "/slots/0":
            action = self.path.split("action=")[-1]
            f = Path(slot_dir) / body["filename"]
            t0 = time.monotonic()
            if action == "save":
                f.write_text(json.dumps(cache) + " " * (len(cache) * BYTES_PER_TOKEN))
                return self._json(200, {"id_slot": 0, "filename": body["filename"], "n_saved": len(cache),
                                        "n_written": f.stat().st_size, "timings": {"save_ms": (time.monotonic() - t0) * 1000}})
            if action == "restore":
                cache = json.loads(f.read_text().strip())
                return self._json(200, {"id_slot": 0, "filename": body["filename"], "n_restored": len(cache),
                                        "n_read": f.stat().st_size, "timings": {"restore_ms": (time.monotonic() - t0) * 1000}})
        if path == "/completion":
            prompt, n = body["prompt"], body["n_predict"]
            lcp = 0
            while lcp < min(len(cache), len(prompt)) and cache[lcp] == prompt[lcp]:
                lcp += 1
            cache = list(prompt)
            timings = {"cache_n": lcp, "prompt_n": len(prompt) - lcp, "prompt_ms": (len(prompt) - lcp) * PROMPT_MS_PER_TOKEN,
                       "predicted_n": n, "predicted_ms": n * PREDICT_MS_PER_TOKEN}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for ev in ({"content": "x", "stop": False}, {"content": "", "stop": True, "timings": timings}):
                self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                self.wfile.flush()
            self.close_connection = True
            return
        self._json(404, {})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--slot-save-path", required=True)
    a = ap.parse_args()
    slot_dir = a.slot_save_path
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
