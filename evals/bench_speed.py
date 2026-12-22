#!/usr/bin/env python3
"""Measure how fast llama-server processes and generates on this machine, to size the fixed prompt.

    python3 evals/bench_speed.py --model ~/.cache/klavis-models/Qwen3.5-9B-Q4_K_M.gguf
    python3 evals/bench_speed.py --model M.gguf --sizes 512 --long-tokens 2048 --repeats 1   # quick smoke run

The script starts its own llama-server on a free port (never 8080, 8091 or 8765), waits for /health,
measures, and always stops the server it started (normal end, error, Ctrl-C, SIGTERM). It refuses to
start when any llama-server is already running: the machine has room for one large model.

Measurements (each repeated --repeats times; the median is reported):
  prompt_processing   tokens/s for prompts of --sizes tokens of invented filler text
  generation          tokens/s for a 256-token answer after a short prompt and after the long prompt
  ttft                time to first token for the long prompt cold, then with the same prefix and a
                      new last sentence (the prompt cache in memory)
  slot_disk           save the processed long prompt with the slots API, restart the server,
                      restore, and time to first token for the same prefix with a new last sentence
  memory / load       peak resident memory of the server process (ps), model load seconds

Numbers come from the "timings" object the server puts in the last event of a streamed /completion
(prompt_n, prompt_ms, predicted_n, predicted_ms, cache_n); tokens/s is recomputed as n / (ms / 1000).
Time to first token is the client's clock from sending the request to the first event of the stream.
Every prompt starts with a token no earlier prompt of the run started with, so the cache cannot help
a "cold" run. Output: JSON (--out) with the raw numbers, and a Markdown table on stdout.
"""
import argparse
import atexit
import http.client
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
START_SH = HERE.parent / "start.sh"
DEFAULT_MODEL = "~/.cache/klavis-models/Qwen3.5-9B-Q4_K_M.gguf"
FORBIDDEN_PORTS = {8080, 8091, 8765}
# Copied from engine.py's BASE_FLAGS, which the app launches llama-server with (tests/test_bench_speed.py checks the two are in step).
SERVER_FLAGS = ["-np", "1", "--reasoning", "off", "--jinja"]
GEN_TOKENS = 256
SLOT_FILE = "bench-long.bin"


# ----------------------------------------------------------------- the server

def find_llama_servers():
    """Lines of `pgrep -fl llama-server` that are really a llama-server program (not a shell or an
    editor that merely mentions the name in its arguments)."""
    out = subprocess.run(["pgrep", "-fl", "llama-server"], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and os.path.basename(parts[1]) == "llama-server" and int(parts[0]) != os.getpid():
            found.append(line.strip())
    return found


def free_port():
    while True:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in FORBIDDEN_PORTS:
            return port


def llama_cmd(model, port, ctx, slot_dir):
    return ["llama-server", "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
            *SERVER_FLAGS, "--slot-save-path", str(slot_dir)]


class Server:
    """One child llama-server. Only this object's own process is ever signalled."""

    def __init__(self, cmd_for_port, log_path, startup_timeout=600):
        self.cmd_for_port, self.log_path, self.startup_timeout = cmd_for_port, log_path, startup_timeout
        self.proc = None
        self.port = None
        self.load_seconds = None
        atexit.register(self.stop)

    @property
    def base(self):
        return f"127.0.0.1:{self.port}"

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    def start(self):
        if self.port is None:   # a restart keeps the port, which the stop just freed
            self.port = free_port()
        self.cmd = self.cmd_for_port(self.port)
        log = open(self.log_path, "ab")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log.close()
        deadline = t0 + self.startup_timeout
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode} while loading; see {self.log_path}")
            try:
                if http_json(self.base, "GET", "/health", timeout=2)[0] == 200:
                    break
            except (OSError, http.client.HTTPException, ValueError):
                pass
            if time.monotonic() > deadline:
                raise RuntimeError(f"llama-server not ready after {self.startup_timeout} s; see {self.log_path}")
            time.sleep(0.5)
        self.load_seconds = time.monotonic() - t0
        return self.load_seconds

    def stop(self):
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


class RssSampler(threading.Thread):
    """Peak resident memory of a pid that may change (the server is restarted once), from ps."""

    def __init__(self, get_pid, interval=0.5):
        super().__init__(daemon=True)
        self.get_pid, self.interval = get_pid, interval
        self.peak_kb = 0
        self._halt = threading.Event()

    def sample(self):
        pid = self.get_pid()
        if pid:
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
            try:
                self.peak_kb = max(self.peak_kb, int(r.stdout.strip()))
            except ValueError:
                pass

    def run(self):
        while not self._halt.is_set():
            self.sample()
            self._halt.wait(self.interval)

    def finish(self):
        self._halt.set()
        if self.is_alive():
            self.join(5)
        return self.peak_kb


# ----------------------------------------------------------------- HTTP helpers

def http_json(base, method, path, body=None, timeout=3600):
    host, port = base.rsplit(":", 1)
    conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        conn.request(method, path, json.dumps(body) if body is not None else None,
                     {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        return r.status, (json.loads(data) if data else {})
    finally:
        conn.close()


def tokenize(base, text):
    status, data = http_json(base, "POST", "/tokenize", {"content": text})
    if status != 200:
        raise RuntimeError(f"/tokenize returned HTTP {status}: {data}")
    return data["tokens"]


def complete(base, tokens, n_predict):
    """One streamed /completion. Returns the client's time to first event, total time and the server's timings."""
    host, port = base.rsplit(":", 1)
    conn = http.client.HTTPConnection(host, int(port), timeout=3600)
    body = {"prompt": tokens, "n_predict": n_predict, "stream": True, "cache_prompt": True,
            "temperature": 0.7, "ignore_eos": True}
    t0 = time.monotonic()
    first, timings, n_events = None, None, 0
    try:
        conn.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"/completion returned HTTP {r.status}: {r.read()[:300]!r}")
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            if first is None:
                first = time.monotonic() - t0
            ev = json.loads(line[5:])
            n_events += 1
            if ev.get("timings"):
                timings = ev["timings"]
    finally:
        conn.close()
    if timings is None:
        raise RuntimeError("the server's stream had no timings object")
    return {"ttft_s": first, "total_s": time.monotonic() - t0, "timings": timings}


def prompt_tps(t):
    """Prompt-processing speed from the server's own counters (tokens it really processed, cache excluded)."""
    return t["prompt_n"] / (t["prompt_ms"] / 1000) if t.get("prompt_ms") else None


def gen_tps(t):
    return t["predicted_n"] / (t["predicted_ms"] / 1000) if t.get("predicted_ms") else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ----------------------------------------------------------------- the filler text

SYLLABLES = ["ba", "ko", "ri", "tu", "len", "mar", "vo", "sel", "dun", "pa", "ghi", "fro", "ne", "wix", "tor",
             "cal", "dre", "sum", "bel", "nor", "jas", "pol", "qui", "ram", "tev", "lo", "mi", "zan", "ode", "yu"]
FUNCTION_WORDS = ["the", "and", "of", "near", "after", "with", "under", "while", "often", "never", "a", "in"]


def invented_text(n_words, seed=12345):
    """Invented prose: pseudo-words from random syllables with some common function words. Not from any paper."""
    rng = random.Random(seed)
    vocab = ["".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 3))) for _ in range(3000)]
    sentences, words = [], 0
    while words < n_words:
        n = rng.randint(7, 15)
        parts = [rng.choice(FUNCTION_WORDS) if rng.random() < 0.3 else rng.choice(vocab) for _ in range(n)]
        sentences.append(" ".join(parts).capitalize() + ".")
        words += n
    return " ".join(sentences)


class Prompts:
    """Prompts of an exact token length whose first token is new to this run each time."""

    def __init__(self, base, longest):
        self.base = base
        text, self.filler = invented_text(max(2000, longest // 2)), []
        while True:
            self.filler = tokenize(base, text)
            if len(self.filler) >= longest + 64:
                break
            text += " " + invented_text(max(2000, longest // 4), seed=len(text))
        seen = []
        for t in self.filler:
            if t not in seen:
                seen.append(t)
        self.firsts = iter(seen[::-1])   # rare-ish ids first; any id of the filler is a valid token

    def fresh(self, n):
        """A prompt of n tokens that no earlier prompt of this run shares a first token with."""
        try:
            first = next(self.firsts)
        except StopIteration:
            raise RuntimeError("ran out of distinct first tokens") from None
        return [first] + self.filler[:n - 1]

    def tail(self, which):
        """A short last sentence; different texts give different tails."""
        return tokenize(self.base, f" Question {which}: which of the invented creatures sings loudest at dawn?")


# ----------------------------------------------------------------- the measurements

def measure_prompt_processing(base, prompts, sizes, repeats, log):
    out = {}
    for n in sizes:
        runs = []
        for i in range(repeats):
            r = complete(base, prompts.fresh(n), 1)
            t = r["timings"]
            runs.append({"prompt_n": t["prompt_n"], "cache_n": t.get("cache_n", 0), "prompt_ms": t["prompt_ms"],
                         "tokens_per_s": prompt_tps(t), "wall_s": r["total_s"]})
            log(f"  prompt {n}: run {i + 1}/{repeats}: {runs[-1]['tokens_per_s']:.1f} tok/s ({t['prompt_ms'] / 1000:.1f} s)")
        out[str(n)] = {"runs": runs, "median_tokens_per_s": median(r["tokens_per_s"] for r in runs),
                       "median_prompt_s": median(r["prompt_ms"] / 1000 for r in runs)}
    return out


def measure_generation(base, prompts, long_tokens, repeats, log):
    out = {}
    for name, n in (("short_prompt", 24), ("long_prompt", long_tokens)):
        runs = []
        for i in range(repeats):
            r = complete(base, prompts.fresh(n), GEN_TOKENS)
            t = r["timings"]
            runs.append({"prompt_n": t["prompt_n"], "predicted_n": t["predicted_n"], "predicted_ms": t["predicted_ms"],
                         "tokens_per_s": gen_tps(t)})
            log(f"  generation after {name}: run {i + 1}/{repeats}: {runs[-1]['tokens_per_s']:.1f} tok/s")
        out[name] = {"prompt_tokens": n, "runs": runs, "median_tokens_per_s": median(r["tokens_per_s"] for r in runs)}
    return out


def measure_ttft(base, prompts, long_tokens, repeats, log):
    cold, warm = [], []
    for i in range(repeats):
        tail_a = prompts.tail(f"a{i}")
        prefix = prompts.fresh(long_tokens - len(tail_a))   # the cold prompt is exactly long_tokens long
        a = complete(base, prefix + tail_a, 1)
        b = complete(base, prefix + prompts.tail(f"b{i}"), 1)   # same prefix, new last sentence
        for lst, r in ((cold, a), (warm, b)):
            t = r["timings"]
            lst.append({"ttft_s": r["ttft_s"], "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n", 0),
                        "prompt_ms": t["prompt_ms"]})
        log(f"  ttft run {i + 1}/{repeats}: cold {cold[-1]['ttft_s']:.1f} s, "
            f"same prefix {warm[-1]['ttft_s']:.2f} s (cache_n {warm[-1]['cache_n']})")
    return {"prompt_tokens": long_tokens, "cold": cold, "same_prefix_new_tail": warm,
            "median_cold_ttft_s": median(r["ttft_s"] for r in cold),
            "median_same_prefix_ttft_s": median(r["ttft_s"] for r in warm),
            "median_same_prefix_cache_n": median(r["cache_n"] for r in warm)}


def measure_slot_disk(server, prompts, long_tokens, slot_dir, log, sampler=None):
    """Save the processed long prompt, restart the server, restore it, ask again with a new last sentence."""
    out = {"filename": SLOT_FILE}
    tail = prompts.tail("save")
    prefix = prompts.fresh(long_tokens - len(tail))
    complete(server.base, prefix + tail, 1)
    t0 = time.monotonic()
    status, data = http_json(server.base, "POST", "/slots/0?action=save", {"filename": SLOT_FILE})
    out["save"] = {"http_status": status, "wall_s": time.monotonic() - t0, "response": data}
    if status != 200:
        raise RuntimeError(f"slot save returned HTTP {status}: {data}")
    path = Path(slot_dir) / SLOT_FILE
    out["file_bytes"] = path.stat().st_size if path.exists() else None
    log(f"  saved {out['save']['response'].get('n_saved')} tokens, {out['file_bytes']} bytes, {out['save']['wall_s']:.2f} s")
    server.stop()
    out["restart_load_seconds"] = server.start()
    t0 = time.monotonic()
    status, data = http_json(server.base, "POST", "/slots/0?action=restore", {"filename": SLOT_FILE})
    out["restore"] = {"http_status": status, "wall_s": time.monotonic() - t0, "response": data}
    if status != 200:
        raise RuntimeError(f"slot restore returned HTTP {status}: {data}")
    r = complete(server.base, prefix + prompts.tail("restored"), 1)
    t = r["timings"]
    out["after_restore"] = {"ttft_s": r["ttft_s"], "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n", 0),
                            "prompt_ms": t["prompt_ms"]}
    log(f"  restored in {out['restore']['wall_s']:.2f} s; ttft {r['ttft_s']:.2f} s (cache_n {out['after_restore']['cache_n']})")
    return out


def llama_version(binary="llama-server"):
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"unknown ({e})"


def run_bench(server, a, slot_dir, log, save=lambda res: None):
    """Start the server, run every measurement, always stop the server. Returns the result dict.
    `save` is called with the results after every section, so an interrupted run keeps what it measured."""
    res = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": str(a.model),
           "ctx": a.ctx, "repeats": a.repeats, "sizes": a.sizes, "long_tokens": a.long_tokens,
           "llama_server_version": llama_version(), "errors": {}}
    sampler = RssSampler(lambda: server.pid)
    try:
        try:
            res["model_bytes"] = os.path.getsize(a.model)
        except OSError:
            res["model_bytes"] = None
        log(f"starting llama-server on a free port (model {Path(a.model).name}, ctx {a.ctx})")
        res["load_seconds"] = server.start()
        res["command"] = server.cmd
        res["port"] = server.port
        sampler.sample()   # a short run can end before the thread has taken a reading of its own
        sampler.start()
        log(f"  loaded in {res['load_seconds']:.1f} s; port {server.port}")
        status, props = http_json(server.base, "GET", "/props")
        res["props"] = {k: props.get(k) for k in ("model_alias", "model_path", "build_info", "total_slots")} if status == 200 else None
        prompts = Prompts(server.base, max(max(a.sizes), a.long_tokens))
        sections = [
            ("prompt_processing", lambda: measure_prompt_processing(server.base, prompts, a.sizes, a.repeats, log)),
            ("generation", lambda: measure_generation(server.base, prompts, a.long_tokens, a.repeats, log)),
            ("ttft", lambda: measure_ttft(server.base, prompts, a.long_tokens, a.repeats, log)),
            ("slot_disk", lambda: measure_slot_disk(server, prompts, a.long_tokens, slot_dir, log)),
        ]
        for name, fn in sections:
            log(f"measuring {name}")
            try:
                res[name] = fn()
            except Exception as e:   # one failed section must not lose the others; KeyboardInterrupt still propagates
                res["errors"][name] = f"{type(e).__name__}: {e}"
                log(f"  {name} FAILED: {res['errors'][name]}")
            save(res)
    finally:
        peak = sampler.finish()
        res["peak_rss_mb"] = round(peak / 1024, 1) if peak else None
        server.stop()
        save(res)
    return res


# ----------------------------------------------------------------- output

def f1(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def markdown(res):
    rows = [("model load", f"{f1(res.get('load_seconds'))} s", Path(res["model"]).name)]
    for n, d in (res.get("prompt_processing") or {}).items():
        rows.append((f"prompt processing, {n} tokens", f"{f1(d['median_tokens_per_s'])} tok/s",
                     f"{f1(d['median_prompt_s'])} s per prompt"))
    g = res.get("generation") or {}
    for k, label in (("short_prompt", "after a short prompt"), ("long_prompt", "after the long prompt")):
        if k in g:
            rows.append((f"generation, 256 tokens, {label}", f"{f1(g[k]['median_tokens_per_s'])} tok/s",
                         f"prompt {g[k]['prompt_tokens']} tokens"))
    t = res.get("ttft")
    if t:
        rows.append((f"time to first token, {t['prompt_tokens']} tokens, cold", f"{f1(t['median_cold_ttft_s'], 2)} s", ""))
        rows.append((f"time to first token, same prefix, new last sentence", f"{f1(t['median_same_prefix_ttft_s'], 2)} s",
                     f"prompt cache in memory, {f1(t['median_same_prefix_cache_n'], 0)} tokens reused"))
    s = res.get("slot_disk")
    if s:
        mb = s["file_bytes"] / 1e6 if s.get("file_bytes") is not None else None
        rows.append(("slot save to disk", f"{f1(s['save']['wall_s'], 2)} s", f"file {f1(mb)} MB, {s['save']['response'].get('n_saved')} tokens"))
        rows.append(("slot restore from disk", f"{f1(s['restore']['wall_s'], 2)} s", f"after a restart (load {f1(s.get('restart_load_seconds'))} s)"))
        rows.append(("time to first token after restore", f"{f1(s['after_restore']['ttft_s'], 2)} s",
                     f"{s['after_restore']['cache_n']} tokens reused from disk"))
    rows.append(("peak resident memory of the server", f"{f1(res.get('peak_rss_mb'), 0)} MB", "ps rss, sampled every 0.5 s"))
    out = ["| Measurement | Result (median) | Detail |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    for name, err in res.get("errors", {}).items():
        out.append(f"| {name} | FAILED | {err} |")
    return "\n".join(out)


def main(argv=None, running_servers=find_llama_servers, make_cmd=llama_cmd):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="GGUF file (default: the 9B start.sh uses)")
    ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--sizes", type=lambda s: [int(x) for x in s.split(",")], default=[2048, 8192, 16384, 32768],
                    help="prompt sizes in tokens for the prompt-processing speed")
    ap.add_argument("--long-tokens", type=int, default=16384, help="the long prompt of the generation, cache and disk tests")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", help="JSON output (default results/bench/<model>-<time>.json)")
    a = ap.parse_args(argv)
    a.model = os.path.expanduser(a.model)

    others = running_servers()
    if others:
        print("REFUSED: a llama-server is already running, and this machine has room for one large model:\n  "
              + "\n  ".join(others), file=sys.stderr)
        return 3
    if not Path(a.model).is_file():
        print(f"model file not found: {a.model}", file=sys.stderr)
        return 2
    if max(a.sizes + [a.long_tokens]) + GEN_TOKENS + 64 > a.ctx:
        print(f"--ctx {a.ctx} is too small for the largest prompt plus the {GEN_TOKENS}-token answer", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else Path("results/bench") / (
        Path(a.model).stem + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so the finally below runs and the child is stopped
    log = lambda m: print(m, file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix="bench-slots-") as slot_dir:
        server = Server(lambda port: make_cmd(a.model, port, a.ctx, slot_dir), out.with_suffix(".server.log"))
        res = run_bench(server, a, slot_dir, log, lambda r: out.write_text(json.dumps(r, indent=2)))
    print(markdown(res))
    print(f"\nraw numbers: {out}", file=sys.stderr)
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
