"""start.sh's arguments: which flags reach tutor.py. `llama-server` and `uv` are small stand-ins that record what
they were given (the app, not start.sh, launches llama-server now, so only its presence matters here); the model files
are the smallest valid GGUF."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT, free_port

START = ROOT / "start.sh"

FAKE_LLAMA = f"""#!{sys.executable}
import sys
sys.exit(1)   # start.sh must never run it: the app does
"""
# Records its arguments, then either exits at once (no canned answers) or plays the app: it listens on --port and
# answers GET /api/models with the next body of the list in $CANNED_MODELS (the last one again and again), and ends
# 0.5 s after the last body was served, the way an app being stopped would.
FAKE_UV = f"""#!{sys.executable}
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
log = LOG
open(log, "w").write(json.dumps(args))
if not os.environ.get("CANNED_MODELS"):
    sys.exit(1)
seq = json.load(open(os.environ["CANNED_MODELS"]))
served = [0]
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        last = False
        if self.path == "/api/models":
            body = json.dumps(seq[min(served[0], len(seq) - 1)]).encode()
            served[0] += 1
            open(log + ".served", "w").write(str(served[0]))
            last = served[0] >= len(seq) and len(seq) > 1 or len(seq) == 1
        else:
            body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if last and os.environ.get("CANNED_EXIT", "1") == "1":
            threading.Timer(0.5, lambda: os._exit(0)).start()
    def log_message(self, *a):
        pass
HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), H).serve_forever()
"""


@pytest.fixture
def rig(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv_log = tmp_path / "uv.json"
    # pgrep too: start.sh prints what it finds, and another process's command line (with any word in it) must not
    # end up in the output these tests read.
    for name, body in (("llama-server", FAKE_LLAMA), ("uv", FAKE_UV.replace("LOG", repr(str(uv_log)))),
                       ("pgrep", "#!/bin/sh\nexit 1\n")):
        f = bin_dir / name
        f.write_text(body)
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"),
           "MODELS_DIR": str(tmp_path / "models"), "DATA_DIR": str(tmp_path / "data"),
           "LLAMA_PORT": str(free_port()), "TUTOR_PORT": str(free_port())}
    env.pop("FIXED_LIMIT", None)

    def run(*args, extra_env=None):
        uv_log.unlink(missing_ok=True)
        Path(str(uv_log) + ".served").unlink(missing_ok=True)
        r = subprocess.run(["bash", str(START), "--no-open", *args], env={**env, **(extra_env or {})},
                           capture_output=True, text=True, timeout=60)
        return r, (json.loads(uv_log.read_text()) if uv_log.exists() else None)
    run.env = env

    def canned(*bodies, **extra):
        """The /api/models bodies the stand-in app serves, one per request."""
        f = tmp_path / "canned.json"
        f.write_text(json.dumps(list(bodies)))
        return {"CANNED_MODELS": str(f), **extra}
    run.canned = canned
    run.served = lambda: int(Path(str(uv_log) + ".served").read_text())
    return run


def models_body(loaded=None, loading=None, draft=False, vision=False, reason="", log=(), message="", note=""):
    """What GET /api/models says, with the 27B as the model asked for."""
    entry = {"id": "27b", "label": "Slower, better (27B)", "reason": reason, "log": list(log),
             "features": {"draft": {"on": draft, "note": note}, "vision": {"on": vision, "note": ""}}}
    return {"loaded": loaded, "loading": loading, "message": message, "models": [entry]}


def flag(args, name):
    return args[args.index(name) + 1]


def test_the_app_is_started_with_the_model_the_ports_and_the_folders(rig):
    r, uv = rig("27b")
    assert flag(uv, "--model") == "27b" and flag(uv, "--llama-port") == rig.env["LLAMA_PORT"]
    assert flag(uv, "--port") == rig.env["TUTOR_PORT"] and flag(uv, "--models-dir") == rig.env["MODELS_DIR"]
    assert flag(uv, "--ctx") == "40960" and "--engine" not in uv   # no engine URL: the app launches its own
    r, uv = rig()
    assert flag(uv, "--model") == "9b"
    r, uv = rig(extra_env={"CTX": "20000"})
    assert flag(uv, "--ctx") == "20000"


def test_the_27b_keeps_its_draft_model_unless_told_not_to(rig):
    _, uv = rig("27b")
    assert "--no-draft" not in uv
    _, uv = rig("27b", "--mtp")   # still accepted
    assert "--no-draft" not in uv
    _, uv = rig("27b", "--no-mtp")
    assert "--no-draft" in uv


def test_the_9b_has_no_draft_model_and_asking_for_one_is_an_error(rig):
    _, uv = rig("--no-mtp")   # nothing to turn off, not an error
    assert uv is not None and "--no-draft" not in uv
    r, uv = rig("--mtp")
    assert r.returncode == 2 and "--mtp needs the 27B" in r.stderr and uv is None


def test_the_fixed_prompt_limit_is_passed_to_the_app_by_flag_or_env(rig):
    _, uv = rig("--fixed-limit", "6000")
    assert uv[-3:-1] == ["--fixed-limit", "6000"] and uv[-1] == "--quiet"
    _, uv = rig(extra_env={"FIXED_LIMIT": "12000"})
    assert flag(uv, "--fixed-limit") == "12000"
    _, uv = rig("--fixed-limit", "6000", extra_env={"FIXED_LIMIT": "12000"})
    assert flag(uv, "--fixed-limit") == "6000"   # the flag wins
    _, uv = rig()
    assert "--fixed-limit" not in uv   # the app's own default


def test_the_context_mode_is_passed_to_the_app_and_a_wrong_one_is_refused(rig):
    _, uv = rig("--context", "auto")
    assert flag(uv, "--context") == "auto"
    _, uv = rig()
    assert "--context" not in uv   # the app's own default
    r, uv = rig("--context", "short")
    assert r.returncode == 2 and "--context needs" in r.stderr and uv is None


def test_the_engine_cache_limit_is_passed_to_the_app_by_flag_or_env(rig):
    _, uv = rig("--engine-cache-mib", "0")
    assert flag(uv, "--engine-cache-mib") == "0"   # 0 is a value: it turns the cache off
    _, uv = rig("--engine-cache-mib", "default")
    assert flag(uv, "--engine-cache-mib") == "default"   # the app turns this into "pass nothing to llama-server"
    _, uv = rig(extra_env={"ENGINE_CACHE_MIB": "default"})
    assert flag(uv, "--engine-cache-mib") == "default"
    _, uv = rig(extra_env={"ENGINE_CACHE_MIB": "2048"})
    assert flag(uv, "--engine-cache-mib") == "2048"
    _, uv = rig("--engine-cache-mib", "512", extra_env={"ENGINE_CACHE_MIB": "2048"})
    assert flag(uv, "--engine-cache-mib") == "512"   # the flag wins
    _, uv = rig()
    assert "--engine-cache-mib" not in uv   # nothing passed: the app's own default (off)


def test_an_engine_cache_limit_that_is_not_a_number_is_refused(rig):
    r, uv = rig("--engine-cache-mib", "lots")
    assert r.returncode == 2 and "whole number" in r.stderr and uv is None


def test_a_fixed_limit_that_is_not_a_number_is_refused(rig):
    r, uv = rig("--fixed-limit", "lots")
    assert r.returncode == 2 and "whole number" in r.stderr and uv is None


def test_a_busy_llama_port_is_refused_before_anything_starts(rig):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        r, uv = rig(extra_env={"LLAMA_PORT": str(s.getsockname()[1])})
    assert r.returncode == 1 and "already in use" in r.stderr and "never stop processes I did not start" in r.stderr and uv is None


def test_without_llama_server_on_the_path_it_says_how_to_get_it(rig, tmp_path):
    (tmp_path / "bin" / "llama-server").unlink()
    r, uv = rig(extra_env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"})
    assert r.returncode == 1 and "llama-server not found" in r.stderr and uv is None


def test_help_lists_the_options():
    r = subprocess.run(["bash", str(START), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--no-mtp" in r.stdout and "--fixed-limit N" in r.stdout and "--engine-cache-mib N" in r.stdout and "model menu" in r.stdout


# ---- the context folder ---------------------------------------------------------------------
def test_a_context_dir_that_does_not_exist_is_refused_before_anything_starts(rig, tmp_path):
    r, uv = rig("--context-dir", str(tmp_path / "nowhere"))
    assert r.returncode == 1 and "no such folder" in r.stderr and str(tmp_path / "nowhere") in r.stderr
    assert uv is None, "uv was run although the context folder is missing"


def test_search_by_meaning_can_be_turned_off_and_is_reported(rig):
    _, uv = rig()
    assert "--meaning-search" not in uv   # on is the app's own default
    _, uv = rig("--no-meaning-search")
    assert flag(uv, "--meaning-search") == "off"
    body = {**models_body(loaded="27b"), "search": {"meaning": "off", "why": "missing: a file"}}
    r, _ = rig("27b", extra_env=rig.canned(body))
    assert "search by meaning: off (missing: a file)" in r.stdout


# ---- "ready" means the model is loaded ----------------------------------------------------------
def test_ready_is_printed_only_after_the_model_is_loaded_and_says_what_was_loaded(rig):
    env = rig.canned(models_body(loading="27b"), models_body(loading="27b"), models_body(loaded="27b", draft=True))
    r, uv = rig("27b", extra_env=env)
    assert r.returncode == 0, r.stderr
    assert rig.served() == 3, "ready was printed before the app said the model had loaded"
    assert "ready after" in r.stdout and "loaded: Slower, better (27B); draft model: on; pictures: off" in r.stdout
    assert r.stdout.index("loaded: Slower") < r.stdout.index("ready after") and "WARNING" not in r.stdout


def test_a_model_that_failed_to_load_gives_the_reason_and_the_log_and_exit_1(rig):
    env = rig.canned(models_body(loading="27b"), models_body(reason="llama-server stopped with exit code 3 before it was ready",
                                                              log=["error: failed to load model", "last line"]))
    r, uv = rig("27b", extra_env=env)
    assert r.returncode == 1 and "ready" not in r.stdout
    assert "the 27b model is not loaded: llama-server stopped with exit code 3" in r.stderr
    assert "    error: failed to load model" in r.stderr and "    last line" in r.stderr and "stopping" in r.stderr
    assert "stopped what this script started" in r.stdout


def test_a_model_the_app_refused_gives_the_apps_message(rig):
    r, _ = rig("27b", extra_env=rig.canned(models_body(message="Slower, better (27B) needs about 20 GB. It would not fit.")))
    assert r.returncode == 1 and "would not fit" in r.stderr and "ready" not in r.stdout


def test_a_model_still_loading_at_the_time_limit_is_given_up_on(rig):
    r, _ = rig("27b", extra_env=rig.canned(models_body(loading="27b"), CANNED_EXIT="0", READY_TIMEOUT="2"))
    assert r.returncode == 1 and "still loading after" in r.stderr and "ready" not in r.stdout


def test_a_draft_model_that_was_asked_for_but_is_off_is_said_plainly(rig):
    note = "The draft model is not used, so answers will be slower: missing: /models/mtp.gguf"
    r, _ = rig("27b", extra_env=rig.canned(models_body(loaded="27b", draft=False, vision=True, note=note)))
    assert r.returncode == 0
    assert "draft model: off" in r.stdout and "pictures: on" in r.stdout and "draft model: on" not in r.stdout
    assert "WARNING: the draft model was asked for but is NOT used" in r.stdout and "missing: /models/mtp.gguf" in r.stdout
    r, _ = rig("27b", "--no-mtp", extra_env=rig.canned(models_body(loaded="27b")))
    assert "draft model: off" in r.stdout and "WARNING" not in r.stdout   # not asked for, nothing to warn about
