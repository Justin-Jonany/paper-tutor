"""start.sh's arguments: which flags reach llama-server and tutor.py. llama-server and uv are small stand-ins that
record what they were given; the model files are the smallest valid GGUF."""
import json
import os
import struct
import subprocess
import sys

import pytest

from conftest import ROOT, free_port

START = ROOT / "start.sh"

FAKE_LLAMA = f"""#!{sys.executable}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
open({{log!r}}, "w").write(json.dumps(sys.argv[1:]))
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""
FAKE_UV = f"""#!{sys.executable}
import json, sys
open({{log!r}}, "w").write(json.dumps(sys.argv[1:]))
sys.exit(1)
"""


def tiny_gguf(path):
    """A GGUF with no tensors and no metadata: valid for start.sh's size check."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(64))


@pytest.fixture
def rig(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    llama_log, uv_log = tmp_path / "llama.json", tmp_path / "uv.json"
    for name, body, log in (("llama-server", FAKE_LLAMA, llama_log), ("uv", FAKE_UV, uv_log)):
        f = bin_dir / name
        f.write_text(body.replace("{log!r}", repr(str(log))))
        f.chmod(0o755)
    tiny_gguf(tmp_path / "home" / ".cache" / "klavis-models" / "Qwen3.5-9B-Q4_K_M.gguf")
    tiny_gguf(tmp_path / "models" / "Qwen3.8-27B-UD-IQ3_S.gguf")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"),
           "MODELS_DIR": str(tmp_path / "models"), "DATA_DIR": str(tmp_path / "data"),
           "LLAMA_PORT": str(free_port()), "TUTOR_PORT": str(free_port())}
    env.pop("FIXED_LIMIT", None)

    def run(*args, extra_env=None, draft=True):
        llama_log.unlink(missing_ok=True)
        uv_log.unlink(missing_ok=True)
        if draft:
            tiny_gguf(tmp_path / "models" / "mtp-Qwen3.8-27B-Q4_0.gguf")
        r = subprocess.run(["bash", str(START), "--no-open", *args], env={**env, **(extra_env or {})},
                           capture_output=True, text=True, timeout=60)
        read = lambda p: json.loads(p.read_text()) if p.exists() else None
        return r, read(llama_log), read(uv_log)
    return run


def test_the_27b_starts_with_its_draft_model_unless_told_not_to(rig):
    r, llama, _ = rig("27b")
    assert "--spec-type" in llama and llama[llama.index("--spec-type") + 1] == "draft-mtp" and "-md" in llama, r.stderr
    r, llama, _ = rig("27b", "--mtp")   # still accepted
    assert "--spec-type" in llama
    r, llama, _ = rig("27b", "--no-mtp")
    assert "--spec-type" not in llama and "-md" not in llama, r.stderr


def test_the_27b_without_its_draft_file_says_how_to_start_without_it(rig):
    r, llama, _ = rig("27b", draft=False)
    assert r.returncode == 1 and "start with --no-mtp" in r.stderr and llama is None


def test_the_9b_has_no_draft_model_and_asking_for_one_is_an_error(rig):
    r, llama, _ = rig()
    assert "--spec-type" not in llama
    r, llama, _ = rig("--no-mtp")   # nothing to turn off, not an error
    assert "--spec-type" not in llama
    r, llama, _ = rig("--mtp")
    assert r.returncode == 2 and "--mtp needs the 27B" in r.stderr and llama is None


def test_the_fixed_prompt_limit_is_passed_to_the_app_by_flag_or_env(rig):
    _, _, uv = rig("--fixed-limit", "6000")
    assert uv[-3:-1] == ["--fixed-limit", "6000"] and uv[-1] == "--quiet"
    _, _, uv = rig(extra_env={"FIXED_LIMIT": "12000"})
    assert "--fixed-limit" in uv and uv[uv.index("--fixed-limit") + 1] == "12000"
    _, _, uv = rig("--fixed-limit", "6000", extra_env={"FIXED_LIMIT": "12000"})
    assert uv[uv.index("--fixed-limit") + 1] == "6000"   # the flag wins
    _, _, uv = rig()
    assert "--fixed-limit" not in uv   # the app's own default


def test_a_fixed_limit_that_is_not_a_number_is_refused(rig):
    r, llama, _ = rig("--fixed-limit", "lots")
    assert r.returncode == 2 and "whole number" in r.stderr and llama is None


def test_help_lists_the_options():
    r = subprocess.run(["bash", str(START), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "--no-mtp" in r.stdout and "--fixed-limit N" in r.stdout
