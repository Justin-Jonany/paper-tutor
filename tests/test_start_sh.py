"""start.sh's arguments: which flags reach tutor.py. `llama-server` and `uv` are small stand-ins that record what
they were given (the app, not start.sh, launches llama-server now, so only its presence matters here); the model files
are the smallest valid GGUF."""
import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT, free_port

START = ROOT / "start.sh"

FAKE_LLAMA = f"""#!{sys.executable}
import sys
sys.exit(1)   # start.sh must never run it: the app does
"""
FAKE_UV = f"""#!{sys.executable}
import json, sys
open({{log!r}}, "w").write(json.dumps(sys.argv[1:]))
sys.exit(1)
"""


@pytest.fixture
def rig(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv_log = tmp_path / "uv.json"
    for name, body in (("llama-server", FAKE_LLAMA), ("uv", FAKE_UV.replace("{log!r}", repr(str(uv_log))))):
        f = bin_dir / name
        f.write_text(body)
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"),
           "MODELS_DIR": str(tmp_path / "models"), "DATA_DIR": str(tmp_path / "data"),
           "LLAMA_PORT": str(free_port()), "TUTOR_PORT": str(free_port())}
    env.pop("FIXED_LIMIT", None)

    def run(*args, extra_env=None):
        uv_log.unlink(missing_ok=True)
        r = subprocess.run(["bash", str(START), "--no-open", *args], env={**env, **(extra_env or {})},
                           capture_output=True, text=True, timeout=60)
        return r, (json.loads(uv_log.read_text()) if uv_log.exists() else None)
    run.env = env
    return run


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
    assert r.returncode == 0 and "--no-mtp" in r.stdout and "--fixed-limit N" in r.stdout and "model menu" in r.stdout
