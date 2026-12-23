"""The model manager (engine.py) and the model endpoints of tutor.py (plan test U10), with a stand-in `llama-server`
(tests/stand_in_llama.py) whose behaviour each test sets per model file. No real model or llama-server is started."""
import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time

import pytest

import engine
from conftest import PAPER_ID, ROOT, free_port
from fake_engine import FakeEngine
from standin import StandIn, alive, tiny_gguf, wait_for
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (srv is a fixture)

F9, F27, D27, V27 = "Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.8-27B-UD-IQ3_S.gguf", "mtp-Qwen3.8-27B-Q4_0.gguf", "mmproj-Qwen3.8-27B-F16.gguf"
V9 = "mmproj-Qwen3.5-9B-F16.gguf"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    s = StandIn(tmp_path / "rig")
    monkeypatch.setenv("STAND_IN_DIR", str(s.ctl))
    yield s
    s.close()


@pytest.fixture
def make(rig, tmp_path):
    """A factory for managers on the rig's stand-in; each is shut down at the end."""
    made = []

    def build(**kw):
        opts = dict(dirs={"models": rig.models, "cache": rig.cache}, port=free_port(), data_dir=tmp_path / "data",
                    log_dir=tmp_path / "logs", binary=str(rig.bin / "llama-server"), poll=0.05,
                    health_timeout=10, stop_timeout=5, memory=lambda: 64 * engine.GB)
        opts.update(kw)
        m = engine.ModelManager(engine.REGISTRY, **opts)
        made.append(m)
        return m
    yield build
    for m in made:
        m.shutdown()


def entry(m, mid):
    return next(e for e in m.describe()["models"] if e["id"] == mid)


def wait_loaded(m, mid, timeout=20):
    assert wait_for(lambda: m.describe()["loaded"] == mid and not m.describe()["loading"], timeout), m.describe()


def wait_failed(m, mid, timeout=20):
    assert wait_for(lambda: entry(m, mid)["state"] == "failed" and not m.describe()["loading"], timeout), m.describe()


def engine_says(port):
    """The text the engine at `port` answers to a question, read from its stream."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}),
              {"Content-Type": "application/json"})
    text = ""
    for line in c.getresponse().read().decode().splitlines():
        if line.startswith("data: {"):
            for ch in json.loads(line[6:]).get("choices", []):
                text += ch["delta"].get("content") or ""
    c.close()
    return text


# ---- the rig itself ------------------------------------------------------------------
def test_closing_the_rig_ends_a_stand_in_left_behind_and_only_a_stand_in(tmp_path):
    rig = StandIn(tmp_path / "rig")
    env = rig.env
    orphan = subprocess.Popen([str(rig.bin / "llama-server"), "-m", F9, "--port", str(free_port())], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)   # not registered with the rig
    bystander = subprocess.Popen(["sleep", "60"])   # a pid file that now names some other program
    try:
        assert wait_for(lambda: rig.pid(F9) == orphan.pid)
        (rig.ctl / "stale.gguf.pid").write_text(str(bystander.pid))
        (rig.ctl / "stale.gguf.args").write_text(json.dumps(["-m", "stale.gguf"]))
        rig.close()
        assert orphan.wait(timeout=10) == -signal.SIGKILL
        assert bystander.poll() is None, "close() killed a process that is not the stand-in"
    finally:
        for p in (orphan, bystander):
            if p.poll() is None:
                p.kill()
            p.wait()


# ---- switching ----------------------------------------------------------------------
def test_a_switch_stops_the_old_child_starts_the_new_one_and_it_answers(rig, make):
    m = make()
    assert m.select("9b") is True
    wait_loaded(m, "9b")
    old = rig.pid(F9)
    assert alive(old) and "Qwen3.5-9B" in engine_says(m.port)
    assert m.select("27b") is True
    wait_loaded(m, "27b")
    new = rig.pid(F27)
    assert wait_for(lambda: not alive(old), 5), "the old child is still running"
    assert alive(new)
    assert "Qwen3.8-27B" in engine_says(m.port)   # the port now belongs to the new model
    assert m.describe()["models"][0]["state"] == "available" and entry(m, "27b")["state"] == "loaded"
    assert m.current() == {"id": "27b", "label": "Slower, better (27B)"}


def test_the_flags_are_the_ones_start_sh_used_and_the_files_each_model_has(rig, make):
    m = make(ctx=30000)
    m.select("9b")
    wait_loaded(m, "9b")
    a = rig.args(F9)
    assert a[:2] == ["-m", str(rig.cache / F9)] and a[a.index("--port") + 1] == str(m.port)
    assert a[a.index("--host") + 1] == "127.0.0.1"   # never reachable from other machines
    # five slots on one shared window: each may use the chat's 30000, the tables have 24576 beside a full chat
    assert a[a.index("-c") + 1] == "54576" and a[a.index("-np") + 1] == "5" and "--jinja" in a
    assert a[a.index("--kv-unified-per-slot") + 1] == "30000" and "--kv-unified" in a and "--no-cache-idle-slots" in a
    assert m.table_slots() == 4 and m.table_room() == 24576
    assert a[a.index("--reasoning") + 1] == "off" and a[a.index("--mmproj") + 1] == str(rig.cache / V9)
    assert "-md" not in a and m.loaded_has_vision()
    m.select("27b")
    wait_loaded(m, "27b")
    a = rig.args(F27)
    assert a[a.index("--spec-type") + 1] == "draft-mtp" and a[a.index("-md") + 1] == str(rig.models / D27)
    assert a[a.index("-np") + 1] == "1" and a[a.index("-c") + 1] == "30000" and "--kv-unified" not in a
    assert m.table_slots() == 0 and m.table_room() is None
    assert "--mmproj" not in a, "the 27B's vision file is not loaded by default"
    assert not m.loaded_has_vision() and entry(m, "27b")["features"] == {"draft": {"on": True, "note": ""}, "vision": {"on": False, "note": ""}}


def test_selecting_the_loaded_model_changes_nothing(rig, make):
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    pid = rig.pid(F9)
    assert m.select("9b") is False
    assert rig.pid(F9) == pid and alive(pid) and m.describe()["loaded"] == "9b"


def test_a_second_switch_while_one_is_loading_is_refused_but_the_same_one_is_not(rig, make):
    rig.mode(F27, "gate")
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    m.select("27b")
    assert entry(m, "27b")["state"] == "loading" and isinstance(entry(m, "27b")["elapsed"], int)
    assert m.select("27b") is False
    with pytest.raises(engine.Refused) as e:
        m.select("9b")
    assert e.value.status == 409 and e.value.code == "switching"
    with pytest.raises(engine.NoModel, match="still loading"):
        m.check_ready()
    rig.go(F27)
    wait_loaded(m, "27b")


def test_the_registry_is_data_a_third_model_is_one_more_entry(rig, make, tmp_path):
    third = {**engine.REGISTRY[0], "id": "tiny", "label": "Tiny", "file": "tiny.gguf", "vision": None}
    tiny_gguf(rig.cache / "tiny.gguf")
    m = engine.ModelManager([*engine.REGISTRY, third], dirs={"models": rig.models, "cache": rig.cache}, port=free_port(),
                            data_dir=tmp_path, log_dir=tmp_path / "logs", binary=str(rig.bin / "llama-server"),
                            poll=0.05, memory=lambda: 64 * engine.GB)
    try:
        assert [e["id"] for e in m.describe()["models"]] == ["9b", "27b", "tiny"]
        m.select("tiny")
        wait_loaded(m, "tiny")
        assert "--mmproj" not in rig.args("tiny.gguf")
    finally:
        m.shutdown()


# ---- files ----------------------------------------------------------------------------
def test_a_missing_model_file_is_unavailable_with_the_reason_and_cannot_be_selected(rig, make):
    (rig.models / F27).unlink()
    m = make()
    e = entry(m, "27b")
    assert e["state"] == "unavailable" and "missing" in e["reason"] and F27 in e["reason"]
    with pytest.raises(engine.Refused) as r:
        m.select("27b")
    assert r.value.status == 409 and r.value.code == "unavailable" and F27 in str(r.value)
    assert rig.pid(F27) is None and m.describe()["loaded"] is None


def test_a_cut_off_or_foreign_file_is_unavailable(rig, make):
    # one tensor of 1000 floats announced, none on disk
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 1) + b"a" + struct.pack("<IQIQ", 1, 1000, 0, 0)
    (rig.models / F27).write_bytes(head)
    (rig.cache / F9).write_bytes(b"not a model at all")
    m = make()
    assert "incomplete GGUF" in entry(m, "27b")["reason"]
    assert "not a GGUF file" in entry(m, "9b")["reason"]
    assert entry(m, "9b")["state"] == entry(m, "27b")["state"] == "unavailable"


def test_a_missing_draft_or_vision_file_only_drops_that_feature_and_says_so(rig, make):
    (rig.models / D27).unlink()
    (rig.cache / V9).unlink()
    m = make()
    d = entry(m, "27b")
    assert d["state"] == "available" and d["features"]["draft"]["on"] is False and "draft model is not used" in d["features"]["draft"]["note"]
    assert entry(m, "9b")["features"]["vision"]["on"] is False and "missing" in entry(m, "9b")["features"]["vision"]["note"]
    m.select("27b")
    wait_loaded(m, "27b")
    assert "-md" not in rig.args(F27) and "--spec-type" not in rig.args(F27)
    assert entry(m, "27b")["features"]["draft"]["on"] is False


def test_no_draft_turns_the_draft_model_off_for_every_model(rig, make):
    m = make(use_draft=False)
    m.select("27b")
    wait_loaded(m, "27b")
    assert "-md" not in rig.args(F27) and entry(m, "27b")["features"]["draft"] == {"on": False, "note": ""}


def test_the_engine_cache_is_off_by_default_and_the_limit_is_passed_when_set(rig, make):
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    a = rig.args(F9)
    assert a[a.index("--cache-ram") + 1] == "0"   # the default: the saved paper states do its work
    ident = m.state_identity()
    m2 = make(cache_mib="default")
    m2.select("9b")
    wait_loaded(m2, "9b")
    assert "--cache-ram" not in rig.args(F9)   # "default" passes nothing: llama-server's own default applies
    assert m2.state_identity() == ident   # the saved paper states stay valid when the option changes
    m3 = make(cache_mib=2048)
    m3.select("27b")
    wait_loaded(m3, "27b")
    a = rig.args(F27)
    assert a[a.index("--cache-ram") + 1] == "2048"


@pytest.mark.parametrize("bad", [-1, "lots", "1.5", "", 131073, "defaults"])
def test_a_bad_engine_cache_limit_is_refused(make, bad):
    with pytest.raises(ValueError):
        make(cache_mib=bad)


def test_tutor_refuses_a_bad_engine_cache_limit_before_starting_anything():
    for bad in ("-1", "lots", "131073", "defaults"):
        r = subprocess.run([sys.executable, str(ROOT / "tutor.py"), "--engine-cache-mib", bad],
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 2 and "--engine-cache-mib needs" in r.stderr, (bad, r.stderr)
    r = subprocess.run([sys.executable, str(ROOT / "tutor.py"), "--engine", "http://127.0.0.1:1", "--engine-cache-mib", "0"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "cannot be used with --engine" in r.stderr


# ---- failures -------------------------------------------------------------------------
def test_a_start_that_fails_reports_why_and_the_previous_model_is_back(rig, make):
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    first = rig.pid(F9)
    rig.mode(F27, "exit")
    m.select("27b")
    wait_failed(m, "27b")
    wait_loaded(m, "9b")
    e = entry(m, "27b")
    assert "exit code 3" in e["reason"] and any("failed to load model" in l for l in e["log"])
    assert "Fast (9B) is loaded again" in m.describe()["message"]
    assert rig.pid(F9) != first and alive(rig.pid(F9)) and "Qwen3.5-9B" in engine_says(m.port)
    assert not alive(first)


def test_each_model_has_its_own_log_cut_at_that_models_start_and_a_failure_reads_the_right_one(rig, make, tmp_path):
    logs = tmp_path / "logs"
    rig.mode(F9, "exit")
    m = make()
    m.select("9b")
    wait_failed(m, "9b")
    assert "failed to load model" in (logs / "llama-9b.log").read_text()
    rig.mode(F9, "")
    m.select("9b")
    wait_loaded(m, "9b")
    assert "failed to load model" not in (logs / "llama-9b.log").read_text()   # cut at the start of that model
    rig.mode(F27, "exit")
    m.select("27b")
    wait_failed(m, "27b")
    wait_loaded(m, "9b")   # the failed switch went back to the 9B
    assert any("failed to load model" in l for l in entry(m, "27b")["log"])   # read from the 27B's own log
    assert "failed to load model" in (logs / "llama-27b.log").read_text()
    assert "failed to load model" not in (logs / "llama-9b.log").read_text()
    assert not (logs / "llama.log").exists()


def test_a_model_that_never_becomes_healthy_fails_after_the_wait_and_is_stopped(rig, make):
    m = make(health_timeout=1.0)
    m.select("9b")
    wait_loaded(m, "9b")
    rig.mode(F27, "never")
    m.select("27b")
    wait_failed(m, "27b")
    assert "not ready after 1 s" in entry(m, "27b")["reason"]
    assert not alive(rig.pid(F27)), "the child that never got healthy was left running"
    wait_loaded(m, "9b")


def test_when_the_previous_model_cannot_come_back_either_nothing_is_loaded_and_chat_says_so(rig, make):
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    rig.mode(F27, "exit")
    rig.mode(F9, "exit")
    m.select("27b")
    wait_failed(m, "9b")
    d = m.describe()
    assert d["loaded"] is None and entry(m, "27b")["state"] == "failed" and "No model is loaded" in d["message"]
    with pytest.raises(engine.NoModel, match="No model is loaded"):
        m.check_ready()


def test_a_first_load_that_fails_leaves_no_model_loaded(rig, make):
    rig.mode(F9, "exit")
    m = make()
    m.select("9b")
    wait_failed(m, "9b")
    assert m.describe()["loaded"] is None and "could not be loaded" in m.describe()["message"]


def test_a_model_program_that_dies_on_its_own_is_no_longer_loaded(rig, make):
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    os.kill(rig.pid(F9), signal.SIGKILL)
    assert wait_for(lambda: m.describe()["loaded"] is None, 10)
    assert "stopped by itself" in entry(m, "9b")["reason"]
    with pytest.raises(engine.NoModel):
        m.check_ready()


def test_a_missing_llama_server_is_a_failure_with_the_fix(rig, make):
    m = make(binary="no-such-llama-server")
    m.select("9b")
    wait_failed(m, "9b")
    assert "not found on PATH" in entry(m, "9b")["reason"]


# ---- the end of the app during a switch --------------------------------------------------
def spy_on_launches(monkeypatch, m):
    """Records (model file, whether the manager was closing) for every program the manager starts."""
    calls, real = [], engine.subprocess.Popen

    def spy(cmd, **kw):
        calls.append((os.path.basename(cmd[2]), m._closing))
        return real(cmd, **kw)
    monkeypatch.setattr(engine.subprocess, "Popen", spy)
    return calls


def test_a_stop_while_the_old_model_is_being_stopped_launches_nothing_and_leaves_no_child(rig, make, monkeypatch):
    rig.mode(F9, "deaf")   # ignores SIGTERM, so the switch waits out the stop timeout on it
    m = make(stop_timeout=1.0)
    m.select("9b")
    wait_loaded(m, "9b")
    old = rig.pid(F9)
    calls = spy_on_launches(monkeypatch, m)
    m.select("27b")
    assert wait_for(lambda: (rig.ctl / f"{F9}.term").exists(), 10), "the switch never asked the old child to stop"
    m.shutdown()   # lands while the old child is being stopped
    assert calls == [] and rig.pid(F27) is None, f"a model was launched after the stop: {calls}"
    assert not alive(old) and m.describe()["loaded"] is None


def test_shutdown_ends_a_child_the_load_thread_still_holds_when_the_wait_for_it_runs_out(rig, make):
    rig.mode(F9, "deaf")
    m = make(stop_timeout=3.0)
    m.select("9b")
    wait_loaded(m, "9b")
    old = rig.pid(F9)
    m.select("27b")
    assert wait_for(lambda: (rig.ctl / f"{F9}.term").exists(), 10)
    m.stop_timeout = -5   # the join in shutdown has no time at all; the thread is still waiting on the old child
    m.shutdown()
    assert not alive(old), "shutdown returned with the old child still running"
    assert wait_for(lambda: not m._thread.is_alive(), 10)
    assert rig.pid(F27) is None


def test_after_the_manager_is_closing_a_select_is_refused_and_starts_nothing(rig, make):
    m = make()
    m.shutdown()
    with pytest.raises(engine.Refused) as r:
        m.select("9b")
    assert r.value.status == 409 and r.value.code == "closing" and rig.pid(F9) is None


# ---- the port and other programs --------------------------------------------------------
def test_a_port_taken_by_another_program_fails_the_model_and_stops_nothing(rig, make):
    other = rig.other_server(free_port())
    with socket.socket() as s:   # something that is not a llama-server at all
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        m = make(port=port)
        m.select("9b")
        wait_failed(m, "9b")
        reason = entry(m, "9b")["reason"]
        assert f"port {port}" in reason and "nothing was stopped" in reason
        assert rig.pid(F9) is None, "a model was launched on a taken port"
        socket.create_connection(("127.0.0.1", port), timeout=2).close()   # still the other program's, still listening
    assert alive(other)


def test_a_llama_server_this_app_did_not_start_survives_a_switch_and_the_end_of_the_manager(rig, make):
    other_port = free_port()
    other = rig.other_server(other_port)
    m = make()
    m.select("9b")
    wait_loaded(m, "9b")
    m.select("27b")
    wait_loaded(m, "27b")
    assert alive(other) and "answer" in engine_says(other_port).lower()
    mine = rig.pid(F27)
    m.shutdown()
    assert wait_for(lambda: not alive(mine), 5) and alive(other)


# ---- memory ---------------------------------------------------------------------------
def test_a_model_that_does_not_fit_is_refused_with_the_numbers(rig, make):
    m = make(memory=lambda: 6 * engine.GB)   # 4 GB kept free: 2 GB usable, the 9B needs about 4.2
    e = entry(m, "9b")
    assert e["memory"]["status"] == "too_big"
    with pytest.raises(engine.Refused) as r:
        m.select("9b")
    msg = str(r.value)
    assert r.value.status == 409 and r.value.code == "memory"
    assert "4.2 GB" in msg and "6.0 GB" in msg and "4.0 GB" in msg and "2.0 GB can be used" in msg and "would not fit" in msg
    assert rig.pid(F9) is None and m.describe()["loaded"] is None
    assert m.describe()["message"] == msg   # with nothing loaded, this is why


def test_a_refused_switch_leaves_the_loaded_model_running(rig, make):
    mem = [64 * engine.GB]
    m = make(memory=lambda: mem[0])
    m.select("9b")
    wait_loaded(m, "9b")
    mem[0] = 7 * engine.GB
    with pytest.raises(engine.Refused):
        m.select("27b")
    assert m.describe()["loaded"] == "9b" and alive(rig.pid(F9)) and rig.pid(F27) is None
    assert m.describe()["message"] == ""


def test_memory_figures_are_in_the_gb_macos_shows(rig, make):
    m = make(memory=lambda: 24 * 1024 ** 3, reserve=20 * 1024 ** 3)   # a 24 GB Mac
    msg = entry(m, "9b")["memory"]["message"]
    assert "this machine has 24.0 GB" in msg and "20.0 GB stay free" in msg and "4.0 GB can be used" in msg


def test_a_model_that_fits_with_little_to_spare_loads_and_warns(rig, make):
    m = make(memory=lambda: 9 * engine.GB)   # 5 GB usable, the 9B needs about 4.2: 0.8 GB to spare
    assert entry(m, "9b")["memory"]["status"] == "tight"
    m.select("9b")
    wait_loaded(m, "9b")
    assert "fits, but only just" in entry(m, "9b")["warning"]


def test_a_model_with_room_to_spare_loads_without_a_warning(rig, make):
    m = make(memory=lambda: 12 * engine.GB)
    m.select("9b")
    wait_loaded(m, "9b")
    assert entry(m, "9b")["warning"] == "" and entry(m, "9b")["memory"]["status"] == "ok"


def test_the_estimate_adds_the_files_and_the_context_allowance(rig, make):
    m = make(memory=lambda: 20 * engine.GB, reserve=2 * engine.GB)
    files = sum(p.stat().st_size for p in (rig.cache / F9, rig.cache / V9))
    mem = entry(m, "9b")["memory"]
    assert mem["need"] == files + 4_500_000_000 and mem["available"] == 18 * engine.GB
    d = entry(m, "27b")["memory"]
    assert d["need"] == sum(p.stat().st_size for p in (rig.models / F27, rig.models / D27)) + 4_000_000_000


def test_when_the_memory_cannot_be_read_nothing_is_refused(rig, make):
    m = make(memory=lambda: None)
    assert entry(m, "27b")["memory"]["status"] == "unknown"
    m.select("27b")
    wait_loaded(m, "27b")


def test_model_together_with_engine_is_refused_at_start():
    r = subprocess.run([sys.executable, str(ROOT / "tutor.py"), "--engine", "http://127.0.0.1:9", "--model", "9b",
                        "--port", str(free_port())], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "--model cannot be used with --engine" in r.stderr and "tutor on http" not in r.stdout


def test_the_physical_memory_reader_returns_a_plausible_number():
    assert engine.physical_memory() > 100 * 2 ** 20


# ---- the question lock ------------------------------------------------------------------
def test_a_switch_is_refused_while_an_answer_is_being_written(rig, make):
    gate = threading.Lock()
    m = make(gate=gate)
    m.select("9b")
    wait_loaded(m, "9b")
    with gate:   # the lock an answer holds
        with pytest.raises(engine.Refused) as r:
            m.select("27b")
    assert r.value.status == 409 and r.value.code == "busy" and "answer is being written" in str(r.value)
    assert m.describe()["loaded"] == "9b" and rig.pid(F27) is None
    assert gate.acquire(blocking=False), "the manager kept the lock"
    gate.release()


# ---- the endpoints, in-process over a real socket -------------------------------------------
@pytest.fixture
def api(srv, make, rig, monkeypatch):
    """The app's handler with a real manager on the stand-in; the manager takes the app's own question lock."""
    app = srv.app
    m = make(gate=app.busy)
    monkeypatch.setattr(app, "MODELS", m)
    monkeypatch.setitem(app.CFG, "engine", f"http://127.0.0.1:{m.port}")
    srv.models, srv.rig = m, rig
    return srv


def test_get_models_lists_every_model_with_its_state_and_features(api):
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    d = ok(api, "GET", "/api/models")
    assert d["managed"] is True and d["loaded"] == "9b" and d["loading"] is None and d["vision"] is True
    assert d["slot_dir"].endswith("slots")
    nine, twenty = d["models"]
    assert (nine["id"], nine["label"], nine["state"]) == ("9b", "Fast (9B)", "loaded")
    assert twenty["id"] == "27b" and twenty["state"] == "available" and twenty["description"]
    assert nine["features"]["vision"]["on"] is True and twenty["features"]["draft"]["on"] is True
    assert set(nine["memory"]) == {"status", "need", "available", "message"}


def test_post_select_starts_the_switch_and_returns_at_once(api):
    api.rig.mode(F27, "gate")
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    t0 = time.monotonic()
    s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"})
    assert s == 202 and time.monotonic() - t0 < 5 and d["started"] is True and d["loading"] == "27b"
    assert ok(api, "GET", "/api/models")["models"][1]["state"] == "loading"
    health = ok(api, "GET", "/api/health")   # keeps its fields; says a model is on its way
    assert health["engine"] == "down" and health["loading"] == "27b" and "url" in health and "chats" in health
    api.rig.go(F27)
    wait_loaded(api.models, "27b")
    health = ok(api, "GET", "/api/health")
    assert health["engine"] == "ok" and health["model"] == F27 and health["ctx"]
    s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"})   # idempotent
    assert s == 200 and d["started"] is False and d["loaded"] == "27b"


def test_post_select_rejects_bad_requests(api):
    assert req(api, "POST", "/api/models/select", {"id": "nope"})[0] == 404
    for body in ({}, {"id": 7}, {"id": ""}, [1], None):
        assert req(api, "POST", "/api/models/select", body)[0] == 400, body
    assert req(api, "POST", "/api/models/select", raw=b"{not json")[0] == 400
    s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"}, headers={"Origin": "http://evil.example"})
    assert s == 403 and api.rig.pid(F27) is None
    assert req(api, "GET", "/api/models", headers={"Host": "evil.example"})[0] == 403
    assert req(api, "POST", "/api/models/select", {"id": "27b"}, headers={"Host": "evil.example"})[0] in (403, 404)   # as every POST
    assert api.models.describe()["loaded"] is None   # none of this started anything


def test_post_select_for_a_missing_or_too_big_model_says_why(api):
    (api.rig.models / F27).unlink()
    s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"})
    assert s == 409 and d["code"] == "unavailable" and F27 in d["error"]
    api.models.memory = lambda: 6 * engine.GB
    s, d, _ = req(api, "POST", "/api/models/select", {"id": "9b"})
    assert s == 409 and d["code"] == "memory" and "GB" in d["error"]


def test_post_select_during_an_answer_is_a_409_with_a_plain_message(api):
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    api.app.busy.acquire()   # an answer being written holds this
    try:
        s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"})
    finally:
        api.app.busy.release()
    assert s == 409 and d["code"] == "busy" and "answer is being written" in d["error"]
    assert api.models.describe()["loaded"] == "9b"


def idle(app):
    got = app.busy.acquire(blocking=False)
    if got:
        app.busy.release()
    return got


def test_a_real_answer_in_progress_blocks_the_switch_and_a_switch_blocks_a_new_question(api, monkeypatch):
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "3")   # the stand-in writes three words, then waits to be released
    api.rig.mode(F27, "gate")
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    chat = new_chat(api)
    c, r = api.request("POST", "/api/chat", {"chat_id": chat["id"], "parent_id": None, "message": "a long answer please"})
    try:
        assert r.status == 200
        while b'"type": "token"' not in r.readline():
            pass   # the answer has begun
        s, d, _ = req(api, "POST", "/api/models/select", {"id": "27b"})
        assert s == 409 and d["code"] == "busy" and api.models.describe()["loaded"] == "9b"
        api.rig.release(F9)
        assert b'"type": "done"' in r.read()   # the answer runs to its end, however slowly the machine does it
    finally:
        r.close()
        c.close()
    assert wait_for(lambda: idle(api.app), 60)   # a safety net only: the answer has ended
    assert req(api, "POST", "/api/models/select", {"id": "27b"})[0] == 202
    # a question that arrives while the model is loading is answered at once, not left to wait
    s, d, _ = req(api, "POST", "/api/chat", {"chat_id": chat["id"], "parent_id": None, "message": "now?"})
    assert s == 503 and "still loading" in d["error"]
    api.rig.go(F27)
    wait_loaded(api.models, "27b")


def test_with_no_model_loaded_a_question_gets_a_clear_message_and_leaves_nothing_behind(api):
    api.rig.mode(F9, "exit")
    api.models.select("9b")
    wait_failed(api.models, "9b")
    chat = new_chat(api)
    s, d, _ = req(api, "POST", "/api/chat", {"chat_id": chat["id"], "parent_id": None, "message": "hello"})
    assert s == 503 and "No model is loaded" in d["error"] and "model menu" in d["error"]
    assert ok(api, "GET", f"/api/chats/{chat['id']}")["messages"] == []   # no question or answer row was made
    s, d, _ = req(api, "POST", "/api/chat", {"paper": PAPER_ID, "messages": [{"role": "user", "content": "hello"}]})
    assert s == 503 and "No model is loaded" in d["error"]
    assert api.app.busy.acquire(timeout=5), "the question lock was kept"   # it is let go just after the reply is sent
    api.app.busy.release()
    api.models.select("27b")   # and a model can still be chosen
    wait_loaded(api.models, "27b")
    assert of(ask_saved(api, chat), "done")


def test_each_answer_records_the_model_that_wrote_it_and_the_export_shows_it(api):
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    chat = new_chat(api)
    first = ask_saved(api, chat, "What is the design?")
    assert of(first, "saved")[0]["model"] == {"id": "9b", "label": "Fast (9B)"}
    api.models.select("27b")
    wait_loaded(api.models, "27b")
    ask_saved(api, chat, "And the results?")
    msgs = ok(api, "GET", f"/api/chats/{chat['id']}")["messages"]
    answers = [m for m in msgs if m["role"] == "assistant"]
    assert [m["meta"]["model"]["id"] for m in answers] == ["9b", "27b"]
    assert answers[1]["meta"]["model"]["label"] == "Slower, better (27B)" and "Answer from Qwen3.8-27B" in answers[1]["content"]
    assert "model" not in [m for m in msgs if m["role"] == "user"][0]["meta"]
    md = req(api, "GET", f"/api/chats/{chat['id']}/export.md")[1]
    assert "*Written by Fast (9B)*" in md and "*Written by Slower, better (27B)*" in md
    assert md.index("Written by Fast") < md.index("And the results?") < md.index("Written by Slower")
    # opening the chat again does not switch anything
    ok(api, "GET", f"/api/chats/{chat['id']}")
    assert api.models.describe()["loaded"] == "27b"


def test_a_stateless_answer_names_the_model_that_wrote_it_in_the_done_event(api):
    def ask_stateless():
        status, events = api.chat({"paper": PAPER_ID, "messages": [{"role": "user", "content": "What is the design?"}]})
        assert status == 200
        return of(events, "done")[0]["model"]
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    assert ask_stateless() == {"id": "9b", "label": "Fast (9B)"}
    api.models.select("27b")
    wait_loaded(api.models, "27b")
    assert ask_stateless() == {"id": "27b", "label": "Slower, better (27B)"}


# ---- the external engine -----------------------------------------------------------------
def test_with_an_engine_that_is_already_running_the_picker_has_one_fixed_entry(tutor_server):
    d = ok_get(tutor_server, "/api/models")
    assert d["managed"] is False and d["loaded"] == "external" and d["loading"] is None and len(d["models"]) == 1
    e = d["models"][0]
    assert e["id"] == "external" and e["state"] == "loaded" and e["label"] == "fake-model-q4"
    assert "does not start or stop it" in e["description"]
    s, body = post(tutor_server, {"id": "external"})
    assert s == 200 and body["started"] is False
    assert post(tutor_server, {"id": "9b"})[0] == 404
    assert json.loads(tutor_server.get("/api/health")[1])["engine"] == "ok"


def test_in_external_mode_answers_record_the_engines_own_name(tutor_server):
    t = tutor_server
    ok_get(t, "/api/models")   # the page asks first, which is when the name is learned
    chat = json.loads(t.request("POST", "/api/chats", {"paper_id": PAPER_ID})[1].read())["chat"]
    status, events = t.chat({"chat_id": chat["id"], "parent_id": None, "message": "hi"})
    assert status == 200 and of(events, "saved")[0]["model"] == {"id": "external", "label": "fake-model-q4"}


def ok_get(t, path):
    s, body = t.get(path)
    assert s == 200, body
    return json.loads(body)


def post(t, body, headers=None):
    c, r = t.request("POST", "/api/models/select", body, headers)
    try:
        return r.status, json.loads(r.read() or b"{}")
    finally:
        c.close()


# ---- the app as a process: exit and other programs ------------------------------------------
@pytest.fixture
def app_proc(start_tutor, rig, tmp_path, data_dir):
    """Starts the app as a process that launches the stand-in itself; returns (tutor, llama port). Each is stopped at
    the end of the test, which also ends its stand-in."""
    import shutil
    # the library only: other tests' chats collect in the session's data folder, and these count the answers on the page
    shutil.copytree(data_dir / "library", tmp_path / "appdata" / "library")
    port = free_port()
    started = []

    def start(model="9b", *extra, env=None, llama_port=None):
        t = start_tutor("--llama-port", str(llama_port or port), "--models-dir", str(rig.models), "--log-dir", str(tmp_path / "logs"),
                        "--model", model, *extra, managed=True, env={**rig.env, **(env or {})}, data=tmp_path / "appdata")
        started.append(t)
        return t, llama_port or port
    yield start
    for t in started:
        if t.proc.poll() is None:
            t.proc.terminate()
            try:
                t.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                t.proc.kill()
                t.proc.wait()


def models_of(t):
    return ok_get(t, "/api/models")


def wait_app_loaded(t, mid, timeout=30):
    assert wait_for(lambda: models_of(t)["loaded"] == mid, timeout), models_of(t)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_when_the_app_exits_it_stops_its_own_child_and_leaves_other_llama_servers_alone(app_proc, rig, sig):
    other = rig.other_server(free_port())
    t, port = app_proc()
    wait_app_loaded(t, "9b")
    mine = rig.pid(F9)
    assert alive(mine) and mine != other
    t.proc.send_signal(sig)
    t.proc.wait(timeout=30)
    assert wait_for(lambda: not alive(mine), 10), "the app left its llama-server running"
    assert alive(other), "the app stopped a llama-server it did not start"


@pytest.mark.parametrize("extra, want", [((), "0"), (("--engine-cache-mib", "1024"), "1024"),
                                          (("--engine-cache-mib", "default"), None)])
def test_the_app_passes_its_engine_cache_choice_to_the_llama_server_it_starts(app_proc, rig, extra, want):
    t, _ = app_proc("9b", *extra)
    wait_app_loaded(t, "9b")
    a = rig.args(F9)
    assert (a[a.index("--cache-ram") + 1] if "--cache-ram" in a else None) == want


def test_after_a_switch_in_the_app_the_old_child_is_gone_and_the_other_server_is_untouched(app_proc, rig):
    other = rig.other_server(free_port())
    t, port = app_proc()
    wait_app_loaded(t, "9b")
    old = rig.pid(F9)
    s, body = post(t, {"id": "27b"})
    assert s == 202
    wait_app_loaded(t, "27b")
    assert wait_for(lambda: not alive(old), 10) and alive(rig.pid(F27)) and alive(other)
    # the app answers through the new model
    chat = json.loads(t.request("POST", "/api/chats", {"paper_id": PAPER_ID})[1].read())["chat"]
    status, events = t.chat({"chat_id": chat["id"], "parent_id": None, "message": "hi"})
    assert status == 200 and "Qwen3.8-27B" in "".join(e.get("text", "") for e in events if e["type"] == "token")
    t.proc.send_signal(signal.SIGTERM)
    t.proc.wait(timeout=30)
    assert wait_for(lambda: not alive(rig.pid(F27)), 10) and alive(other)


def test_when_the_app_exits_while_a_model_is_still_loading_that_child_is_stopped_too(app_proc, rig):
    rig.mode(F9, "gate")
    t, port = app_proc()
    assert wait_for(lambda: rig.pid(F9) is not None, 20)
    pid = rig.pid(F9)
    assert models_of(t)["loading"] == "9b"
    t.proc.send_signal(signal.SIGTERM)
    t.proc.wait(timeout=30)
    assert wait_for(lambda: not alive(pid), 10)


def test_a_port_taken_by_another_program_at_app_start_fails_the_model_and_kills_nothing(app_proc, rig):
    other_port = free_port()
    other = rig.other_server(other_port)
    t, _ = app_proc(llama_port=other_port)
    assert wait_for(lambda: models_of(t)["models"][0]["state"] == "failed", 20), models_of(t)
    d = models_of(t)
    assert d["loaded"] is None and f"port {other_port}" in d["models"][0]["reason"]
    assert rig.pid(F9) is None   # the app launched nothing
    assert alive(other) and "answer" in engine_says(other_port).lower()
    t.proc.send_signal(signal.SIGTERM)
    t.proc.wait(timeout=30)
    assert alive(other)


# ---- files_identity: what a table reading depends on, whichever model is loaded -------------------
def test_files_identity_names_the_models_files_and_nothing_that_changes_per_launch(make, rig):
    m = make()
    first = m.files_identity("9b")
    assert [f[0] for f in first["files"]] == [F9, V9] and first["model"] == "9b"
    m.select("9b")
    wait_loaded(m, "9b")
    assert m.files_identity("9b") == first          # loading it changes nothing
    m.select("27b")
    wait_loaded(m, "27b")
    assert m.files_identity("9b") == first          # nor does another model being the loaded one
    assert m.files_identity("nope") is None
    (rig.cache / V9).write_bytes((rig.cache / V9).read_bytes() + b"\0")
    assert m.files_identity("9b") != first          # a changed vision file is another reader
    (rig.cache / F9).unlink()
    assert m.files_identity("9b") is None


def test_files_identity_does_not_change_when_the_models_folder_moves(make, rig, tmp_path):
    first = make().files_identity("9b")
    moved = tmp_path / "moved"
    for src in (rig.models, rig.cache):
        shutil.copytree(src, moved / src.name, copy_function=shutil.copy2)   # same names, sizes and times, another folder
    again = make(dirs={"models": moved / rig.models.name, "cache": moved / rig.cache.name}).files_identity("9b")
    assert again == first
