"""evals/bench_speed.py against tests/stub_llama.py: no model, no real llama-server."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "evals"))
import bench_speed as bs  # noqa: E402

STUB = str(Path(__file__).resolve().parent / "stub_llama.py")


def stub_cmd(model, port, ctx, slot_dir):
    return [sys.executable, STUB, "--port", str(port), "--slot-save-path", str(slot_dir)]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def gone(pid, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def model(tmp_path):
    m = tmp_path / "m.gguf"
    m.write_bytes(b"x" * 1234)
    return m


def run_main(model, out, *extra, **kw):
    return bs.main(["--model", str(model), "--out", str(out), "--sizes", "100,400", "--long-tokens", "600",
                    "--ctx", "4096", *extra], make_cmd=stub_cmd, running_servers=lambda: [], **kw)


def test_the_numbers_follow_from_the_servers_timings(model, tmp_path, capsys):
    out = tmp_path / "b.json"
    assert run_main(model, out) == 0
    r = json.loads(out.read_text())
    # the stub processes a prompt at 500 tok/s and generates at 100 tok/s, whatever the size
    for n in ("100", "400"):
        d = r["prompt_processing"][n]
        assert [x["prompt_n"] for x in d["runs"]] == [int(n)] * 3 and len(d["runs"]) == 3
        assert d["median_tokens_per_s"] == pytest.approx(500) and d["median_prompt_s"] == pytest.approx(int(n) * 0.002)
        assert all(x["cache_n"] == 0 for x in d["runs"])   # a fresh first token each run: the cache cannot help
    g = r["generation"]
    assert g["short_prompt"]["median_tokens_per_s"] == pytest.approx(100) and g["long_prompt"]["prompt_tokens"] == 600
    assert all(x["predicted_n"] == 256 for x in g["long_prompt"]["runs"])
    t = r["ttft"]
    assert all(x["cache_n"] == 0 and x["prompt_n"] == 600 for x in t["cold"])
    # same prefix, new last sentence: only the tail is processed, the prefix comes from the cache
    assert all(x["cache_n"] >= 575 and x["prompt_n"] <= 25 for x in t["same_prefix_new_tail"])
    assert t["median_same_prefix_ttft_s"] < t["median_cold_ttft_s"] + 1
    s = r["slot_disk"]
    assert s["save"]["response"]["n_saved"] == 600 and s["file_bytes"] >= 600 * 1000
    assert s["after_restore"]["cache_n"] >= 575 and s["after_restore"]["prompt_n"] <= 25   # served from the restored file
    assert r["errors"] == {} and r["load_seconds"] > 0 and r["model_bytes"] == 1234
    assert r["peak_rss_mb"] is not None and r["peak_rss_mb"] > 0
    table = capsys.readouterr().out
    assert "| prompt processing, 400 tokens | 500.0 tok/s |" in table
    assert "| generation, 256 tokens, after a short prompt | 100.0 tok/s |" in table
    assert "slot restore from disk" in table and "peak resident memory" in table


def test_the_memory_is_read_even_if_the_sampling_thread_never_gets_a_turn(model, tmp_path, monkeypatch):
    monkeypatch.setattr(bs.RssSampler, "run", lambda self: None)
    assert run_main(model, tmp_path / "b.json") == 0
    assert json.loads((tmp_path / "b.json").read_text())["peak_rss_mb"] > 0


def test_prompts_have_the_asked_length_and_distinct_first_tokens(model, tmp_path):
    srv = bs.Server(lambda p: stub_cmd(None, p, 0, tmp_path), tmp_path / "log")
    try:
        srv.start()
        prompts = bs.Prompts(srv.base, 700)
        ps = [prompts.fresh(n) for n in (100, 100, 700, 5)]
        assert [len(p) for p in ps] == [100, 100, 700, 5]
        assert len({p[0] for p in ps}) == 4
        assert prompts.tail("a") != prompts.tail("b")
    finally:
        srv.stop()


def test_the_filler_is_invented_and_varied():
    text = bs.invented_text(3000)
    words = text.lower().replace(".", "").split()
    assert len(words) >= 3000 and len(set(words)) > 300
    assert bs.invented_text(500) == bs.invented_text(500)   # repeatable


def test_the_median_ignores_one_outlier():
    assert bs.median([100, 5000, 110]) == 110
    assert bs.median([None, 2.0, 4.0]) == 3.0 and bs.median([]) is None


def test_refuses_when_a_llama_server_is_already_running(model, tmp_path, capsys):
    started = []
    rc = bs.main(["--model", str(model), "--out", str(tmp_path / "b.json")],
                 running_servers=lambda: ["4242 llama-server -m big.gguf --port 8091"],
                 make_cmd=lambda *a: started.append(a) or stub_cmd(*a))
    assert rc == 3 and started == [] and not (tmp_path / "b.json").exists()
    assert "already running" in capsys.readouterr().err


def test_the_child_is_stopped_after_a_normal_run(model, tmp_path):
    pids = []
    real_start = bs.Server.start

    def spy(self):
        r = real_start(self)
        pids.append(self.pid)
        return r
    bs.Server.start = spy
    try:
        assert run_main(model, tmp_path / "b.json", "--repeats", "1") == 0
    finally:
        bs.Server.start = real_start
    assert len(pids) == 2   # the slot test restarts it once
    assert all(gone(p) for p in pids)


def test_the_child_is_stopped_on_ctrl_c_in_the_middle(model, tmp_path, monkeypatch):
    seen = []
    real_start = bs.Server.start

    def spy(self):
        r = real_start(self)
        seen.append(self.pid)
        return r

    def boom(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(bs.Server, "start", spy)
    monkeypatch.setattr(bs, "measure_generation", boom)
    with pytest.raises(KeyboardInterrupt):
        run_main(model, tmp_path / "b.json", "--repeats", "1")
    assert seen and all(gone(p) for p in seen)
    partial = json.loads((tmp_path / "b.json").read_text())   # what was measured before the interrupt is kept
    assert "prompt_processing" in partial


def test_a_server_that_dies_while_loading_is_reported_and_cleaned_up(model, tmp_path):
    srv = bs.Server(lambda p: [sys.executable, "-c", "import sys; sys.exit(7)"], tmp_path / "log", startup_timeout=10)
    with pytest.raises(RuntimeError, match="exited with code 7"):
        srv.start()
    srv.stop()


def test_a_failing_section_is_recorded_and_the_rest_still_runs(model, tmp_path, monkeypatch):
    def bad(*a, **k):
        raise RuntimeError("slots API says no")
    monkeypatch.setattr(bs, "measure_slot_disk", bad)
    out = tmp_path / "b.json"
    assert run_main(model, out, "--repeats", "1") == 1
    r = json.loads(out.read_text())
    assert r["errors"] == {"slot_disk": "RuntimeError: slots API says no"} and "ttft" in r


def test_a_too_small_context_is_refused(model, tmp_path):
    assert bs.main(["--model", str(model), "--ctx", "1000", "--out", str(tmp_path / "b.json")],
                   running_servers=lambda: [], make_cmd=stub_cmd) == 2


def test_the_ports_are_never_the_busy_ones():
    assert all(bs.free_port() not in bs.FORBIDDEN_PORTS for _ in range(20))
    assert bs.FORBIDDEN_PORTS == {8080, 8091, 8765}


def test_the_server_flags_are_the_ones_the_app_launches_llama_server_with():
    import engine
    assert bs.SERVER_FLAGS == engine.BASE_FLAGS
    cmd = bs.llama_cmd("m.gguf", 9999, 40960, "/tmp/slots")
    assert cmd[:9] == ["llama-server", "-m", "m.gguf", "--host", "127.0.0.1", "--port", "9999", "-c", "40960"]
    assert cmd[-2:] == ["--slot-save-path", "/tmp/slots"]


def test_only_a_real_llama_server_counts_as_running(monkeypatch):
    fake = subprocess.CompletedProcess([], 0, stdout=f"{os.getpid()} python bench\n77 zsh -c pgrep -fl llama-server\n"
                                       "88 /opt/homebrew/bin/llama-server -m x.gguf\n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake)
    assert bs.find_llama_servers() == ["88 /opt/homebrew/bin/llama-server -m x.gguf"]
