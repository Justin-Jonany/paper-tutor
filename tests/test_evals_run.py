"""evals/run.py against the real tutor.py and the fake engine: no models, no real papers."""
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import ROOT, FIX, make_package, make_pdf
from fake_engine import Turn, call

sys.path.insert(0, str(ROOT / "evals"))
import common  # noqa: E402
import run  # noqa: E402

GOLDENS = FIX / "goldens_synth.json"
PAPER = "2608.26762"
_, ITEMS = common.load_goldens(GOLDENS)
BY_ID = {i["id"]: i for i in ITEMS}
BY_Q = {i["turns"][-1]: i for i in ITEMS}
QS = [f"{PAPER}-q{n:02d}" for n in (1, 6, 14)]
FU = f"{PAPER}-f01"


def responder(delay=0.0, words=1):
    """A scripted turn that answers from the golden's own required facts (so grading would pass)."""
    def f(body):
        q = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        item = BY_Q.get(q)   # a follow-up's first turn is not graded: any text will do
        required = item["gold"]["required"] if item else ["first turn"]
        return Turn(text="Answer: " + "; ".join(required) + " end of answer text.",
                    delay=delay, chunk_words=words)
    return f


def runner(tutor, out, *extra, label="m1", goldens=GOLDENS):
    # an empty papers folder, so the real papers/ never decides which library paper is meant
    return run.main(["--tutor", tutor.base, "--model-label", label, "--goldens", str(goldens),
                     "--out", str(out), "--papers-dir", str(Path(out).parent / "no-pdfs"), *extra])


def records(out):
    return common.read_jsonl(Path(out) / "results.jsonl")[0]


def test_a_small_run_records_everything(tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 20)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    recs = records(out)
    assert sorted(r["id"] for r in recs) == sorted(QS)
    r = next(r for r in recs if r["id"] == QS[0])
    assert r["answer"].startswith("Answer: 2.4%") and not r["error"]
    assert (r["paper"], r["category"], r["kind"], r["repeat"], r["condition"], r["model_label"]) == \
        (PAPER, "table_lookup", "question", 0, "A", "m1")
    assert r["seed"] == 0 and r["seed_sent"] is True and r["temperature"] == 0.2 and r["temperature_sent"] is False
    assert r["model"] == "fake-model-q4" and r["model_label"] == "m1"
    assert r["engine_calls"] == 1 and r["gen_seconds"] > 0 and r["completion_tokens_total"] == r["completion_tokens"]
    assert r["ttft_s"] is not None and r["total_s"] >= r["ttft_s"] and r["wall_s"] > 0
    assert r["prompt_tokens"] > 0 and r["completion_tokens"] > 0 and r["finish"] == "stop"
    assert r["context"]["fixed_tokens"] > 0 and r["context"]["items"]       # what the app loaded into the prompt
    assert r["tool_calls"] == [] and r["cap_hit"] is False
    # no --temperature: the app's own is used, the seed is sent
    assert all(c["body"]["temperature"] == 0.2 and c["body"]["seed"] == 0 for c in engine.chat_requests())
    # logs carry ids only
    log = capsys.readouterr().out
    assert QS[0] in log
    for q in QS:
        assert BY_ID[q]["turns"][0] not in log and BY_ID[q]["gold"]["required"][0] not in log


def test_a_slow_model_name_lookup_does_not_blank_the_model_for_the_whole_run(tutor_server, engine, tmp_path):
    engine.script(*[responder()] * 20)
    engine.models_delays = [2.6]      # the app waits 2 s for the model name: the first health reply has none
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    recs = records(out)
    assert recs[0]["model"] is None and not recs[0]["error"]
    assert [r["model"] for r in recs[1:]] == ["fake-model-q4"] * (len(QS) - 1)


def test_a_seed_that_would_pass_the_engine_limit_is_refused_at_start(tutor_server, tmp_path, capsys):
    top = 2 ** 32 - 1
    assert runner(tutor_server, tmp_path / "r", "--seed", str(top), "--repeats", "2") == 2
    assert "2**32" in capsys.readouterr().err and not (tmp_path / "r").exists()
    assert runner(tutor_server, tmp_path / "r2", "--seed", str(top), "--repeats", "1", "--no-pilot",
                  "--only", QS[0]) == 0           # the last allowed seed is fine


def test_tool_calls_are_recorded(tutor_server, engine, tmp_path):
    engine.script(call("search", query="plots per site"), responder())
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 0
    r = records(out)[0]
    assert [c["name"] for c in r["tool_calls"]] == ["search"] and r["tool_calls"][0]["args"] == {"query": "plots per site"}
    assert r["tool_calls"][0]["result"]


def test_followup_sends_two_turns_with_the_real_first_answer(tutor_server, engine, tmp_path):
    engine.script(Turn(text="FIRST ANSWER from the model"), Turn(text="SECOND ANSWER 3 field days"))
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", FU) == 0
    reqs = engine.chat_requests()
    assert len(reqs) == 2
    first, second = reqs[0]["body"]["messages"], reqs[1]["body"]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert second[1]["content"] == BY_ID[FU]["turns"][0] and second[2]["content"] == "FIRST ANSWER from the model"
    assert second[3]["content"] == BY_ID[FU]["turns"][1]
    r = records(out)[0]
    assert r["answer"] == "SECOND ANSWER 3 field days" and r["kind"] == "followup" and r["category"] == "followup"
    assert [t["answer"] for t in r["turns"]] == ["FIRST ANSWER from the model", "SECOND ANSWER 3 field days"]


def test_an_engine_error_on_one_call_does_not_stop_the_run(tutor_server, engine, tmp_path, capsys):
    engine.script(Turn(status=500, body="boom"), *[responder()] * 5)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 1     # exit code says something failed
    recs = records(out)
    assert len(recs) == 3
    bad = [r for r in recs if r["error"]]
    assert len(bad) == 1 and bad[0]["error_kind"] == "app error" and bad[0]["answer"] == ""
    assert "ERROR" in capsys.readouterr().out
    # the next start retries only the failed call
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    recs = records(out)
    assert len(recs) == 4
    latest = common.latest_by_key(recs)
    assert len(latest) == 3 and not any(r["error"] for r in latest.values())


def test_engine_down_is_an_error_not_a_crash(tutor_server, engine, tmp_path):
    engine.stop()
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 1
    assert all(r["error"] for r in records(out)) and len(records(out)) == 3


def test_app_down_stops_after_consecutive_failures(tmp_path):
    out = tmp_path / "r"
    code = run.main(["--tutor", "http://127.0.0.1:9", "--model-label", "m1", "--goldens", str(GOLDENS),
                     "--out", str(out), "--no-pilot", "--max-consecutive-errors", "3"])
    assert code == 2 and records(out) == []      # the paper list cannot be read: nothing is attempted


def test_the_app_going_down_after_the_start_stops_after_consecutive_failures(tutor_server, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "app_health", lambda url, timeout=30: {})
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--max-consecutive-errors", "3") == 1
    recs = records(out)
    assert len(recs) == 3 and all(r["error_kind"] == "no health" and r["library_id"] == PAPER for r in recs)


def test_a_stream_that_ends_early_is_an_error(tutor_server, engine, tmp_path):
    engine.script(Turn(text="one two three four", die_after=2))
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[0]) == 1
    r = records(out)[0]
    assert r["error_kind"] == "stream ended early"


def test_repeats_seeds_and_order(tutor_server, engine, tmp_path):
    engine.script(*[responder()] * 10)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS[:2]), "--repeats", "2", "--seed", "100") == 0
    recs = records(out)
    assert [(r["id"], r["repeat"], r["seed"]) for r in recs] == [
        (QS[0], 0, 100), (QS[1], 0, 100), (QS[0], 1, 101), (QS[1], 1, 101)]


def test_a_finished_call_is_never_repeated(tutor_server, engine, tmp_path):
    engine.script(*[responder()] * 10)
    out = tmp_path / "r"
    runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS))
    n = len(engine.chat_requests())
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    assert len(engine.chat_requests()) == n and len(records(out)) == 3
    # another model label or condition is a different call
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[0], label="m2") == 0
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[0], "--condition", "B") == 0
    assert len(records(out)) == 5


def test_a_torn_last_line_is_ignored_and_not_glued_to(tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 10)
    out = tmp_path / "r"
    runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS[:2]))
    f = out / "results.jsonl"
    good = f.read_bytes()
    f.write_bytes(good + b'{"id": "' + QS[2].encode() + b'", "model_label": "m1", "answer": "half wri')   # kill -9 mid-write
    recs, bad = common.read_jsonl(f)
    assert len(recs) == 2 and bad == 1
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    assert "ignored 1 unreadable" in capsys.readouterr().out
    recs, bad = common.read_jsonl(f)
    assert bad == 1 and sorted(r["id"] for r in recs) == sorted(QS)      # the torn call was run again, once
    assert f.read_bytes().startswith(good)                               # nothing earlier was touched


def test_kill_minus_nine_then_restart_loses_at_most_the_call_in_flight(tutor_server, engine, tmp_path):
    n_items = len(ITEMS)
    engine.script(*[responder(delay=0.02, words=2)] * 200)
    out = tmp_path / "r"
    cmd = [sys.executable, str(ROOT / "evals" / "run.py"), "--tutor", tutor_server.base, "--model-label", "m1",
           "--goldens", str(GOLDENS), "--out", str(out), "--no-pilot",
           "--papers-dir", str(tmp_path / "no-pdfs")]   # the real papers/ may hold a PDF under this id
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    f = out / "results.jsonl"
    try:
        end = time.time() + 60
        while time.time() < end and len(common.read_jsonl(f)[0]) < 4:
            time.sleep(0.02)
        assert proc.poll() is None, "the runner finished before it could be killed"
        os.kill(proc.pid, signal.SIGKILL)     # a process this test started
    finally:
        proc.wait(timeout=10)
    done = common.read_jsonl(f)[0]
    assert 4 <= len(done) < n_items
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    recs = common.read_jsonl(f)[0]
    ids = [x["id"] for x in recs]
    assert sorted(ids) == sorted(i["id"] for i in ITEMS)                 # none missing, none repeated
    assert [x["id"] for x in recs[:len(done)]] == [x["id"] for x in done]
    assert not any(x["error"] for x in recs)


# ---- pilot -------------------------------------------------------------------
def test_a_full_run_needs_a_completed_pilot(tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 40)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2       # no pilot yet
    assert records(out) == [] and len(engine.chat_requests()) == 0
    assert "completed pilot" in capsys.readouterr().err
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS), label="other") == 0
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2       # a pilot for another label does not count
    capsys.readouterr()
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS)) == 0
    text = capsys.readouterr().out
    assert "pilot: 2 ok call(s)" in text and "s per call" in text and "full run of 3 calls" in text
    assert len([r for r in records(out) if r["model_label"] == "m1"]) == 2      # the pilot stopped there
    n = len(engine.chat_requests())
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 0       # pilot done: the full run is allowed
    assert len(engine.chat_requests()) == n + 1                         # and does not repeat the 2 pilot calls
    assert len({r["id"] for r in records(out) if r["model_label"] == "m1"}) == 3


def test_a_pilot_of_one_set_does_not_unlock_the_other(tutor_server, engine, tmp_path, monkeypatch):
    engine.script(*[responder()] * 40)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS)) == 0
    pf = run.pilot_path(out, "m1", "A")
    assert json.loads(pf.read_text())["set"] == "short"
    monkeypatch.setattr(common, "LONG_PAPERS", (PAPER,))   # the same goldens, now of a long paper
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2
    old = json.loads(pf.read_text())
    del old["set"]
    pf.write_text(json.dumps(old))                         # a pilot from before sets counts as short
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2
    monkeypatch.setattr(common, "LONG_PAPERS", ())
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 0


def test_a_failed_pilot_does_not_unlock_the_full_run(tutor_server, engine, tmp_path):
    engine.script(Turn(status=500), *[responder()] * 5)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS)) == 1
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2


def test_a_pilot_for_one_condition_does_not_unlock_another(tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 20)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS), "--condition", "B") == 0
    assert runner(tutor_server, out, "--only", ",".join(QS), "--condition", "A") == 2
    assert "condition 'A'" in capsys.readouterr().err
    assert runner(tutor_server, out, "--only", ",".join(QS), "--condition", "B") == 0
    # an old-style pilot file (no condition in its name or body) is not accepted for any condition
    pf = run.pilot_path(out, "m1", "C")
    pf.write_text(json.dumps({"model_label": "m1", "n": 1, "ok": 1}))
    assert runner(tutor_server, out, "--only", ",".join(QS), "--condition", "C") == 2


# ---- held-out guard ------------------------------------------------------------
@pytest.fixture
def fake_heldout(monkeypatch):
    """Pretend the synthetic paper is a held-out one: the real lists are never read."""
    monkeypatch.setattr(common, "HELDOUT_PAPERS", (PAPER,))
    monkeypatch.setattr(common, "DEV_PAPERS", ("0000.00000",))


def test_heldout_needs_final_run(fake_heldout, tutor_server, engine, tmp_path, capsys):
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--split", "heldout", "--no-pilot") == 2
    assert "needs --final-run" in capsys.readouterr().err
    assert len(engine.chat_requests()) == 0 and not out.exists()


def test_a_dev_run_refuses_a_heldout_paper(fake_heldout, tutor_server, engine, tmp_path, capsys):
    assert runner(tutor_server, tmp_path / "r", "--no-pilot") == 2
    assert "heldout split" in capsys.readouterr().err and len(engine.chat_requests()) == 0
    # also by file name, before the file is opened
    f = tmp_path / f"{PAPER}.json"
    f.write_text("not even json")
    assert runner(tutor_server, tmp_path / "r", "--no-pilot", goldens=f) == 2
    assert "held-out paper" in capsys.readouterr().err


def test_heldout_final_run_always_writes_to_results_heldout_of_the_repo(fake_heldout, tutor_server, engine, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path / "repo")   # the real repo's results/ is never touched by tests
    engine.script(*[responder()] * 5)
    out = tmp_path / "elsewhere" / "run1"                       # whatever --out says
    assert runner(tutor_server, out, "--split", "heldout", "--final-run", "--no-pilot", "--only", QS[0]) == 0
    cap = capsys.readouterr()
    assert "HELD-OUT RUN" in cap.err
    assert not out.exists() and not (tmp_path / "elsewhere").exists()
    dest = tmp_path / "repo" / "results" / "heldout" / "run1"
    assert f"held-out results go to {dest}" in cap.out
    recs = records(dest)
    assert len(recs) == 1 and recs[0]["split"] == "heldout"
    assert BY_ID[QS[0]]["turns"][0] not in cap.out + cap.err


def test_the_heldout_folder_is_git_ignored():
    git = shutil.which("git")
    if not git:
        pytest.skip("git is not available")
    path = run.out_dir_for("run1", "heldout") / "results.jsonl"
    r = subprocess.run([git, "check-ignore", "-q", str(path)], cwd=ROOT, capture_output=True)
    if r.returncode not in (0, 1):
        pytest.skip("not a git checkout")
    assert r.returncode == 0, "held-out results would not be ignored by git"
    assert path.resolve().is_relative_to(ROOT.resolve() / "results" / "heldout")


def test_final_run_without_heldout_is_refused(tutor_server, tmp_path):
    assert runner(tutor_server, tmp_path / "r", "--final-run", "--no-pilot") == 2


def test_the_real_split_lists_are_the_five_papers():
    assert set(common.DEV_PAPERS) == {"2611.32917", "2610.34887", "2607.27584"}
    assert set(common.HELDOUT_PAPERS) == {"2608.12875", "2610.12083", "2611.20423", "2608.09064"}
    # the long papers stay out of a default run, so its questions are the same as before they were added
    assert common.papers_of("dev") == ["2611.32917", "2610.34887"]
    assert common.papers_of("heldout") == ["2608.12875", "2610.12083", "2611.20423"]
    assert common.papers_of("dev", "long") == ["2607.27584"]
    assert common.papers_of("heldout", "long") == ["2608.09064"]
    assert common.split_of("2608.26762") == "dev"      # the synthetic paper is not held out


def test_seed_and_temperature_are_sent_when_the_app_supports_them(tutor_server, engine, tmp_path):
    engine.script(*[responder()] * 10)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS[:2]), "--repeats", "2",
                  "--seed", "100", "--temperature", "0") == 0
    recs = records(out)
    assert all(r["seed_sent"] and r["temperature_sent"] and r["temperature"] == 0 for r in recs)
    assert sorted(c["body"]["seed"] for c in engine.chat_requests()) == [100, 100, 101, 101]
    assert all(c["body"]["temperature"] == 0 for c in engine.chat_requests())


def test_a_call_without_a_health_temperature_is_an_error_and_is_not_sent(tutor_server, engine, tmp_path, monkeypatch):
    real = run.app_health
    monkeypatch.setattr(run, "app_health", lambda url, timeout=30: {})     # a transient /api/health failure
    engine.script(*[responder()] * 5)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 1
    r = records(out)[0]
    assert r["error_kind"] == "no health" and r["error"] and r["answer"] == "" and r["seed_sent"] is False
    assert len(engine.chat_requests()) == 0                                  # nothing reached the model
    monkeypatch.setattr(run, "app_health", real)                             # the app is back: the call is retried
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 0
    assert [bool(r["error"]) for r in records(out)] == [True, False]
    assert records(out)[-1]["seed_sent"] is True and len(engine.chat_requests()) == 1


def test_only_a_health_reply_with_a_working_engine_is_kept_for_the_run(monkeypatch):
    replies = [{"engine": "down", "temperature": 0.2, "model": "m"}, {"engine": "ok", "temperature": 0.2, "model": "m"}]
    monkeypatch.setattr(run, "app_health", lambda url, timeout=30: replies.pop(0))
    monkeypatch.setattr(run, "app_papers", lambda url: {})
    keys = {}
    run.run_call("http://x", keys, {"paper": "p", "turns": ["q"]}, 1)
    assert "health" not in keys and len(replies) == 1                        # `down` is asked again next call
    run.run_call("http://x", keys, {"paper": "p", "turns": ["q"]}, 1)
    assert keys["health"]["engine"] == "ok" and replies == []


def test_a_done_event_without_the_newer_fields_is_recorded_as_missing(tutor_server, engine, tmp_path, monkeypatch):
    real_chat = run.chat_turn

    def chat(url, key, messages, timeout, sampling=None):
        t = real_chat(url, key, messages, timeout, sampling)
        for k in ("prompt_tokens_total", "completion_tokens_total", "gen_seconds", "engine_calls", "cap_hit"):
            t["done"].pop(k, None)
        return t
    monkeypatch.setattr(run, "chat_turn", chat)
    engine.script(call("search", query="plots"), responder())
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 0
    r = records(out)[0]
    assert r["gen_seconds"] is None and r["cap_hit"] is False


def test_each_answer_records_the_model_that_wrote_it(tutor_server, engine, tmp_path):
    engine.script(*[responder()] * 20)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", f"{QS[0]},{FU}") == 0
    recs = records(out)
    assert {r["answer_model"]["id"] for r in recs} == {"external"}
    assert all(t["model"]["id"] == "external" for r in recs for t in r["turns"])   # every turn of a follow-up too


def switching_after(monkeypatch, n):
    """From call n+1 on, the app's done events name another model, as if the picker had been used."""
    real_chat, seen = run.chat_turn, []

    def chat(url, key, messages, timeout, sampling=None):
        t = real_chat(url, key, messages, timeout, sampling)
        seen.append(1)
        if len(seen) > n and t["done"]:
            t["done"]["model"] = {"id": "27b", "label": "Slower, better (27B)"}
        return t
    monkeypatch.setattr(run, "chat_turn", chat)


def test_a_model_switched_during_the_run_is_counted_and_warned_about_but_exits_0(tutor_server, engine, tmp_path, monkeypatch, capsys):
    engine.script(*[responder()] * 20)
    switching_after(monkeypatch, 1)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS)) == 0
    err = capsys.readouterr().err
    assert "2 answers were written by another model than the run's: the model was switched during the run" in err
    assert [r["answer_model"]["id"] for r in records(out)] == ["external", "27b", "27b"]


def test_strict_model_makes_a_mixed_run_exit_non_zero_and_a_plain_run_does_not(tutor_server, engine, tmp_path, monkeypatch, capsys):
    engine.script(*[responder()] * 20)
    assert runner(tutor_server, tmp_path / "plain", "--no-pilot", "--strict-model", "--only", QS[0]) == 0
    assert "another model" not in capsys.readouterr().err
    switching_after(monkeypatch, 1)
    assert runner(tutor_server, tmp_path / "mixed", "--no-pilot", "--strict-model", "--only", ",".join(QS)) == 3
    assert "another model" in capsys.readouterr().err


def test_records_and_apps_from_before_the_model_field_still_run(tutor_server, engine, tmp_path, monkeypatch, capsys):
    real_chat = run.chat_turn

    def chat(url, key, messages, timeout, sampling=None):
        t = real_chat(url, key, messages, timeout, sampling)
        t["done"].pop("model", None)
        return t
    monkeypatch.setattr(run, "chat_turn", chat)
    engine.script(*[responder()] * 20)
    assert runner(tutor_server, tmp_path / "r", "--no-pilot", "--strict-model", "--only", ",".join(QS)) == 0
    assert all(r["answer_model"] is None for r in records(tmp_path / "r")) and "another model" not in capsys.readouterr().err


def test_a_non_200_reply_still_has_a_total_time():
    class Busy(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))   # unread input would reset the connection
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"busy")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t = run.chat_turn(f"http://127.0.0.1:{srv.server_port}", "k", [{"role": "user", "content": "x"}], 10)
    finally:
        srv.shutdown()
        srv.server_close()
    assert t["error_kind"] == "http 503" and t["total_s"] is not None and t["total_s"] > 0


def test_cap_hit_comes_from_the_app_when_it_reports_it(tutor_server, engine, tmp_path):
    six = Turn(tool_calls=[("search", {"query": f"plots {i}"}) for i in range(6)])
    engine.script(six, responder())
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 0
    r = records(out)[0]
    assert r["cap_hit"] is True and r["engine_calls"] == 2
    assert r["prompt_tokens_total"] > r["prompt_tokens"]   # the totals cover both engine calls


def test_a_negative_seed_is_refused(tutor_server, engine, tmp_path):
    assert runner(tutor_server, tmp_path / "r", "--no-pilot", "--seed", "-1") == 2
    assert len(engine.chat_requests()) == 0 and not (tmp_path / "r").exists()


def test_a_bad_temperature_argument_is_refused(tutor_server, tmp_path):
    assert runner(tutor_server, tmp_path / "r", "--no-pilot", "--temperature", "3") == 2


# ------------------------------------------------------------ mapping goldens papers to library papers

def entry(pid, state="ready", source="upload", filename=None, sha256=None):
    return {"id": pid, "state": state, "source": source, "filename": filename or f"{pid}.pdf", "sha256": sha256}


def test_the_pdf_hash_beats_the_file_name(tmp_path):
    (tmp_path / "2601.00001.pdf").write_bytes(b"%PDF-mine")
    sha = run.file_sha256(tmp_path / "2601.00001.pdf")
    entries = [entry("by-name-11111111", filename="2601.00001.pdf", sha256="x"),
               entry("renamed-22222222", filename="scan.pdf", sha256=sha)]
    assert run.resolve_papers(entries, {"2601.00001"}, tmp_path) == {"2601.00001": "renamed-22222222"}


def test_an_arxiv_added_paper_and_an_uploaded_file_name_are_found_without_the_pdf(tmp_path):
    entries = [entry("2601.00001", source="arxiv", filename="2601.00001.pdf"),
               entry("my-copy-33333333", filename="2601.00002.PDF")]
    assert run.resolve_papers(entries, {"2601.00001", "2601.00002"}, tmp_path) == {
        "2601.00001": "2601.00001", "2601.00002": "my-copy-33333333"}


def test_a_paper_that_is_missing_ambiguous_or_not_ready_stops_the_run_naming_each(tmp_path):
    entries = [entry("a-11111111", filename="2601.00002.pdf"), entry("b-22222222", filename="2601.00002.pdf"),
               entry("c-33333333", state="parsing", filename="2601.00003.pdf")]
    with pytest.raises(SystemExit) as e:
        run.resolve_papers(entries, {"2601.00001", "2601.00002", "2601.00003"}, tmp_path)
    msg = str(e.value)
    assert "2601.00001: not in the app's library" in msg
    assert "2601.00002: matches 2 library papers" in msg
    assert "2601.00003: library paper c-33333333 is parsing, not ready" in msg


def test_a_paper_map_overrides_the_automatic_match(tmp_path):
    entries = [entry("a-11111111", filename="2601.00001.pdf"), entry("z-99999999", filename="scan.pdf")]
    assert run.resolve_papers(entries, {"2601.00001"}, tmp_path, {"2601.00001": "z-99999999"}) == {"2601.00001": "z-99999999"}
    with pytest.raises(SystemExit, match="2601.00001: not in the app's library"):
        run.resolve_papers(entries, {"2601.00001"}, tmp_path, {"2601.00001": "gone"})


def test_a_local_pdf_whose_hash_no_library_paper_has_refuses_an_id_or_name_match(tmp_path):
    (tmp_path / "2601.00001.pdf").write_bytes(b"%PDF-mine")
    entries = [entry("other-11111111", filename="2601.00001.pdf", sha256="not-the-same")]
    with pytest.raises(SystemExit) as e:
        run.resolve_papers(entries, {"2601.00001"}, tmp_path)
    assert "2601.00001: other-11111111 matches by id or file name, but its PDF differs" in str(e.value)
    assert run.resolve_papers(entries, {"2601.00001"}, tmp_path, {"2601.00001": "other-11111111"}) == {
        "2601.00001": "other-11111111"}
    # no local PDF: nothing to compare, the name match stands
    assert run.resolve_papers(entries, {"2601.00001"}, tmp_path / "none") == {"2601.00001": "other-11111111"}


def test_a_paper_map_file_must_be_an_object_of_strings(tmp_path):
    f = tmp_path / "m.json"
    f.write_text('{"2601.00001": "z-1"}')
    assert run.load_paper_map(f) == {"2601.00001": "z-1"}
    for bad in ('["x"]', '{"a": 1}', "not json"):
        f.write_text(bad)
        with pytest.raises(SystemExit):
            run.load_paper_map(f)
    with pytest.raises(SystemExit):
        run.load_paper_map(tmp_path / "absent.json")


@pytest.fixture
def uploaded_library(start_tutor, tmp_path):
    """An app whose only paper was uploaded: its library id is <slug>-<hash>, not the golden paper's id."""
    pdf = make_pdf(["the golden paper's own PDF"])
    data = tmp_path / "data"
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(data / "library", "upload-1a2b3c4d", blocks, pdf=pdf, filename="renamed scan.pdf")
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / f"{PAPER}.pdf").write_bytes(pdf)
    return start_tutor(data=data), papers


def test_goldens_are_run_against_the_library_id_and_both_ids_are_recorded(uploaded_library, engine, tmp_path):
    srv, papers = uploaded_library
    engine.script(*[responder()] * 5)
    out = tmp_path / "r"
    assert run.main(["--tutor", srv.base, "--model-label", "m1", "--goldens", str(GOLDENS), "--out", str(out),
                     "--no-pilot", "--only", QS[0], "--papers-dir", str(papers)]) == 0
    r = records(out)[0]
    assert r["paper"] == PAPER and r["library_id"] == "upload-1a2b3c4d" and not r["error"]


def test_a_golden_paper_the_library_lacks_stops_the_run_before_any_call(uploaded_library, engine, tmp_path, capsys):
    srv, papers = uploaded_library
    (papers / f"{PAPER}.pdf").write_bytes(b"%PDF-another file")   # no longer the library's bytes, and the name differs too
    out = tmp_path / "r"
    code = run.main(["--tutor", srv.base, "--model-label", "m1", "--goldens", str(GOLDENS), "--out", str(out),
                     "--no-pilot", "--only", QS[0], "--papers-dir", str(papers)])
    assert code == 2 and records(out) == [] and len(engine.chat_requests()) == 0
    assert f"{PAPER}: not in the app's library" in capsys.readouterr().err
    # the explicit map rescues it
    pm = tmp_path / "map.json"
    pm.write_text(json.dumps({PAPER: "upload-1a2b3c4d"}))
    engine.script(responder())
    assert run.main(["--tutor", srv.base, "--model-label", "m1", "--goldens", str(GOLDENS), "--out", str(out),
                     "--no-pilot", "--only", QS[0], "--papers-dir", str(papers), "--paper-map", str(pm)]) == 0
    assert records(out)[0]["library_id"] == "upload-1a2b3c4d"


def test_a_resume_that_resolves_a_paper_to_another_library_id_is_refused(uploaded_library, engine, tmp_path, capsys):
    srv, papers = uploaded_library
    out = tmp_path / "r"
    out.mkdir()
    old = {"runner_version": 1, "id": QS[1], "paper": PAPER, "model_label": "m1", "condition": "full", "repeat": 0,
           "error": "", "library_id": "old-library-id"}
    (out / "results.jsonl").write_text(json.dumps(old) + "\n" + json.dumps({**old, "id": QS[2], "library_id": None}) + "\n")
    code = run.main(["--tutor", srv.base, "--model-label", "m1", "--goldens", str(GOLDENS), "--out", str(out),
                     "--no-pilot", "--only", QS[0], "--papers-dir", str(papers)])
    err = capsys.readouterr().err
    assert code == 2 and len(engine.chat_requests()) == 0
    assert PAPER in err and "old-library-id" in err and "upload-1a2b3c4d" in err and "new --out" in err
    # records without a library_id are ignored: only those finished calls remain
    (out / "results.jsonl").write_text(json.dumps({**old, "library_id": None}) + "\n")
    engine.script(responder())
    assert run.main(["--tutor", srv.base, "--model-label", "m1", "--goldens", str(GOLDENS), "--out", str(out),
                     "--no-pilot", "--only", QS[0], "--papers-dir", str(papers)]) == 0


def test_a_versioned_id_of_a_heldout_paper_is_still_heldout(fake_heldout, tmp_path):
    assert common.split_of(PAPER + "v2") == "heldout" and common.split_of(PAPER + "x2") == "dev"
    doc = json.loads((FIX / "goldens_synth.json").read_text())
    doc["paper"] = PAPER + "v2"
    by_content = tmp_path / "other.json"
    by_content.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="heldout split"):
        run.collect_goldens([by_content], "dev")
    by_name = tmp_path / f"{PAPER}v2.json"
    by_name.write_text("not even json")      # refused by name, before it is opened
    with pytest.raises(SystemExit, match="held-out paper"):
        run.collect_goldens([by_name], "dev")
