"""evals/run.py against the real tutor.py and the fake engine: no models, no real papers."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import ROOT, FIX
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
    return run.main(["--tutor", tutor.base, "--model-label", label, "--goldens", str(goldens),
                     "--out", str(out), *extra])


def records(out):
    return common.read_jsonl(Path(out) / "results.jsonl")[0]


def test_a_small_run_records_everything(tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 20)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", ",".join(QS), "--app-temperature", "0.2") == 0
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
    recs = records(out)
    assert code == 1 and len(recs) == 3 and all(r["error_kind"] == "connection" for r in recs)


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
           "--goldens", str(GOLDENS), "--out", str(out), "--no-pilot"]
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


def test_a_failed_pilot_does_not_unlock_the_full_run(tutor_server, engine, tmp_path):
    engine.script(Turn(status=500), *[responder()] * 5)
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--pilot", "2", "--only", ",".join(QS)) == 1
    assert runner(tutor_server, out, "--only", ",".join(QS)) == 2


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


def test_heldout_final_run_writes_to_a_separate_folder_and_warns(fake_heldout, tutor_server, engine, tmp_path, capsys):
    engine.script(*[responder()] * 5)
    out = tmp_path / "results" / "run1"
    assert runner(tutor_server, out, "--split", "heldout", "--final-run", "--no-pilot", "--only", QS[0]) == 0
    cap = capsys.readouterr()
    assert "HELD-OUT RUN" in cap.err
    assert not out.exists()
    recs = records(tmp_path / "results" / "heldout" / "run1")
    assert len(recs) == 1 and recs[0]["split"] == "heldout"
    assert BY_ID[QS[0]]["turns"][0] not in cap.out + cap.err


def test_final_run_without_heldout_is_refused(tutor_server, tmp_path):
    assert runner(tutor_server, tmp_path / "r", "--final-run", "--no-pilot") == 2


def test_the_real_split_lists_are_the_five_papers():
    assert set(common.DEV_PAPERS) == {"2611.32917", "2610.34887"}
    assert set(common.HELDOUT_PAPERS) == {"2608.12875", "2610.12083", "2611.20423"}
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


def test_an_app_without_the_new_fields_gets_nothing_extra_and_the_record_says_so(tutor_server, engine, tmp_path, monkeypatch):
    # an old app: /api/health has no temperature, and 'done' has no totals or cap_hit
    real = run.app_health
    monkeypatch.setattr(run, "app_health", lambda url, timeout=30: {k: v for k, v in real(url).items()
                                                                   if k not in ("temperature", "model")})
    real_chat = run.chat_turn
    sent = []

    def chat(url, key, messages, timeout, sampling=None):
        sent.append(sampling)
        t = real_chat(url, key, messages, timeout, sampling)
        for k in ("prompt_tokens_total", "completion_tokens_total", "gen_seconds", "engine_calls", "cap_hit"):
            t["done"].pop(k, None)
        return t
    monkeypatch.setattr(run, "chat_turn", chat)
    engine.script(call("search", query="plots"), responder())
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1], "--app-temperature", "0.3") == 0
    r = records(out)[0]
    assert sent and all(not x for x in sent)
    assert r["seed_sent"] is False and r["temperature_sent"] is False and r["temperature"] == 0.3
    assert r["model"] is None and r["gen_seconds"] is None and r["cap_hit"] is False
    assert all("seed" not in c["body"] for c in engine.chat_requests())


def test_cap_hit_comes_from_the_app_when_it_reports_it(tutor_server, engine, tmp_path):
    six = Turn(tool_calls=[("search", {"query": f"plots {i}"}) for i in range(6)])
    engine.script(six, responder())
    out = tmp_path / "r"
    assert runner(tutor_server, out, "--no-pilot", "--only", QS[1]) == 0
    r = records(out)[0]
    assert r["cap_hit"] is True and r["engine_calls"] == 2
    assert r["prompt_tokens_total"] > r["prompt_tokens"]   # the totals cover both engine calls


def test_a_bad_temperature_argument_is_refused(tutor_server, tmp_path):
    assert runner(tutor_server, tmp_path / "r", "--no-pilot", "--temperature", "3") == 2
