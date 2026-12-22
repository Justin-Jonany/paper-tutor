"""evals/run_frontier.py with a fake `claude` command: no cloud call, no real papers."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT, FIX, make_package

sys.path.insert(0, str(ROOT / "evals"))
import common  # noqa: E402
import grade  # noqa: E402
import run_frontier  # noqa: E402

GOLDENS = FIX / "goldens_synth.json"
PAPER = "2608.26762"
_, ITEMS = common.load_goldens(GOLDENS)
BY_ID = {i["id"]: i for i in ITEMS}
Q1, Q2 = f"{PAPER}-q01", f"{PAPER}-q02"
FU = f"{PAPER}-f01"

# Reads the prompt on stdin, logs it, answers like `claude -p --output-format json`. FAIL_FIRST names a file
# whose existence means "this call already failed once".
FAKE = r'''
import json, os, sys
prompt = sys.stdin.read()
log, mode = sys.argv[1], sys.argv[2]
open(log, "a").write(json.dumps({"prompt": prompt, "cwd": os.getcwd(), "argv": sys.argv[3:]}) + "\n")
n = sum(1 for _ in open(log))
if mode == "fail_first" and n == 1:
    print("boom", file=sys.stderr); sys.exit(1)
if mode == "limit":
    print(json.dumps({"is_error": True, "result": "You have hit your usage limit"})); sys.exit(1)
if mode == "always_fail":
    sys.exit(1)
print(json.dumps({"is_error": False, "result": "ANSWER %d" % n, "total_cost_usd": 0.01,
                  "usage": {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 20, "output_tokens": 7},
                  "modelUsage": {"claude-fake-1": {}}}))
'''


@pytest.fixture
def arm(tmp_path):
    lib = tmp_path / "library"
    lib.mkdir()
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(lib, PAPER, blocks=blocks, source="arxiv")
    script = tmp_path / "fake.py"
    script.write_text(FAKE)
    log = tmp_path / "calls.jsonl"

    def go(mode="ok", *extra, out="out"):
        cmd = f"{sys.executable} {script} {log} {mode}"
        rc = run_frontier.main(["--library", str(lib), "--model-label", "fr", "--goldens", str(GOLDENS),
                                "--out", str(tmp_path / out), "--papers-dir", str(tmp_path / "no-pdfs"),
                                "--claude-cmd", cmd, *extra])
        return rc, common.read_jsonl(tmp_path / out / "results.jsonl")[0]

    def calls():
        return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []

    go.calls, go.tmp, go.lib = calls, tmp_path, lib
    return go


def test_the_prompt_has_the_paper_and_the_question_and_no_notes(arm, tmp_path, monkeypatch):
    sysmd = tmp_path / "ctx" / "system.md"
    sysmd.parent.mkdir()
    sysmd.write_text("SYSTEM RULES")
    (sysmd.parent / "notes.md").write_text("PERSONAL-NOTE-MARKER")
    monkeypatch.setattr(run_frontier, "SYSTEM_MD", sysmd)
    rc, recs = arm("ok", "--only", Q1)
    assert rc == 0 and len(recs) == 1
    p = arm.calls()[0]["prompt"]
    paper = run_frontier.library.paper_from_blocks(json.loads((FIX / "synth" / "blocks.json").read_text()), PAPER)
    assert p.startswith("SYSTEM RULES")
    assert BY_ID[Q1]["turns"][0] in p
    assert all(s["text"] in p for s in paper["sections"] if s["text"])   # every section, appendix too
    assert "PERSONAL-NOTE-MARKER" not in p
    assert Path(arm.calls()[0]["cwd"]) != Path.cwd()                     # not the repo


def test_the_cli_is_run_with_tools_off(arm):
    cmd = run_frontier.CLAUDE_CMD
    for flag in ("--tools", "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--setting-sources") + 1] == ""


def test_the_result_line_is_what_grade_and_report_read(arm):
    rc, recs = arm("ok", "--only", Q1)
    r = recs[0]
    assert (r["id"], r["paper"], r["model_label"], r["condition"], r["repeat"], r["kind"]) == (Q1, PAPER, "fr", "A", 0, "question")
    assert r["answer"] == "ANSWER 1" and not r["error"] and r["tool_calls"] == []
    assert r["prompt_tokens"] == 123 and r["completion_tokens"] == 7 and r["model"] == "claude-fake-1"
    assert r["wall_s"] > 0 and r["total_s"] > 0 and r["split"] == "dev"
    # grade.py takes the file without change
    gr = grade.main(["--results", str(arm.tmp / "out" / "results.jsonl"), "--goldens", str(GOLDENS)])
    grades = common.read_jsonl(arm.tmp / "out" / "grades.jsonl")[0]
    assert gr == 0 and [g["id"] for g in grades] == [Q1] and grades[0]["outcome"] in grade.LABELS + ("needs_judge",)


def test_figure_questions_are_left_out_and_counted(arm, tmp_path, capsys):
    d = json.loads(GOLDENS.read_text())
    d["questions"][0]["category"] = "figure"
    other = tmp_path / "with-figure.json"
    other.write_text(json.dumps(d))
    rc, recs = arm("ok", "--goldens", str(other), "--only", f"{Q1},{Q2}")
    assert rc == 0 and [r["id"] for r in recs] == [Q2] and len(arm.calls()) == 1
    assert "left out 1 figure question(s)" in capsys.readouterr().out


def test_a_rerun_skips_finished_items(arm):
    arm("ok", "--only", f"{Q1},{Q2}")
    assert len(arm.calls()) == 2
    rc, recs = arm("ok", "--only", f"{Q1},{Q2}")
    assert rc == 0 and len(arm.calls()) == 2 and len(recs) == 2


def test_a_followup_sends_the_first_answer_in_its_second_prompt(arm):
    rc, recs = arm("ok", "--only", FU)
    assert rc == 0 and len(arm.calls()) == 2
    t1, t2 = BY_ID[FU]["turns"]
    second = arm.calls()[1]["prompt"]
    assert t1 in second and "ASSISTANT: ANSWER 1" in second and second.rstrip().count(t2) == 1
    assert recs[0]["answer"] == "ANSWER 2" and recs[0]["engine_calls"] == 2 and len(recs[0]["turns"]) == 2


def test_a_failing_call_is_recorded_and_retried_once(arm):
    rc, recs = arm("fail_first", "--only", Q1)
    assert rc == 0 and [bool(r["error"]) for r in recs] == [True, False]
    assert recs[0]["error_kind"] == "cli"
    assert len(arm.calls()) == 2


def test_a_second_failure_is_not_retried_again_on_rerun(arm):
    assert arm("always_fail", "--only", Q1)[0] == 1
    assert len(arm.calls()) == 2                         # first try plus the one retry
    rc, recs = arm("always_fail", "--only", Q1)
    assert rc == 1 and len(arm.calls()) == 2 and len(recs) == 2


def test_a_usage_limit_stops_the_run(arm):
    rc, recs = arm("limit", "--only", f"{Q1},{Q2}")
    assert rc == 3 and len(arm.calls()) == 1 and recs[0]["error_kind"] == "limit"


def test_the_call_cap_counts_calls_made_before(arm):
    arm("ok", "--only", Q1)
    rc, recs = arm("ok", "--only", f"{Q1},{Q2}", "--max-calls", "1")
    assert rc == 4 and len(arm.calls()) == 1


def test_held_out_ids_are_refused(arm, tmp_path):
    held = tmp_path / "2608.12875.json"
    held.write_text("{}")
    rc = run_frontier.main(["--library", str(arm.lib), "--model-label", "fr", "--goldens", str(held),
                            "--out", str(tmp_path / "o2"), "--claude-cmd", "false"])
    assert rc == 2 and not arm.calls()
    assert run_frontier.main(["--library", str(arm.lib), "--model-label", "fr", "--split", "heldout",
                              "--out", str(tmp_path / "o3"), "--claude-cmd", "false"]) == 2
    assert run_frontier.main(["--library", str(arm.lib), "--model-label", "fr", "--out", str(tmp_path / "heldout" / "x"),
                              "--claude-cmd", "false"]) == 2


def test_the_default_command_is_the_judge_style_cli_with_the_chosen_model(monkeypatch, arm):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["cwd"] = cmd, kw["cwd"]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"result": "x", "usage": {"output_tokens": 1}, "modelUsage": {"m": {}}}), "")
    monkeypatch.setattr(run_frontier.subprocess, "run", fake_run)
    rc = run_frontier.main(["--library", str(arm.lib), "--model-label", "fr", "--goldens", str(GOLDENS), "--out", str(arm.tmp / "d"),
                            "--papers-dir", str(arm.tmp / "no-pdfs"), "--only", Q1, "--model", "opus"])
    assert rc == 0 and seen["cmd"][:4] == ["claude", "-p", "--model", "opus"] and "--tools" in seen["cmd"]


def test_a_limit_on_two_runs_does_not_use_up_the_items_tries(arm):
    assert arm("limit", "--only", Q1)[0] == 3
    assert arm("limit", "--only", Q1)[0] == 3
    before = len(arm.calls())
    rc, recs = arm("ok", "--only", Q1)
    assert rc == 0 and len(arm.calls()) - before == 1
    assert [bool(r["error"]) for r in recs] == [True, True, False]


def test_a_missing_cli_stops_the_run_and_costs_no_tries_or_calls(arm, tmp_path, capsys):
    out = "missing"
    cmd = "/nonexistent/claude -p"
    args = ["--library", str(arm.lib), "--model-label", "fr", "--goldens", str(GOLDENS), "--out", str(tmp_path / out),
            "--papers-dir", str(tmp_path / "no-pdfs"), "--only", f"{Q1},{Q2}"]
    assert run_frontier.main(args + ["--claude-cmd", cmd]) == 3
    err = capsys.readouterr().err
    recs = common.read_jsonl(tmp_path / out / "results.jsonl")[0]
    assert [r["error_kind"] for r in recs] == ["start"] and "could not be started" in err   # stopped at once
    n = len(arm.calls())
    stub = f"{sys.executable} {tmp_path / 'fake.py'} {tmp_path / 'calls.jsonl'} ok"
    # --max-calls 2 would refuse the second item if the start error had been counted as calls
    assert run_frontier.main(args + ["--claude-cmd", stub, "--max-calls", "2"]) == 0
    assert len(arm.calls()) - n == 2


def test_three_failed_calls_in_a_row_stop_the_run_and_leave_the_rest_untouched(arm):
    rc, recs = arm("always_fail", "--only", f"{Q1},{Q2},{FU}")
    assert rc == 3 and len(arm.calls()) == 3                  # Q1 twice, Q2 once
    assert {r["id"] for r in recs} == {Q1, Q2}
    rc, recs = arm("ok", "--only", f"{Q1},{Q2},{FU}")
    assert rc == 1 and {r["id"] for r in recs if not r["error"]} == {Q2, FU}   # Q1 had its two tries
