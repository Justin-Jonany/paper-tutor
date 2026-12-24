"""prepare.py with Claude's calls beside each other: what runs together, what waits, what is saved, how it ends."""
import json
import threading
import time
from pathlib import Path

import pytest

import library
import prepare
from conftest import make_doc_pdf, make_package
from standin import alive, wait_for
from test_prepare import LONG, PID, TEXT_OK, App, blocks_of, change_a_block

WORDS = ("alpha", "bravo", "charlie")   # one paragraph each, so one text unit each


class Claude:
    """A stand-in for run_claude whose calls wait until the test lets each one go. A call is named after what it was
    given ("alpha", "bravo", ..., "tables", "summary"), after its paper's mark."""

    def __init__(self, monkeypatch):
        self.lock = threading.Lock()
        self.started, self.ended, self.given = [], [], {}
        self.gates, self.fail, self.open = {}, {}, False
        monkeypatch.setattr(prepare, "run_claude", self.run)

    def run(self, folder, prompt, schema, stop, timeout):
        if "tables" in schema["properties"]:
            text, name = (folder / "blocks.txt").read_text(), "tables"
        elif "notes" in schema["properties"]:
            text = (folder / "blocks.txt").read_text()
            name = next((w for w in WORDS if w in text), "equation")
        else:
            text, name = (folder / "sections.txt").read_text(), "summary"
        name = ("two:" if "second paper" in text else "") + name
        with self.lock:
            self.started.append(name)
            self.given[name] = text
            gate = self.gates.setdefault(name, threading.Event())
        while not (self.open or gate.is_set()):
            if stop():
                raise prepare.Aborted()
            time.sleep(0.01)
        if name in self.fail:
            raise prepare.ClaudeFailed(self.fail[name])
        with self.lock:
            self.ended.append(name)
        block = text.split("[")[2].split("]")[0] if name not in ("summary", "tables") else ""
        if name.endswith("summary"):
            return {"summary": "All of it."}, {"model": "stub"}
        if name.endswith("tables"):
            return {"tables": [], "equations": []}, {"model": "stub"}
        sid = text.split("## [")[1].split("]")[0]
        return ({**TEXT_OK, "sections": [{"sid": sid, "text": f"About {name}."}],
                 "terms": [{"term": name, "meaning": "a word", "block": block}]}, {"model": "stub"})

    def release(self, *names):
        for n in names:
            with self.lock:
                self.gates.setdefault(n, threading.Event()).set()


def paper(tag=""):
    data = blocks_of(*[f"The {w} paragraph says enough{tag}." for w in WORDS])
    data["sections"] = [{"id": f"s{i}", "title": f"{i} Part"} for i in (1, 2, 3)]
    for i, b in enumerate(data["blocks"], 1):
        b["section"] = f"s{i}"
    return data


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "PART_CHARS", 30)
    made = []

    def build(*pids, ask=None, **kw):
        lib = library.Library(tmp_path / "library")
        for i, pid in enumerate(pids or [PID]):
            if not (lib.root / pid).exists():
                make_package(lib.root, pid, paper(" in the second paper" if i else ""), pdf=make_doc_pdf(1))
        p = prepare.Preparer(library=lambda: lib, gate=threading.Lock(), engine_url=lambda: "",
                             engine_state=lambda: (True, "", "m", False), idle=0, retry_pause=0, **kw)
        monkeypatch.setattr(p, "_table_jobs", lambda pid, job: [])
        monkeypatch.setattr(p, "_run_child", lambda cmd, pid, job: b"")
        if ask:
            monkeypatch.setattr(p, "_ask_model", ask)
        made.append(p)
        return p
    claude = Claude(monkeypatch)
    yield build, claude, tmp_path / "library"
    claude.open = True
    for p in made:
        p.stop()


def saved(root, pid=PID):
    path = root / pid / prepare.WORK
    return sorted(json.loads(path.read_text())["claude"]["units"]) if path.exists() else []


def ready(p, pid=PID):
    assert wait_for(lambda: p.state(pid)["state"] == "ready", LONG), p.state(pid)


def local_answer(pid, job, body):
    return json.dumps({"text": "A part.", "notes": [], "terms": [], "questions": [], "summary": "All."})


# ---- what runs together ------------------------------------------------------------
def test_text_units_run_together_the_summary_waits_and_the_card_counts_parts(rig):
    build, claude, root = rig
    p = build()
    p.start()
    p.request(PID, "claude")
    assert wait_for(lambda: sorted(claude.started) == sorted(WORDS), LONG), claude.started
    s = p.state(PID)
    assert (s["state"], s["why"], s["done"], s["total"]) == ("preparing", "reading the paper", 0, 4)
    seen = [0]
    for k, word in enumerate(("charlie", "alpha"), 1):
        claude.release(word)
        assert wait_for(lambda: p.state(PID)["done"] == k, LONG)
        seen.append(k)
        assert len(saved(root)) == k   # each saved as it ends
    time.sleep(0.8)
    assert "summary" not in claude.started
    claude.release("bravo")
    assert wait_for(lambda: "summary" in claude.started, LONG)
    s = p.state(PID)
    assert (s["why"], s["done"]) == ("writing the summary", 3)
    claude.release("summary")
    ready(p)


def test_two_papers_run_together_under_one_cap_text_first(rig, monkeypatch):
    build, claude, root = rig
    monkeypatch.setattr(prepare, "CLAUDE_CALLS", 5)   # each paper has four text units
    monkeypatch.setattr(prepare, "MAX_EQUATIONS", 1)
    p = build(PID, "other")
    for pid in (PID, "other"):   # an equation gives each paper a "tables" unit, listed before the other paper's text
        path = p.lib().blocks_path(pid)
        data = json.loads(path.read_text())
        data["blocks"].append(dict(data["blocks"][0], id="b9", type="equation", text="a = b", flags=["garbled_math"]))
        path.write_text(json.dumps(data))
        p.request(pid, "claude")
    for pid in (PID, "other"):   # both planned before any call is started, as when their tables are already listed
        p._step(pid, p._load()[pid])
    p._dispatch()
    assert wait_for(lambda: len(claude.started) == 5, LONG)
    time.sleep(0.8)
    assert len(claude.started) == 5, claude.started
    assert not [n for n in claude.started if n.endswith("tables")]   # the text units of both go before either
    assert any(n.startswith("two:") for n in claude.started) and any(not n.startswith("two:") for n in claude.started)
    p.start()
    claude.open = True
    ready(p)
    ready(p, "other")


@pytest.mark.parametrize("held", ["claude", "local"])
def test_neither_writer_holds_back_the_other(rig, held):
    build, claude, root = rig
    stuck = threading.Event()

    def ask(pid, job, body):
        if held == "local":
            stuck.wait(LONG)
        return local_answer(pid, job, body)

    p = build("mine", "other", ask=ask)
    p.start()
    p.request("mine", "claude")
    p.request("other", "local")
    if held == "claude":
        ready(p, "other")
        assert p.state("mine")["state"] == "preparing"
    else:
        claude.open = True
        ready(p, "mine")
        assert p.state("other")["state"] == "preparing"
    stuck.set()


# ---- what is kept -------------------------------------------------------------------
def test_a_cancel_keeps_every_finished_unit(rig):
    build, claude, root = rig
    p = build()
    p.start()
    p.request(PID, "claude")
    assert wait_for(lambda: len(claude.started) == 3, LONG)
    claude.release("alpha", "charlie")   # at once: neither save may lose the other
    assert wait_for(lambda: len(saved(root)) == 2, LONG)
    p.cancel(PID)
    assert wait_for(lambda: not p._calls, LONG)
    assert len(saved(root)) == 2
    claude.started.clear()
    claude.open = True
    p.request(PID, "claude")
    ready(p)
    assert claude.started == ["bravo", "summary"]


def test_a_failed_unit_lets_the_others_finish_starts_no_more_and_falls_back_once(rig, monkeypatch):
    build, claude, root = rig
    monkeypatch.setattr(prepare, "CLAUDE_CALLS", 2)
    fell = []
    p = build(ask=local_answer)
    real = p._fall_back
    monkeypatch.setattr(p, "_fall_back", lambda *a: fell.append(a[2]) or real(*a))
    p.start()
    p.request(PID, "claude")
    assert wait_for(lambda: len(claude.started) == 2, LONG)
    claude.fail["alpha"] = "Claude's usage limit was reached"
    claude.release("alpha")
    assert wait_for(lambda: "one part failed" in p.state(PID)["why"], LONG)
    time.sleep(0.8)
    assert len(claude.started) == 2 and not fell   # the third unit is not sent, the second is left running
    claude.release("bravo")
    ready(p)
    assert fell == ["Claude's usage limit was reached"] and p.state(PID)["by"] == "local"
    assert len(saved(root)) == 1
    claude.fail.clear()
    claude.started.clear()
    claude.open = True
    p.request(PID, "claude")
    assert wait_for(lambda: p.pack(PID)[0]["by"] == "claude", LONG)
    assert sorted(claude.started) == ["alpha", "charlie", "summary"]


def test_the_pack_does_not_depend_on_the_order_the_calls_ended_in(rig, monkeypatch):
    build, claude, root = rig
    made = []
    for calls, order in ((1, WORDS), (8, WORDS[::-1])):   # one at a time, then together and ending backwards
        monkeypatch.setattr(prepare, "CLAUDE_CALLS", calls)
        claude.gates.clear()
        claude.started.clear()
        p = build()
        p.start()
        p.request(PID, "claude")
        assert wait_for(lambda: len(claude.started) == min(calls, 3), LONG)
        for k, word in enumerate(order, 1):
            claude.release(word)
            assert wait_for(lambda: len(saved(root)) == k, LONG)
        assert wait_for(lambda: "summary" in claude.started, LONG)
        sent = claude.given["summary"]
        claude.release("summary")
        ready(p)
        pack = dict(p.pack(PID)[0])
        del pack["created"]
        made.append((pack, sent))
        p.stop()
    assert made[0] == made[1]


# ---- what must not stop the others ----------------------------------------------------
def test_a_failure_after_a_restart_still_falls_back_once(rig, monkeypatch):
    build, claude, root = rig
    p = build()
    p.start()
    p.request(PID, "claude")
    assert wait_for(lambda: len(claude.started) == 3, LONG)
    p.stop()
    claude.started.clear()
    claude.fail.update({w: "Claude's usage limit was reached" for w in WORDS})
    claude.open = True
    fell = []
    q = build(ask=local_answer)
    real = q._fall_back
    monkeypatch.setattr(q, "_fall_back", lambda *a: fell.append(a[2]) or real(*a))
    q.start()
    ready(q)
    assert q.state(PID)["by"] == "local" and len(fell) == 1
    assert sorted(claude.started) == sorted(WORDS)   # none twice


def test_a_thread_that_cannot_be_started_is_tried_again(rig, monkeypatch):
    build, claude, root = rig
    claude.open = True
    real, refused = threading.Thread.start, []

    def start(self):
        if self.name == "prepare-call" and not refused:
            refused.append(True)
            raise RuntimeError("can't start new thread")
        real(self)
    monkeypatch.setattr(threading.Thread, "start", start)
    p = build()
    p.start()
    p.request(PID, "claude")
    ready(p)
    p.stop()
    assert refused and not p._calls


def test_listing_a_later_papers_tables_does_not_hold_back_an_earlier_papers_calls(rig, monkeypatch):
    build, claude, root = rig
    p = build("mine", "other")
    listed = threading.Event()
    monkeypatch.setattr(p, "_table_jobs", lambda pid, job: (pid == "other" and listed.wait(LONG), [])[1])
    p.request("mine", "claude")
    p.request("other", "claude")
    p.start()
    try:
        assert wait_for(lambda: len(claude.started) == 3, 10), claude.started
    finally:
        listed.set()


# ---- how it ends ----------------------------------------------------------------------
def long_paper():
    return blocks_of(*[f"Paragraph {chr(65 + i % 26)} " + "of plain words " * 500 for i in range(30)])   # several parts


@pytest.mark.parametrize("how", ["cancel", "delete", "parse", "quit"])
def test_every_running_program_is_ended_and_no_folder_is_left(start_tutor, tmp_path, how):
    a = App(start_tutor, tmp_path, long_paper())
    a.mode("hang")
    a.press()
    parts = lambda: a.calls()   # noqa: E731
    assert wait_for(lambda: len(parts()) >= 3, LONG), parts()
    calls = parts()
    assert all(alive(c["pid"]) for c in calls)
    if how == "cancel":
        a.req("DELETE", f"/api/papers/{PID}/prepare")
    elif how == "delete":
        assert a.req("DELETE", f"/api/papers/{PID}")[0] == 200
    elif how == "parse":
        change_a_block(a.data / "library" / PID / "blocks.json")
    else:
        a.stop()
    assert wait_for(lambda: not any(alive(c["pid"]) for c in calls), 10)
    assert wait_for(lambda: not any(Path(c["cwd"]).exists() for c in calls), 10)
