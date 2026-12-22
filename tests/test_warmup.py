"""Warm-up (warmup.py, tutor.warm_paper): the app reads the open paper into the model before the first question. The
scheduling is tested with a scripted `run`; the work itself on the stand-in `llama-server` (tests/stand_in_llama.py), whose
one slot remembers the last prompt, reports `cache_n` and saves and restores it. Nothing waits on a clock: a held read is
released by a file, and every wait is on a condition. No real model."""
import json
import signal
import threading
import time

import pytest

import tablequeue
import warmup
from conftest import FIX, PAPER_ID, make_package
from standin import alive, wait_for
from tablequeue import Aborted
from tablepaper import make_table_paper, markdown, rows_of
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (srv is a fixture)
from test_models import F9, F27, api, app_proc, idle, make, models_of, rig, wait_app_loaded, wait_loaded  # noqa: F401  (fixtures and helpers)
from test_paper_cache import add_paper, ask_paper, load, pc, slot_calls, slot_files
from test_tables_app import TP, marked, reading, tapi, tlog  # noqa: F401  (tapi is a fixture)

LONG = 30


def make_warm(run, idle=0.0, cut_tables=None):
    gate = threading.Lock()
    return warmup.WarmUp(gate=gate, run=run, cut_tables=cut_tables, idle=idle), gate


def free(gate):
    got = gate.acquire(blocking=False)
    if got:
        gate.release()
    return got


# ---- the scheduling, with a scripted run -------------------------------------------------------
def test_a_request_runs_the_warm_up_and_the_state_follows_it():
    began, finish, seen = threading.Event(), threading.Event(), []

    def run(paper, stop, reading):
        seen.append(paper)
        reading()
        began.set()
        assert finish.wait(LONG)
        return True
    w, gate = make_warm(run)
    assert w.state() == {"paper": None, "state": "none"} and not w.blocking()
    w.start()
    try:
        w.request("p1")
        assert began.wait(LONG)
        assert w.state() == {"paper": "p1", "state": "reading"} and w.blocking() and not free(gate)
        finish.set()
        assert wait_for(lambda: w.state()["state"] == "ready", LONG)
        assert not w.blocking() and free(gate)
    finally:
        w.stop()
    assert seen == ["p1"]


def test_a_newer_paper_replaces_an_older_one_that_has_not_started():
    seen = []
    w, gate = make_warm(lambda paper, stop, reading: seen.append(paper) or True)
    gate.acquire()   # a question is being answered: nothing can start
    w.start()
    try:
        w.request("a")
        w.request("b")
        assert w.state() == {"paper": "b", "state": "waiting"} and w.blocking()
        gate.release()
        assert wait_for(lambda: w.state()["state"] == "ready", LONG)
    finally:
        w.stop()
    assert seen == ["b"]


def test_a_newer_paper_cuts_the_one_being_read_and_the_older_is_not_tried_again():
    seen, first_began = [], threading.Event()

    def run(paper, stop, reading):
        seen.append(paper)
        if paper == "a":
            first_began.set()
            while not stop():
                time.sleep(0.005)
            raise Aborted()
        return True
    w, gate = make_warm(run)
    w.start()
    try:
        w.request("a")
        assert first_began.wait(LONG)
        w.request("b")
        assert wait_for(lambda: w.state() == {"paper": "b", "state": "ready"}, LONG)
        assert not w.blocking() and free(gate)
    finally:
        w.stop()
    assert seen == ["a", "b"]


def test_a_cut_warm_up_waits_for_quiet_and_is_then_armed_once_more():
    calls, began = [], threading.Event()

    def run(paper, stop, reading):
        calls.append(paper)
        if len(calls) == 1:
            began.set()
            while not stop():
                time.sleep(0.005)
            raise Aborted()
        return True
    w, gate = make_warm(run, idle=3600)
    w.request("p")
    worker = threading.Thread(target=w._attempt)
    worker.start()
    assert began.wait(LONG)
    assert w.yield_now() is True   # what a question does before it takes the lock: returns once the warm-up has let go
    worker.join(LONG)
    assert free(gate) and w.blocking() and w.state() == {"paper": "p", "state": "waiting"}
    w.note_activity()   # the question ended
    assert w._attempt() is False and calls == ["p"]   # not quiet for 3600 s yet: nothing starts
    w.idle = 0.0
    assert w._attempt() is True and calls == ["p", "p"]
    assert w.state() == {"paper": "p", "state": "ready"} and not w.blocking()
    assert w._attempt() is False and calls == ["p", "p"]   # and it is not tried a third time


def test_a_warm_up_cut_again_is_armed_again_each_time_and_never_by_itself():
    calls, began = [], threading.Event()

    def run(paper, stop, reading):
        calls.append(paper)
        began.set()
        while not stop():
            time.sleep(0.005)
        raise Aborted()
    w, gate = make_warm(run, idle=3600)
    w.request("p")
    for n in (1, 2):
        began.clear()
        w.idle = 0.0   # the app has been quiet
        worker = threading.Thread(target=w._attempt)
        worker.start()
        assert began.wait(LONG)
        assert w.yield_now() is True
        worker.join(LONG)
        assert len(calls) == n and w.blocking() and w.state() == {"paper": "p", "state": "waiting"}   # armed after each cut
        w.idle = 3600
        assert w._attempt() is False and len(calls) == n   # and it does not start again without the quiet time


def test_a_skipped_or_failed_run_never_leaves_an_older_ready_and_a_switch_of_model_withdraws_it(capsys):
    outcomes, token = [True, False, True, RuntimeError("x")], ["m1"]

    def run(paper, stop, reading):
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o
    w, gate = make_warm(run)
    w._token = lambda: token[0]
    w.request("p")
    assert w._attempt() is True and w.state() == {"paper": "p", "state": "ready"}
    token[0] = "m2"   # another model was loaded: it holds nothing of this paper
    assert w.state() == {"paper": "p", "state": "none"}
    token[0] = "m1"
    w.request("p")   # asked again for the same paper: the old answer is gone at once ...
    assert w.state() == {"paper": "p", "state": "waiting"}
    assert w._attempt() is True   # ... and a run with nothing to do (no model yet) leaves "none", not the old "ready"
    assert w.state() == {"paper": "p", "state": "none"}
    w.request("p")
    assert w._attempt() is True and w.state()["state"] == "ready"
    w.request("p")
    assert w._attempt() is True and w.state() == {"paper": "p", "state": "none"}   # a failed one too
    capsys.readouterr()


def test_a_question_that_comes_while_the_warm_up_is_taking_the_lock_wins():
    calls = []
    w = None

    def cut():   # between "decide to start" and "have the lock", as a question's yield_now would
        w.yield_now()
    w, gate = make_warm(lambda paper, stop, reading: calls.append(paper) or True, cut_tables=cut)
    w.request("p")
    assert w._attempt() is False and calls == [] and free(gate) and w.blocking()


def test_the_table_queue_is_asked_to_let_go_before_the_lock_is_taken():
    order = []
    w, gate = make_warm(lambda paper, stop, reading: order.append("run") or True, cut_tables=lambda: order.append("cut"))
    w.request("p")
    assert w._attempt() is True and order == ["cut", "run"]


def test_a_failure_is_logged_with_its_words_dropped_from_the_state_and_not_tried_again(capsys):
    calls = []

    def run(paper, stop, reading):
        calls.append(paper)
        raise RuntimeError("engine said something private")
    w, gate = make_warm(run)
    w.request("p")
    assert w._attempt() is True
    assert "[warm-up] p: RuntimeError: engine said something private" in capsys.readouterr().err
    assert w.state() == {"paper": "p", "state": "none"} and not w.blocking() and free(gate)
    assert w._attempt() is False and calls == ["p"]


def test_nothing_to_do_is_not_ready_and_not_tried_again():
    w, gate = make_warm(lambda paper, stop, reading: False)
    w.request("p")
    assert w._attempt() is True
    assert w.state() == {"paper": "p", "state": "none"} and not w.blocking()


def test_a_request_for_the_paper_being_read_makes_it_be_read_again_after_and_only_for_the_open_one():
    began, finish, calls = threading.Event(), threading.Event(), []

    def run(paper, stop, reading):
        calls.append(paper)
        if len(calls) == 1:
            began.set()
            assert finish.wait(LONG)
        return True
    w, gate = make_warm(run)
    w.start()
    try:
        w.request("p")
        assert began.wait(LONG)
        w.reread("other")   # not the open paper: ignored
        w.reread("p")       # its text changed while it was being read
        finish.set()
        assert wait_for(lambda: calls == ["p", "p"] and not w.blocking(), LONG)
        assert w.state() == {"paper": "p", "state": "ready"}
    finally:
        w.stop()


def test_stopping_the_worker_cuts_a_read_in_flight_and_frees_the_lock():
    began = threading.Event()

    def run(paper, stop, reading):
        began.set()
        while not stop():
            time.sleep(0.005)
        raise Aborted()
    w, gate = make_warm(run)
    w.start()
    w.request("p")
    assert began.wait(LONG)
    w.stop()
    assert free(gate)


# ---- the work, on the stand-in llama-server ---------------------------------------------------------------
@pytest.fixture
def warm(api, monkeypatch):
    """Starts a warm-up on the app (the `api` fixture's managed one), with `idle` seconds of quiet before a cut one
    starts again."""
    app = api.app
    monkeypatch.setattr(app, "WARM", None)
    started = []

    def start(idle=0.0):
        app.WARM = app.make_warmup(idle)
        app.WARM.start()
        started.append(app.WARM)
        return app.WARM
    yield start
    for w in started:
        w.stop()


def ready(w, timeout=LONG):
    assert wait_for(lambda: w.state()["state"] == "ready" and not w.blocking(), timeout), w.state()


def counting_post(monkeypatch):
    """The warm-up's engine calls, recorded (and made as usual)."""
    sent, real = [], tablequeue.post_chat

    def post(url, body, stop, **kw):
        sent.append(body)
        return real(url, body, stop, **kw)
    monkeypatch.setattr(tablequeue, "post_chat", post)
    return sent


def test_a_warmed_paper_answers_its_first_question_on_the_fast_path(api, warm, monkeypatch):
    load(api, "9b")
    sent = counting_post(monkeypatch)
    w = warm()
    w.request(PAPER_ID)
    ready(w)
    (f,) = slot_files(api)
    assert slot_calls(api) == [{"action": "save", "filename": f.name, "active": 0}]
    # one request, with the same system text and tools a question sends, a one-token answer, and nothing written anywhere
    (body,) = sent
    assert body["id_slot"] == 0   # the chat's slot, never one a table reads on
    assert body["max_tokens"] == 1 and body["tools"] == api.app.TOOLS and body["messages"][0] == {
        "role": "system", "content": api.app.build_fixed(PAPER_ID)[0]}
    assert ok(api, "GET", "/api/chats") == {"chats": []}
    events = ask_paper(api)
    fixed = of(events, "context")[0]["fixed_tokens"]
    assert "already holds this paper" in pc(events, "context")["reason"] and pc(events, "context")["restored"] is False
    done = pc(events)
    assert done["saved"] is False and done["tokens_reused"] >= fixed > 0
    assert [c["action"] for c in slot_calls(api)] == ["save"] and slot_files(api) == [f]


def test_a_paper_with_a_saved_state_is_restored_by_the_warm_up_and_the_question_finds_it_held(api, warm, monkeypatch):
    load(api, "9b")
    ask_paper(api)
    load(api, "27b")
    load(api, "9b")   # the engine was restarted: its slot is empty, the file is still there
    sent = counting_post(monkeypatch)
    w = warm()
    w.request(PAPER_ID)
    ready(w)
    assert [c["action"] for c in slot_calls(api)] == ["save", "restore"] and sent == []
    events = ask_paper(api)
    assert "already holds this paper" in pc(events, "context")["reason"]
    assert [c["action"] for c in slot_calls(api)] == ["save", "restore"]


def test_a_paper_the_engine_already_holds_costs_nothing(api, warm, monkeypatch):
    load(api, "9b")
    ask_paper(api)
    sent = counting_post(monkeypatch)
    w = warm()
    w.request(PAPER_ID)
    ready(w)
    assert sent == [] and [c["action"] for c in slot_calls(api)] == ["save"]


@pytest.mark.parametrize("cutter", ["question", "switch", "delete"])
def test_a_question_a_switch_or_a_delete_cuts_a_warm_up_at_once_and_nothing_is_claimed_or_saved(api, warm, monkeypatch, cutter):
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "1")   # the one-token read is held until the release file exists
    add_paper(api, "second-paper", "A second paper")
    load(api, "9b")
    w = warm(idle=3600)
    paper = "second-paper" if cutter == "delete" else PAPER_ID
    w.request(paper)
    assert wait_for(lambda: w.state()["state"] == "reading", LONG)
    cache = api.app.paper_cache()
    assert cache._held is not None   # before() has run: the cache believes the slot is about to hold the paper
    answered = []
    if cutter == "question":
        t = threading.Thread(target=lambda: answered.append(ask_paper(api)))
        t.start()
        assert wait_for(lambda: w.state()["state"] != "reading", LONG)
        api.rig.release(F9)   # the question's own answer is held too
        t.join(LONG)
    elif cutter == "switch":
        assert req(api, "POST", "/api/models/select", {"id": "27b"})[0] == 202
    else:
        assert req(api, "DELETE", "/api/papers/second-paper")[0] == 200
    assert wait_for(lambda: w._running is None, LONG)
    if cutter != "question":   # a question sets it itself, for its own prompt; its context event is the proof below
        assert cache._held is None   # a cut read leaves part of the prompt in the slot: never "already holds this paper"
    assert slot_files(api) == [] or cutter == "question" and len(slot_files(api)) == 1   # a partial read is never saved
    assert w.blocking() and w.state()["state"] == "waiting"   # armed again, for when the app is quiet
    if cutter == "question":
        (events,) = answered
        assert "no saved state" in pc(events, "context")["reason"] and "already holds" not in pc(events, "context")["reason"]
        assert pc(events)["tokens_reused"] > 0 and pc(events)["saved"] is True   # what the slot had of the prompt was reused
        assert [c["action"] for c in slot_calls(api)] == ["save"]   # only the question's own, after its answer
    else:
        assert slot_calls(api) == []
    if cutter == "switch":
        wait_loaded(api.models, "27b")
    w.idle = 0.0   # quiet: the armed warm-up may go
    api.rig.release(F9)
    api.rig.release(F27)
    if cutter == "delete":
        assert wait_for(lambda: not w.blocking(), LONG)   # the paper is gone: nothing to read, nothing sent
        assert slot_calls(api) == []


def test_a_warm_up_cut_by_a_question_on_another_paper_reads_its_paper_when_the_app_is_quiet(api, warm, monkeypatch):
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "1")
    add_paper(api, "second-paper", "A second paper")
    load(api, "9b")
    w = warm(idle=3600)
    w.request(PAPER_ID)
    assert wait_for(lambda: w.state()["state"] == "reading", LONG)
    t = threading.Thread(target=lambda: ask_paper(api, "second-paper"))
    t.start()
    assert wait_for(lambda: w.state()["state"] != "reading", LONG)
    api.rig.release(F9)
    t.join(LONG)
    assert w.state() == {"paper": PAPER_ID, "state": "waiting"} and len(slot_files(api)) == 1   # only the question's state
    w.idle = 0.0
    ready(w)
    assert len(slot_files(api)) == 2   # the first paper's state, saved by the warm-up
    assert "already holds this paper" in pc(ask_paper(api), "context")["reason"]


def test_a_failed_read_is_logged_and_leaves_the_lock_the_slot_claim_and_the_files_alone(api, warm, monkeypatch, capsys):
    load(api, "9b")
    real = tablequeue.post_chat

    def broken(url, body, stop, **kw):
        raise tablequeue.ReadError("HTTP 500: engine words that must not reach the page")
    monkeypatch.setattr(tablequeue, "post_chat", broken)
    w = warm()
    w.request(PAPER_ID)
    assert wait_for(lambda: not w.blocking(), LONG)
    assert "engine words that must not reach the page" in capsys.readouterr().err
    assert idle(api.app) and slot_files(api) == [] and api.app.paper_cache()._held is None
    assert "engine words" not in json.dumps(ok(api, "GET", "/api/warm")) and w.state()["state"] == "none"
    monkeypatch.setattr(tablequeue, "post_chat", real)
    info = pc(ask_paper(api))   # the next question takes the normal path
    assert info["saved"] is True and info["restored"] is False


def test_a_failed_save_leaves_no_half_written_file_and_the_lock_free(api, warm):
    load(api, "9b")
    (api.rig.ctl / f"{F9}.slot_fail").write_text("save")
    w = warm()
    w.request(PAPER_ID)
    ready(w)
    assert slot_files(api) == [] and idle(api.app)
    events = ask_paper(api)
    assert not of(events, "error") and pc(events)["saved"] is False and "already holds" in pc(events, "context")["reason"]


def test_no_model_loaded_or_no_saved_states_means_nothing_happens(api, warm, monkeypatch):
    sent = counting_post(monkeypatch)
    w = warm()
    w.request(PAPER_ID)   # nothing is loaded
    assert wait_for(lambda: not w.blocking(), LONG)
    load(api, "9b")
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 0)   # saved states off
    w.request(PAPER_ID)
    assert wait_for(lambda: not w.blocking(), LONG)
    assert sent == [] and w.state()["state"] == "none"


# ---- with the table queue ---------------------------------------------------------------------------------
def test_the_table_queue_starts_no_read_while_a_warm_up_is_pending_and_goes_on_after_it(tapi, monkeypatch):
    app = tapi.app
    monkeypatch.setattr(app, "WARM", None)
    reading(tapi, rows_of(0))
    w = app.WARM = app.make_warmup(0.0)   # not started: it stays pending
    try:
        w.request(TP)
        tapi.start_queue(idle=0.0)
        assert wait_for(lambda: tapi.app.TABLEQ.paper_state(TP)["why"] == "waiting while the open paper is read into the model", LONG)
        assert tlog(tapi) == []
        w.start()
        assert wait_for(lambda: marked(tapi), LONG)   # the warm-up ran, then the table was read
        assert tlog(tapi) == ["start", "done"]
    finally:
        w.stop()


def test_a_paper_is_warmed_beside_the_one_table_in_flight_which_is_not_cut(tapi, monkeypatch):
    app = tapi.app
    monkeypatch.setattr(app, "WARM", None)
    reading(tapi, rows_of(0), hold=True)
    tapi.start_queue(idle=0.3)
    assert wait_for(lambda: tlog(tapi) == ["start"], LONG)
    w = app.WARM = app.make_warmup(0.3)
    w.start()
    try:
        w.request(TP)
        ready(w)
        assert [c["action"] for c in slot_calls(tapi)] == ["save"] and tlog(tapi) == ["start"]
        (tapi.rig.ctl / f"{F9}.table_release").write_text("")
        assert wait_for(lambda: marked(tapi), LONG)
        assert tlog(tapi) == ["start", "done"] and idle(app)
    finally:
        w.stop()


def test_when_the_table_readings_are_applied_to_the_open_paper_it_is_read_into_the_model_again(tapi, monkeypatch):
    app = tapi.app
    monkeypatch.setattr(app, "WARM", None)
    w = app.WARM = app.make_warmup(0.0)
    w.start()
    try:
        w.request(TP)
        ready(w)
        assert [c["action"] for c in slot_calls(tapi)] == ["save"]
        before = app.build_fixed(TP)[0]
        item = rows_of(0)
        reading(tapi, [["Item Q", *item[0][1:]], *item[1:]])   # same numbers, another name: the reading replaces the text
        tapi.start_queue(idle=0.0)
        assert wait_for(lambda: marked(tapi) and [c["action"] for c in slot_calls(tapi)] == ["save", "save"], LONG)
        ready(w)
        after = app.build_fixed(TP)[0]
        assert after != before and "Item Q" in after
        chat = ok(tapi, "POST", "/api/chats", {"paper_id": TP}, status=201)["chat"]
        from test_chats_api import ask_saved
        events = ask_saved(tapi, chat, "What is in the first table?")
        assert "already holds this paper" in pc(events, "context")["reason"]
    finally:
        w.stop()


@pytest.mark.parametrize("form", ["stateless", "saved"])
def test_a_warm_up_that_takes_the_lock_just_after_the_questions_yield_is_cut_and_the_question_is_not_refused(api, warm, monkeypatch, form):
    """The interleaving is forced: the question has yielded (nothing was running), and only then does the page ask for a
    warm-up, whose worker takes the lock and starts its long read before the question's take of the lock."""
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "1")
    load(api, "9b")
    w = warm(idle=3600)   # a cut one is armed for much later: only the first start is in play
    app, real, fired, reading = api.app, api.app.yield_tables, [], []
    chat = new_chat(api) if form == "saved" else None

    def yield_then_warm():
        real()
        if not fired:
            fired.append(1)
            w.request(PAPER_ID)
            assert wait_for(lambda: w.state()["state"] == "reading", LONG)   # it has the lock and is reading
            reading.append(1)
    monkeypatch.setattr(app, "yield_tables", yield_then_warm)
    answered = []
    ask = (lambda: ask_paper(api)) if form == "stateless" else (lambda: ask_saved(api, chat, "first"))
    t = threading.Thread(target=lambda: answered.append(ask()))
    t.start()
    assert wait_for(lambda: reading and w.state()["state"] != "reading", LONG)   # the question's next turn cut the read
    api.rig.release(F9)   # the question's own answer is held too
    t.join(LONG)
    assert len(answered) == 1 and of(answered[0], "done")
    assert len(slot_files(api)) == 1   # only the question's own save: nothing was saved from the cut read


def test_a_question_waits_for_an_answer_in_progress_and_asks_the_background_work_to_let_go_while_it_waits(api, monkeypatch):
    app, real, turns = api.app, api.app.yield_tables, []
    monkeypatch.setattr(app, "yield_tables", lambda: turns.append(1) or real())
    app.busy.acquire()   # another question is being answered
    try:
        assert app.wait_busy(0.3) is False   # refused after the wait, as before
        assert len(turns) >= 2               # and the background work was asked more than once
        got = []
        t = threading.Thread(target=lambda: got.append(app.wait_busy(LONG)))
        t.start()
        assert wait_for(lambda: len(turns) >= 4, LONG)
    finally:
        app.busy.release()
    t.join(LONG)
    assert got == [True]
    app.busy.release()


def test_ready_is_withdrawn_when_another_model_is_loaded_under_the_paper(api, warm):
    load(api, "9b")
    w = warm()
    w.request(PAPER_ID)
    ready(w)
    assert w.state() == {"paper": PAPER_ID, "state": "ready"}
    assert req(api, "POST", "/api/models/select", {"id": "27b"})[0] == 202
    wait_loaded(api.models, "27b")
    assert w.state() == {"paper": PAPER_ID, "state": "none"}   # the 27B has read nothing of it
    api.rig.release(F27)


# ---- the endpoints ----------------------------------------------------------------------------------------
def test_post_warm_takes_a_ready_paper_and_says_where_it_stands(api, warm):
    load(api, "9b")
    w = warm()
    d = ok(api, "POST", "/api/warm", {"paper": PAPER_ID})
    assert d["enabled"] is True and d["paper"] == PAPER_ID and d["state"] in ("waiting", "reading", "ready")
    assert wait_for(lambda: ok(api, "GET", "/api/warm")["state"] == "ready", LONG)
    assert set(ok(api, "GET", "/api/warm")) == {"enabled", "paper", "state"}
    assert w._open == PAPER_ID


def test_post_warm_rejects_bad_requests_and_foreign_origins(api, warm, monkeypatch):
    w = warm()
    for body in ({}, {"paper": 7}, {"paper": ""}, {"paper": "../x"}, {"paper": None}, [1], None):
        assert req(api, "POST", "/api/warm", body)[0] == 400, body
    assert req(api, "POST", "/api/warm", raw=b"{not json")[0] == 400
    assert req(api, "POST", "/api/warm", {"paper": "nope"})[1]["state"] == "none"   # not an error: nothing is asked for
    add_paper(api, "parsing-paper", "Not ready yet")
    meta = json.loads((api.dir / "library" / "parsing-paper" / "meta.json").read_text())
    (api.dir / "library" / "parsing-paper" / "meta.json").write_text(json.dumps({**meta, "state": "parsing"}))
    assert req(api, "POST", "/api/warm", {"paper": "parsing-paper"})[0] == 200
    assert req(api, "POST", "/api/warm", {"paper": PAPER_ID}, headers={"Origin": "http://evil.example"})[0] == 403
    assert req(api, "POST", "/api/warm", {"paper": PAPER_ID}, headers={"Host": "evil.example"})[0] in (403, 404)
    assert w._open is None and not w.blocking()   # none of it asked for anything
    assert req(api, "GET", "/api/warm", headers={"Host": "evil.example"})[0] == 403


def test_with_the_warm_up_off_the_endpoint_says_so_and_does_nothing(api, monkeypatch):
    monkeypatch.setattr(api.app, "WARM", None)
    assert ok(api, "GET", "/api/warm") == {"enabled": False, "paper": None, "state": "none"}
    assert ok(api, "POST", "/api/warm", {"paper": PAPER_ID}) == {"enabled": False, "paper": None, "state": "none"}


def test_with_the_warm_up_off_the_open_paper_is_still_known_to_the_table_queue_and_read_first(tapi, monkeypatch):
    app = tapi.app
    monkeypatch.setattr(app, "WARM", None)
    monkeypatch.setattr(app, "OPEN_PAPER", None)
    make_table_paper(tapi.dir / "library", "tp-2", 1, tapi.dir / "work", base=5, added="2026-12-31T00:00:00+00:00")
    assert req(tapi, "POST", "/api/warm", {"paper": "nope"})[0] == 200 and app.OPEN_PAPER is None   # unknown: nothing recorded
    assert req(tapi, "POST", "/api/warm", {"paper": "tp-2"}, headers={"Origin": "http://evil.example"})[0] == 403
    assert app.OPEN_PAPER is None
    assert ok(tapi, "POST", "/api/warm", {"paper": "tp-2"})["enabled"] is False and app.OPEN_PAPER == "tp-2"
    reading(tapi, rows_of(5), hold=True)
    monkeypatch.setattr(tapi.models, "table_slots", lambda: 1)   # one at a time, so the order shows
    tapi.start_queue(idle=0.0)
    assert wait_for(lambda: tlog(tapi) == ["start"], LONG)
    assert app.TABLEQ.paper_state("tp-2")["state"] == "reading" and app.TABLEQ.paper_state(TP)["state"] == "waiting"


# ---- the real app, as a process ---------------------------------------------------------------------------
def ok_get(t, path):
    status, body = t.get(path)
    assert status == 200, (path, status, body)
    return json.loads(body)


def post_warm(t, paper=PAPER_ID):
    c, r = t.request("POST", "/api/warm", {"paper": paper})
    try:
        return r.status, json.loads(r.read())
    finally:
        c.close()


def test_the_app_warms_the_open_paper_by_itself_and_the_first_question_finds_it_held(app_proc, rig):
    t, _ = app_proc("9b", "--warm-up", "on")
    wait_app_loaded(t, "9b")
    assert ok_get(t, "/api/warm") == {"enabled": True, "paper": None, "state": "none"}
    assert post_warm(t)[0] == 200
    assert wait_for(lambda: ok_get(t, "/api/warm")["state"] == "ready", LONG)
    log = rig.ctl / f"{F9}.slots.log"
    assert [json.loads(l)["action"] for l in log.read_text().splitlines()] == ["save"]
    status, events = t.chat({"paper": PAPER_ID, "messages": [{"role": "user", "content": "What is the design?"}]})
    assert status == 200 and "already holds this paper" in of(events, "context")[0]["paper_cache"]["reason"]


def test_the_app_stops_cleanly_with_a_warm_up_read_in_flight(app_proc, rig):
    t, _ = app_proc("9b", "--warm-up", "on", env={"STAND_IN_ANSWER_HOLD": "1"})   # the one-token read is held by the stand-in
    wait_app_loaded(t, "9b")
    assert post_warm(t)[0] == 200
    assert wait_for(lambda: ok_get(t, "/api/warm")["state"] == "reading", LONG)
    pid = rig.pid(F9)
    t.proc.send_signal(signal.SIGTERM)
    t.proc.wait(timeout=30)
    assert wait_for(lambda: not alive(pid), 10)


def test_a_managed_test_app_has_the_warm_up_off_unless_asked(app_proc):
    t, _ = app_proc("9b")
    assert ok_get(t, "/api/warm") == {"enabled": False, "paper": None, "state": "none"}
    assert post_warm(t)[1] == {"enabled": False, "paper": None, "state": "none"}


def test_with_an_engine_the_app_did_not_start_the_warm_up_is_on_but_has_nothing_to_do(start_tutor):
    t = start_tutor()   # --engine with the fake engine: no save folder is known, so nothing can be kept
    assert ok_get(t, "/api/warm")["enabled"] is True
    assert post_warm(t)[0] == 200
    assert wait_for(lambda: ok_get(t, "/api/warm")["state"] == "none" and ok_get(t, "/api/warm")["paper"] == PAPER_ID, LONG)
    assert t.proc.poll() is None
