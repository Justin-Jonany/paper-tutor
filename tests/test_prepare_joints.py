"""Where prepare.py meets the table queue that reads several tables at once, parsing a paper again, and deleting one.
Fake engine and stand-in llama-server only."""
import json
import threading
import time

import pytest

import library
import prepare
import tableread as T
from conftest import PAPER_ID, make_package
from fake_engine import TableReply, say
from standin import wait_for
from tablepaper import make_table_paper, markdown, rows_of
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (fixture)
from test_library import age
from test_models import F9, api, make, rig, wait_loaded  # noqa: F401  (fixtures)
from test_prepare import (LONG, PID, REPLY, TEXT_OK, aid_requests, blocks_of, drive, empty_pack, fake_claude,
                          in_process, local)  # noqa: F401  (fixtures)
from test_tablequeue import Rig


@pytest.fixture
def queued(engine, tmp_path):
    r = Rig(engine, tmp_path)
    yield r
    if r.queue:
        r.queue.stop()
    r.store.close()


def settle(library_dir, pid, sha, tables=()):
    """Put in place what a Claude pack that settled every table leaves behind."""
    pack = empty_pack(sha, tables=[{"block": b, "text": t} for b, t in tables])
    (library_dir / pid / "pack.json").write_text(json.dumps(pack))
    (library_dir / pid / "pack-tables.json").write_text(json.dumps({"blocks_sha256": sha, "settled": True}))


def table_block(rig, pid):
    return next(b["id"] for b in json.loads(rig.lib.blocks_path(pid).read_text())["blocks"] if b["type"] == "table")


# ---- the table queue and a pack that arrives -------------------------------------------------
def test_a_pack_that_arrives_while_tables_are_read_cuts_the_reads_and_nothing_is_stored(queued, engine):
    queued.paper("p", 2)
    held = threading.Event()
    # held after its first piece: the second table is sent only once the first has begun to answer
    engine.tables = [TableReply(text=markdown(rows_of(k)), hold=held) for k in (0, 1)]
    done = set()
    queued.start(skip=lambda pid: pid in done, slots=lambda: 4)
    assert wait_for(lambda: engine.table_log == ["start", "start"], LONG)
    done.add("p")
    assert wait_for(lambda: not queued.queue._flights, LONG)
    assert wait_for(lambda: engine.table_log == ["start", "start", "cut", "cut"], LONG), engine.table_log
    held.set()
    time.sleep(1.0)
    assert queued.records("p") == {} and len(engine.table_log) == 4 and not queued.marked("p")


def test_a_reading_that_ends_after_the_pack_settled_its_paper_is_dropped(queued, engine):
    queued.paper("p", 1)
    queued.make(skip=lambda pid: True)
    meta, block = queued.lib.get("p"), table_block(queued, "p")
    job = {"block": block, "hash": queued.hash("p", block), "text": "x", "fallback": False}
    queued.queue._keep(meta, job, queued.version, "reader_failed")
    assert queued.records("p") == {}


def test_the_apps_queue_and_preparer_are_wired_to_each_other(app, engine, tmp_path, monkeypatch):
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    monkeypatch.setattr(app, "_tables", None)
    make_table_paper(tmp_path / "library", PID, 1, tmp_path / "work")
    monkeypatch.setattr(app, "PREP", app.make_preparer(0.0))
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    q = app.make_table_queue("on", 0.0)
    q.start()
    try:
        assert wait_for(lambda: engine.table_log == ["start"], LONG)
        app.PREP.request(PID, "claude")   # not started: only what the queue asks of it
        assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG), engine.table_log
        app.PREP.cancel(PID)
        settle(tmp_path / "library", PID, app.PREP.blocks_sha(PID))
        time.sleep(0.8)
        assert q.paper_state(PID)["state"] == "none"
    finally:
        held.set()
        q.stop()
        app._tables.close()


def test_a_local_reading_never_replaces_a_pack_table(queued):
    queued.paper("p", 1)
    block = table_block(queued, "p")
    rows = "- Item = from the local reader"
    queued.store.put("p", queued.version, {"block": block, "status": "replaced", "text": rows, "raw": "", "reason": "",
                                           "unverified": [], "missing": [], "fallback": False, "seconds": 0,
                                           "jobhash": queued.hash("p", block)})
    queued.lib.mark_tables("p", queued.version)
    text = lambda: json.dumps(queued.lib.load_paper("p"))   # noqa: E731
    assert rows in text()
    sha = in_sha(queued, "p")
    settle(queued.tmp / "library", "p", sha, [(block, "- Item = from the pack")])
    queued.lib.mark_pack("p", "v1")
    assert "from the pack" in text() and "from the local reader" not in text()


def in_sha(rig, pid):
    return library.blocks_hash(json.loads(rig.lib.blocks_path(pid).read_text()))


def test_a_paper_claude_is_preparing_is_left_alone_and_others_are_read(queued, engine):
    queued.paper("p", 1)
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), hold=held)]
    with_claude = set()
    queued.start(hold=lambda pid: pid in with_claude)
    assert wait_for(lambda: engine.table_log == ["start"], LONG)
    with_claude.add("p")   # the button: the read in flight is cut
    assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG), engine.table_log
    state = queued.queue.paper_state("p")
    assert (state["state"], state["why"], state["total"]) == ("waiting", "waiting while Claude prepares this paper", 1)
    held.set()
    time.sleep(0.8)
    assert engine.table_log == ["start", "cut"] and queued.records("p") == {}
    engine.tables = [TableReply(text=markdown(rows_of(0)))]
    queued.paper("q", 1)
    assert wait_for(lambda: queued.records("q"), LONG) and queued.records("p") == {}
    engine.tables = [TableReply(text=markdown(rows_of(0)))]
    with_claude.clear()   # failed, cancelled or fallen back: read here after all
    assert wait_for(lambda: queued.records("p"), LONG)


@pytest.mark.parametrize("by", ["claude", "local"])
def test_only_a_job_for_claude_holds_the_tables_back(tmp_path, by):
    p = in_process(tmp_path, blocks_of("Some words here to read."))
    p.request(PID, by)
    assert p.with_claude(PID) is (by == "claude")
    job = p._load()[PID]
    p._fail(PID, job, "no")
    assert p.with_claude(PID) is False
    p.request(PID, by)
    p.cancel(PID)
    assert p.with_claude(PID) is False


# ---- the offline writer beside table reads ------------------------------------------------------
@pytest.fixture
def beside(app, engine, local, tmp_path, monkeypatch):
    """The offline writer of `local` with a job queued, and the app's table queue with a read of another paper held."""
    monkeypatch.setattr(app, "_tables", None)
    make_table_paper(tmp_path / "library", "tables", 1, tmp_path / "work")
    local.request(PID, "local")
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    made = []

    def start(slots):
        monkeypatch.setattr(app.MODELS, "table_slots", lambda: slots)
        q = app.make_table_queue("on", 0.0)
        monkeypatch.setattr(app, "TABLEQ", q)
        q.start()
        made.append(q)
        assert wait_for(lambda: engine.table_log == ["start"], LONG)
        local._engine_state = lambda: (True, "", "m", False)
        return q
    yield start, local, held
    held.set()
    for q in made:
        q.stop()
    app._tables.close()


def test_on_a_shared_slot_the_writer_waits_for_the_table_being_read(app, engine, beside):
    start, writer, held = beside
    q = start(0)
    drive(writer)
    assert aid_requests(engine) == [] and writer.state(PID)["why"] == "waiting for a table to be read"
    assert not app.busy.locked()
    held.set()
    assert wait_for(lambda: not q._flights, LONG)
    assert drive(writer)["state"] == "ready"
    assert engine.table_log == ["start", "done"]


def test_with_slots_for_tables_the_writer_runs_beside_them_on_the_chats_slot(app, engine, beside):
    start, writer, held = beside
    q = start(4)
    assert drive(writer)["state"] == "ready"
    assert {b["id_slot"] for b in aid_requests(engine)} == {app.CHAT_SLOT} == {0}
    assert engine.table_slots == [1] and engine.table_log == ["start"] and len(q._flights) == 1   # neither cut the other
    held.set()
    assert wait_for(lambda: engine.table_log == ["start", "done"], LONG)


def test_no_table_is_started_while_the_writer_has_a_request_under_way(app, engine, local, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "_tables", None)
    make_table_paper(tmp_path / "library", "tables", 1, tmp_path / "work")
    monkeypatch.setattr(app.MODELS, "table_slots", lambda: 4)
    gate = threading.Event()
    engine.script(say(REPLY, pause_after=1, gate=gate))
    local.request(PID, "local")
    local.start()
    q = app.make_table_queue("on", 0.0)
    try:
        assert wait_for(lambda: local._holding, LONG)
        monkeypatch.setattr(app, "PREP", local)
        q.start()
        time.sleep(1.5)
        assert engine.table_log == []
        assert q.paper_state("tables")["why"] == "waiting while a paper is being prepared"
        gate.set()
        assert wait_for(lambda: engine.table_log[:1] == ["start"], LONG)
    finally:
        gate.set()
        q.stop()
        app._tables.close()


def test_a_table_gets_started_between_two_of_the_writers_requests(app, engine, local, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "_tables", None)
    make_table_paper(tmp_path / "library", "tables", 2, tmp_path / "work")
    monkeypatch.setattr(app.MODELS, "table_slots", lambda: 4)
    path = local.lib().blocks_path(PID)
    data = json.loads(path.read_text())
    for i in range(3, 7):   # enough requests that the writer is nowhere near done when the table starts
        data["sections"].append({"id": f"s{i}", "title": f"{i} Part"})
        data["blocks"].append(dict(data["blocks"][0], id=f"b{i}", section=f"s{i}", text=f"Part {i} says something."))
    path.write_text(json.dumps(data))
    gate, held = threading.Event(), threading.Event()
    engine.script(say(REPLY, pause_after=1, gate=gate))
    engine.tables = [TableReply(text=markdown(rows_of(k)), hold=held) for k in (0, 1)]
    local.request(PID, "local")
    local.start()
    monkeypatch.setattr(app, "PREP", local)
    q = app.make_table_queue("on", 0.0)
    monkeypatch.setattr(app, "TABLEQ", q)
    try:
        assert wait_for(lambda: local._holding, LONG)
        q.start()
        assert wait_for(lambda: q.paper_state("tables")["why"] == "waiting while a paper is being prepared", LONG)
        gate.set()
        assert wait_for(lambda: local.state(PID)["state"] == "ready", LONG), local.state(PID)
        kinds = ["aid" if "response_format" in r["body"] else "table" for r in engine.chat_requests()]
        assert kinds.index("table") == 1, kinds   # right after the request that was under way
        assert engine.table_log == ["start"]      # one beside the writer, and it goes on
        held.set()
        assert wait_for(lambda: engine.table_log == ["start", "done", "start", "done"], LONG), engine.table_log
    finally:
        gate.set()
        held.set()
        q.stop()
        app._tables.close()


def test_beside_the_writer_one_table_is_read_at_a_time(queued, engine):
    queued.paper("p", 2)
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(k)), hold=held) for k in (0, 1)]
    at_work = [True]
    queued.start(slots=lambda: 4, at_work=lambda: bool(at_work))
    assert wait_for(lambda: engine.table_log == ["start"], LONG)
    time.sleep(1.0)
    assert engine.table_log == ["start"]
    at_work.clear()
    assert wait_for(lambda: engine.table_log == ["start", "start"], LONG), engine.table_log
    held.set()


def test_the_writer_is_told_to_wait_only_while_a_table_is_to_start_or_its_picture_is_going_in(queued, engine):
    queued.paper("p", 1)
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    n = [4]
    q = queued.make(slots=lambda: n[0])
    assert not q.turn(False)   # nothing looked at yet
    queued.gate.acquire()      # the writer has the lock
    q.start()
    assert wait_for(lambda: q.turn(False), LONG)
    n[0] = 0
    assert not q.turn(False)   # slots unknown: the writer goes first, as before
    n[0] = 4
    queued.gate.release()
    assert wait_for(lambda: engine.table_log == ["start"], LONG)
    assert q.turn(True) and not q.turn(False)   # a figure would be a second picture; text goes beside the table
    held.set()
    assert wait_for(lambda: queued.records("p"), LONG)
    assert wait_for(lambda: not q.turn(False) and not q.turn(True), LONG)


def test_the_writer_does_not_wait_while_the_queue_lists_a_papers_tables(queued, monkeypatch):
    queued.paper("p", 1)
    q = queued.make(slots=lambda: 4)
    seen = []
    monkeypatch.setattr(q, "_list_jobs", lambda pdf, blocks: seen.append(q.turn(False)) or [])
    q._next = True   # the last look found a table to start
    q._jobs(queued.lib.get("p"))
    assert seen == [False]


def test_the_writers_largest_request_fits_the_chats_share_of_the_window(app, engine, tmp_path, monkeypatch):
    """The 9B's window is the chat slot's limit plus room for the tables: the writer is on the chat slot, so it must
    stay under that limit, and then the tables' room is what it was."""
    import engine as engines
    nine = next(m for m in engines.REGISTRY if m["id"] == "9b")
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    huge = "word " * 40_000
    p = in_process(tmp_path, blocks_of(huge, huge), engine_url=lambda: engine.url, slot=app.CHAT_SLOT)
    engine.default_text = REPLY
    p.request(PID, "local")
    drive(p)
    sizes = [sum(len(m["content"]) for m in b["messages"]) + b["max_tokens"] for b in aid_requests(engine)]
    assert sizes and max(sizes) < nine["ctx"]   # even at a token a character
    assert nine["window"] - nine["ctx"] >= 2 * T.MAX_TOKENS


def test_after_the_writer_used_the_chats_slot_the_paper_is_restored_before_the_next_question(api, monkeypatch):
    app = api.app
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    chat = new_chat(api)
    assert of(ask_saved(api, chat), "done")[0]["paper_cache"]["saved"] is True
    held = of(ask_saved(api, chat, "Again?"), "context")[0]["paper_cache"]
    assert held["restored"] is False and "already holds" in held["reason"]
    p = app.make_preparer(0.0)
    monkeypatch.setattr(app, "PREP", p)
    p.request(PAPER_ID, "local")
    p._step(PAPER_ID, p._load()[PAPER_ID])   # one request: the stand-in's answer is no pack, which is beside the point
    after = ask_saved(api, chat, "And now?")
    context, done = of(after, "context")[0], of(after, "done")[0]
    assert context["paper_cache"]["restored"] is True, context["paper_cache"]
    assert done["paper_cache"]["tokens_reused"] >= context["fixed_tokens"] > 0


# ---- a paper parsed again ----------------------------------------------------------------------
@pytest.mark.parametrize("changed", [False, True])
def test_a_new_parse_makes_the_pack_out_of_date_only_when_it_changed_the_blocks(tmp_path, changed):
    lib, pid = library.Library(tmp_path / "library", parallel=1), "tp"
    make_table_paper(lib.root, pid, 1, tmp_path / "work")
    p = prepare.Preparer(library=lambda: lib, gate=threading.Lock(), engine_url=lambda: "",
                         engine_state=lambda: (False, "", "", False))
    block = next(b["id"] for b in json.loads(lib.blocks_path(pid).read_text())["blocks"] if b["type"] == "table")
    # the pack is made from what an older parser left: the same blocks as this one's, or others
    age(lib, pid, **({"flags": ["older"]} if changed else {}))
    settle(lib.root, pid, p.blocks_sha(pid), [(block, "Rows from the old pack")])
    lib.mark_pack(pid, "v1")
    assert "Rows from the old pack" in json.dumps(lib.load_paper(pid)) and p.skips_tables(pid)
    assert p.state(pid)["state"] == "ready"
    before = lib.blocks_path(pid).read_bytes()
    assert lib.reparse_next() == pid and lib.blocks_path(pid).read_bytes() != before
    assert p.state(pid)["state"] == ("stale" if changed else "ready")
    assert p.skips_tables(pid) is not changed
    assert ("Rows from the old pack" in json.dumps(lib.load_paper(pid))) is not changed


def parse_again(p, pid):
    """What a new parse does to blocks.json, as far as prepare.py can tell."""
    path = p.lib().blocks_path(pid)
    data = json.loads(path.read_text())
    data["blocks"][0]["text"] += " Parsed again."
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("during", ["text", "summary"])
def test_a_job_goes_on_when_only_the_parsers_version_changed(tmp_path, monkeypatch, during):
    p = in_process(tmp_path, blocks_of("The first measurement took a long while.", "And a second."))
    monkeypatch.setattr(prepare, "PART_CHARS", 30)
    calls, done, one = [], [], threading.Lock()

    def answer(seen):
        with one:   # the two text calls run at once
            return change(seen)

    def change(seen):
        if seen[-1] == during and not done:
            path = p.lib().blocks_path(PID)
            data = json.loads(path.read_text())
            path.write_text(json.dumps({**data, "parser": {"name": "fast", "version": "a later one"}}))
            done.append(True)
        return {"summary": "x"} if seen[-1] == "summary" else TEXT_OK
    fake_claude(monkeypatch, calls, text=answer, summary=answer)
    p.request(PID, "claude")
    assert drive(p)["state"] == "ready" and done == [True]
    assert p.pack(PID)[1] is False


@pytest.mark.parametrize("during", ["text", "summary"])
def test_a_claude_job_running_during_a_new_parse_ends_and_stores_no_pack(tmp_path, monkeypatch, during):
    calls, cut = [], []
    p = in_process(tmp_path, blocks_of("The first measurement took a long while.", "And a second."))
    monkeypatch.setattr(prepare, "PART_CHARS", 30)   # two parts, so there is a summary call after them
    run = {}

    one = threading.Lock()   # the two text calls run at once

    def answer(seen):
        with one:
            if seen[-1] == during and not cut:
                parse_again(p, PID)
                cut.append(run["stop"]())
        return {"summary": "x"} if seen[-1] == "summary" else TEXT_OK
    fake_claude(monkeypatch, calls, text=answer, summary=answer)
    fake = prepare.run_claude

    def watched(folder, prompt, schema, stop, timeout):
        run["stop"] = stop
        return fake(folder, prompt, schema, stop, timeout)
    monkeypatch.setattr(prepare, "run_claude", watched)
    p.request(PID, "claude")
    state = drive(p)
    assert state["state"] == "failed" and state["why"] == prepare.REPARSED, state
    assert cut == [True]                       # the program running at that moment is told to stop
    assert calls[-1] == during                 # and nothing more is sent
    assert p.pack(PID) == (None, False)
    assert not (tmp_path / "library" / PID / prepare.PACK).exists()
    p.request(PID, "claude")                   # a new press prepares the new text
    assert drive(p)["state"] == "ready"


def test_an_offline_job_running_during_a_new_parse_ends_and_keeps_the_old_pack_as_stale(tmp_path, engine, monkeypatch):
    p = in_process(tmp_path, blocks_of("The first measurement took a long while."), engine_url=lambda: engine.url)
    engine.default_text = REPLY
    p.request(PID, "local")
    assert drive(p)["state"] == "ready"
    p.request(PID, "local")
    p._step(PID, p._load()[PID])
    parse_again(p, PID)
    asked = len(aid_requests(engine))
    state = drive(p)
    assert state["state"] == "stale" and prepare.REPARSED in state["note"], state
    assert len(aid_requests(engine)) == asked


# ---- deleting a paper -----------------------------------------------------------------------
def test_deleting_a_paper_removes_its_pack_job_tables_saved_state_and_highlights(api, monkeypatch):
    app = api.app
    monkeypatch.setattr(app, "_tables", None)
    api.models.select("9b")
    wait_loaded(api.models, "9b")
    chat = new_chat(api)
    ask_saved(api, chat)
    slots = api.models.slot_dir
    assert list(slots.glob("*.bin"))
    folder = app.lib().root / PAPER_ID
    p = app.make_preparer(0.0)
    monkeypatch.setattr(app, "PREP", p)
    settle(app.lib().root, PAPER_ID, p.blocks_sha(PAPER_ID))
    for name in ("prepare-work.json", "equations.json"):
        (folder / name).write_text("{}")
    p.request(PAPER_ID, "local")
    store, VERSION = app.table_store(create=True), T.reader_version({"model": "9b"})
    store.put(PAPER_ID, VERSION, {"block": "b1", "status": "kept", "text": "t", "raw": "", "reason": "", "unverified": [],
                              "missing": [], "fallback": False, "seconds": 0, "jobhash": "h"})
    ok(api, "POST", f"/api/papers/{PAPER_ID}/highlights",
       {"page": 1, "text": "words", "rects": [[1, 1, 2, 2]]}, status=201)
    ok(api, "DELETE", f"/api/papers/{PAPER_ID}")
    assert not folder.exists() and PAPER_ID not in p._load()
    assert store.get(PAPER_ID, VERSION) == {}
    assert [f.name for f in slots.iterdir()] == []
    assert app.chat_store().delete_paper(PAPER_ID) == (0, 0)
    store.close()


def test_a_paper_can_be_deleted_while_the_offline_writer_is_on_it(srv, engine, monkeypatch):
    app = srv.app
    p = app.make_preparer(0.3)
    monkeypatch.setattr(app, "PREP", p)
    gate = threading.Event()
    engine.script(say(REPLY, pause_after=1, gate=gate))
    p.request(PAPER_ID, "local")
    p.start()
    try:
        assert wait_for(lambda: p._holding, LONG)
        status, data, _ = req(srv, "DELETE", f"/api/papers/{PAPER_ID}")
        assert status == 200, data
        assert not (app.lib().root / PAPER_ID).exists() and PAPER_ID not in p._load()
    finally:
        gate.set()
        p.stop()
