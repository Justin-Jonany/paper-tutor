"""tablequeue.py on the fake engine: which tables are read and when, giving way to chat, failures, restarts, deleting a
paper. Synthetic papers (tests/tablepaper.py); no model. The tests wait on conditions with generous timeouts and never
race a clock: a held read is released by the test."""
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

import library
import tableread as T
import tablequeue
from fake_engine import TableReply
from standin import wait_for
from tablepaper import HEAD, TWIN_TEXT, make_table_paper, markdown, rows_of

CRASH = [sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(3)"]
HANG = [sys.executable, "-c", "import time; time.sleep(600)"]
LONG = 90   # seconds a condition may take on a loaded machine; a passing check returns at once


class Rig:
    def __init__(self, engine, tmp_path):
        self.engine, self.tmp = engine, tmp_path
        self.store = T.Store(tmp_path / "tables.db")
        self.lib = library.Library(tmp_path / "library", parallel=1, tables=lambda: self.store)
        self.gate = threading.Lock()
        self.ok, self.why, self.ident = True, "", {"model": "9b", "files": [["a", 1, 2]]}
        self.forgets = 0
        self.queue = None

    def paper(self, pid, n, base=0, **meta):
        return make_table_paper(self.tmp / "library", pid, n, self.tmp / "work", base=base, **meta)

    def make(self, idle=0.0, retry_pause=0.05, **kw):
        def forget():
            self.forgets += 1
        self.queue = tablequeue.TableQueue(
            library=self.lib, store=self.store, gate=self.gate, engine_url=lambda: self.engine.url,
            engine_state=lambda: (self.ok, self.why), identity=lambda: self.ident, forget=forget, idle=idle,
            retry_pause=retry_pause, **kw)
        return self.queue

    def start(self, **kw):
        self.make(**kw).start()
        return self.queue

    def hash(self, pid, block):
        data = json.loads(self.lib.blocks_path(pid).read_text(encoding="utf-8"))
        return T.block_hash(next(b for b in data["blocks"] if b["id"] == block))

    @property
    def version(self):
        return T.reader_version(self.ident)

    def records(self, pid):
        return self.store.get(pid, self.version)

    def state(self, pid):
        return self.queue.paper_state(pid)

    def marked(self, pid):
        return (self.lib.get(pid) or {}).get("tables_version") == self.version


@pytest.fixture
def rig(engine, tmp_path):
    r = Rig(engine, tmp_path)
    yield r
    if r.queue:
        r.queue.stop()
    r.store.close()


def right(k):
    """A faithful reading of table k."""
    return TableReply(text=markdown(rows_of(k)))


def wrong(k):
    """The same table with one digit changed: a number that is nowhere in the PDF."""
    rows = rows_of(k)
    rows[1][1] = rows[1][1].replace(".5", ".6")
    return TableReply(text=markdown(rows))


def table_text(rig, pid):
    return "\n\n".join(s["text"] for s in rig.lib.load_paper(pid)["sections"])


# ---- a. which papers and tables ---------------------------------------------------------------
def test_the_oldest_paper_is_read_first_one_table_at_a_time_and_a_paper_without_tables_is_none(rig, engine):
    rig.paper("older", 2, base=0, added="2026-01-01T00:00:00+00:00")
    rig.paper("newer", 2, base=5, added="2026-02-01T00:00:00+00:00")
    from conftest import make_package, make_pdf
    make_package(rig.tmp / "library", "plain", {"title": "t", "sections": [], "blocks": []}, pdf=make_pdf(), added="2026-03-01T00:00:00+00:00")
    seen = []
    real = T.read_one

    def spy(job, png, post):
        seen.append(job["words"])
        return real(job, png, post)
    T.read_one, engine.tables = spy, [right(0), right(1), right(5), right(6)]
    try:
        rig.start()
        assert wait_for(lambda: rig.marked("older") and rig.marked("newer"), LONG), rig.state("newer")
    finally:
        T.read_one = real
    # the numbers of table k are 10(k+1).5 and so on: the order is older's two tables, then newer's two
    assert [next(w for w in ws if w.endswith(".5")) for ws in seen] == ["10.5", "20.5", "60.5", "70.5"]
    assert rig.state("plain")["state"] == "none" and rig.state("plain")["total"] == 0
    assert not rig.marked("plain")
    assert [r["status"] for r in rig.records("older").values()] == ["same", "same"]
    assert len(engine.chat_requests()) == 4


# ---- g. readings are applied once, when the last table has a record ---------------------------
def test_the_paper_text_changes_only_when_the_last_table_is_stored(rig, engine):
    rig.paper("p", 3)
    parser_rows = table_text(rig, "p")
    held = threading.Event()
    corrected = rows_of(0)
    corrected[0][0] = "Item Q"   # same numbers, another row name: a correction the number check allows
    engine.tables = [TableReply(text=markdown(corrected)), right(1), TableReply(text=markdown(rows_of(2)), gate=held)]
    rig.start()
    assert wait_for(lambda: len(rig.records("p")) == 2, LONG)
    assert wait_for(lambda: engine.table_log.count("start") == 3 and rig.queue._flights, LONG)   # the third is in flight
    s = rig.state("p")
    assert s["state"] == "reading" and (s["done"], s["total"]) == (2, 3) and s["replaced"] == 1 and s["same"] == 1
    assert table_text(rig, "p") == parser_rows and "Item Q" not in table_text(rig, "p")   # two stored, still the parser's text
    assert not rig.marked("p")
    sig = rig.lib.ready_signature()
    held.set()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert "Item Q" in table_text(rig, "p") and "Item A" not in table_text(rig, "p")
    assert rig.lib.ready_signature() != sig
    s = rig.state("p")
    assert s["state"] == "done" and (s["done"], s["total"]) == (3, 3)


def test_only_counts_and_words_are_in_the_state_never_table_text(rig, engine):
    rig.paper("p", 1)
    engine.tables = [wrong(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    s = rig.state("p")
    assert set(s) == {"state", "done", "total", "why", "replaced", "same", "kept", "unchecked", "merged", "kept_why"}
    assert s["kept"] == 1 and s["kept_why"] == ["a number did not match the PDF"]
    assert "Item" not in repr(s)
    assert "Item A" in table_text(rig, "p")   # a kept table changes nothing


# ---- e. chat always wins ------------------------------------------------------------------------
def test_a_question_cuts_a_held_read_off_gets_the_lock_and_the_table_is_read_again_and_stored_once(rig, engine):
    rig.paper("p", 1)
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    rig.start(idle=0.5)
    assert wait_for(lambda: engine.table_log == ["start"] and rig.queue._flights, LONG)
    assert not rig.gate.locked() and rig.forgets == 1   # one slot shared with chat: the paper is no longer in it
    assert rig.queue.yield_now() is True   # returns once the request has ended
    assert not rig.queue._flights and rig.gate.acquire(blocking=False)
    rig.gate.release()
    assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG)   # the engine saw the client go away
    assert rig.records("p") == {}
    assert wait_for(lambda: rig.state("p")["state"] == "waiting" and rig.state("p")["why"], LONG)   # the worker has gone round again
    assert rig.queue._failures == {} and rig.queue._pause_until == 0.0   # an abort is not a failure and costs no pause
    engine.tables = [right(0)]
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.table_log == ["start", "cut", "start", "done"] and len(rig.records("p")) == 1
    assert rig.forgets == 2


def test_yield_now_with_nothing_in_flight_returns_at_once_and_holds_the_queue_back_for_the_idle_time(rig, engine):
    rig.paper("p", 1)
    engine.tables = [right(0)]
    rig.make(idle=3600)
    assert rig.queue.yield_now() is True
    rig.queue.start()
    assert wait_for(lambda: rig.state("p")["why"] == "waiting until questions have paused", LONG)
    assert engine.chat_requests() == [] and rig.records("p") == {}


def test_stop_cuts_a_read_in_flight_off_and_ends_the_thread(rig, engine):
    rig.paper("p", 1)
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=threading.Event())]
    rig.start()
    assert wait_for(lambda: rig.queue._flights, LONG)
    t = rig.queue._thread
    rig.queue.stop()
    assert not t.is_alive() and not rig.gate.locked()
    assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG)


# ---- c. when it may run, and what it says while it may not --------------------------------------
@pytest.mark.parametrize("why", [
    "waiting for the Fast (9B) model to be loaded",
    "picture reading is off: the vision file is missing",
    "waiting while a model is loading",
])
def test_while_the_engine_is_not_the_reading_model_nothing_is_sent_and_the_state_says_why(rig, engine, why):
    rig.paper("p", 1)
    rig.ok, rig.why = False, why
    rig.start()
    assert wait_for(lambda: rig.state("p")["why"] == why, LONG)
    s = rig.state("p")
    assert s["state"] == "waiting" and (s["done"], s["total"]) == (0, 1)
    time.sleep(0.6)   # a few turns of the worker: still nothing sent
    assert engine.chat_requests() == []
    rig.ok, rig.why = True, ""   # the model is there now
    engine.tables = [right(0)]
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_an_answer_being_written_holds_the_queue_back_and_it_goes_on_when_the_lock_is_free(rig, engine):
    rig.paper("p", 1)
    engine.tables = [right(0)]
    rig.gate.acquire()
    rig.start()
    assert wait_for(lambda: rig.state("p")["why"] == "an answer is being written", LONG)
    assert engine.chat_requests() == []
    rig.gate.release()
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_unreadable_model_files_turn_the_queue_off_and_keep_what_was_read(rig, engine):
    rig.paper("p", 2)
    engine.tables = [right(0)]
    rig.ident = None
    rig.start()
    assert wait_for(lambda: rig.state("p")["state"] == "off", LONG)
    assert engine.chat_requests() == []


def test_the_reader_version_names_the_reading_model_so_readings_survive_another_model_being_loaded(rig, engine):
    rig.paper("p", 1)
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    rig.ok, rig.why = False, "waiting for the Fast (9B) model to be loaded"   # the large model is loaded now
    assert wait_for(lambda: rig.state("p")["state"] == "done", LONG)   # still done: the version does not depend on what is loaded
    rig.ident = {"model": "9b", "files": [["a", 1, 3]]}   # the reading model's file changed
    assert wait_for(lambda: rig.state("p")["state"] == "waiting" and rig.state("p")["done"] == 0, LONG)


# ---- f. failures ----------------------------------------------------------------------------------
def test_three_failed_readings_keep_the_parsers_text_and_the_paper_still_finishes(rig, engine):
    rig.paper("p", 2)
    fail = TableReply(status=500, text="no slot available")
    engine.tables = [fail, fail, fail, right(1)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    recs = rig.records("p")
    assert sorted((r["status"], r["reason"]) for r in recs.values()) == [("kept", "reader_failed"), ("same", None)]
    assert engine.table_log.count("error") == 3
    assert rig.state("p")["kept_why"] == ["the reader failed"]


def test_a_failure_is_retried_after_a_pause_and_one_success_clears_the_count(rig, engine):
    rig.paper("p", 1)
    engine.tables = [TableReply(status=503, text="loading"), right(0)]
    rig.start(retry_pause=0.3)
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert [r["status"] for r in rig.records("p").values()] == ["same"] and not rig.queue._failures


def test_an_engine_that_is_down_never_stops_the_worker_or_raises_out_of_it(rig, engine):
    rig.paper("p", 1)
    engine.stop()
    rig.start()
    assert wait_for(lambda: "trying again" in rig.state("p")["why"] or rig.state("p")["state"] == "done", LONG)
    assert rig.queue._thread.is_alive()
    engine.start()
    engine.tables = [right(0)]
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_a_crop_that_cannot_be_rendered_keeps_the_parsers_text(rig, engine, monkeypatch):
    rig.paper("p", 1)

    monkeypatch.setattr(tablequeue, "render_command", lambda pdf, out, job: CRASH)   # a child that dies, as MuPDF may
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "render_failed") and engine.chat_requests() == []


def cost_of_synthetic_table():
    """Estimated tokens of table 0 of the synthetic paper (every table of it has the same shape and digit counts)."""
    return T.estimate_tokens([w for r in [HEAD] + rows_of(0) for c in r for w in c.split()])


def test_a_table_that_cannot_fit_the_token_ceiling_is_never_sent_and_is_kept_with_its_own_reason(rig, engine, monkeypatch):
    rig.paper("p", 2)
    engine.tables = [right(0), right(1)]
    monkeypatch.setattr(T, "MAX_TOKENS", cost_of_synthetic_table() - 1)   # the synthetic paper's tables do not fit
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    recs = rig.records("p").values()
    assert len(recs) == 2 and {(r["status"], r["reason"]) for r in recs} == {("kept", "too_large")}
    assert engine.table_log == [] and rig.forgets == 0   # no request, and the paper's saved state was left alone
    s = rig.state("p")
    assert s["kept"] == 2 and s["kept_why"] == ["the table was too large to read"]
    assert "Item A" in table_text(rig, "p")   # the parser's text stays


def test_a_table_that_just_fits_the_token_ceiling_is_read(rig, engine, monkeypatch):
    rig.paper("p", 1)
    engine.tables = [right(0)]
    monkeypatch.setattr(T, "MAX_TOKENS", cost_of_synthetic_table())
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.table_log == ["start", "done"] and {r["reason"] for r in rig.records("p").values()} == {None}


# ---- a runaway reading is cut by the queue ------------------------------------------------------
def test_a_reading_that_runs_on_with_empty_rows_is_cut_by_the_queue_and_kept_as_degenerate(rig, engine):
    rig.paper("p", 1)
    engine.tables = [TableReply(text=markdown(rows_of(0)), endless="|  |  |  |")]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "degenerate") and r["text"] != "" and "Item A" in table_text(rig, "p")
    assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG)   # the engine saw the client go away, it was not left to the ceiling
    assert rig.queue._failures == {} and rig.state("p")["kept_why"] == ["the reading ran on with empty or repeated rows"]


def test_a_question_cuts_a_streaming_read_off_in_the_middle_as_before(rig, engine):
    rig.paper("p", 1)
    reached, hold = threading.Event(), threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), reached=reached, hold=hold)]
    rig.start(idle=0.5)
    assert reached.wait(LONG) and rig.queue._flights   # the engine has sent the text and is still writing
    assert rig.queue.yield_now() is True
    assert rig.gate.acquire(blocking=False), "the lock was not free right after the queue gave way"
    rig.gate.release()
    assert wait_for(lambda: engine.table_log == ["start", "cut"], LONG)
    assert rig.records("p") == {} and rig.queue._failures == {}
    engine.tables = [right(0)]
    assert wait_for(lambda: rig.marked("p"), LONG)   # the table was put back in line and read afterwards
    assert len(rig.records("p")) == 1


def test_a_stream_that_ends_before_the_reading_is_complete_is_a_failure_to_try_again(rig, engine):
    rig.paper("p", 1)
    seen = []

    def stream_stub(body, stop, progress):
        seen.append(body)
        raise tablequeue.ReadError("the engine's stream ended before the reading was complete")
    rig.start(post=stream_stub, retry_pause=60)
    assert wait_for(lambda: rig.queue._failures, LONG)
    assert seen and seen[0]["stream"] is True and rig.records("p") == {}


def test_a_reading_that_puts_values_under_the_wrong_names_is_kept_and_the_state_says_so(rig, engine, monkeypatch):
    rig.paper("p", 1)
    # the column check itself is tested on real geometry in test_tableread; the synthetic table has too few rows to give it a reference
    monkeypatch.setattr(T, "check_columns", lambda rows, words, spans: [(1, 1), (2, 1)])
    engine.tables = [TableReply(text=markdown(rows_of(0), head=["Item", "Set 1", "Set 2"]))]   # differs from the parser's text, or it would be `same`
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "shifted_columns") and "Item A" in table_text(rig, "p")
    assert rig.state("p")["kept_why"] == ["values sat under the wrong column names"]


def test_a_reading_that_lost_header_words_is_kept_and_the_state_says_so(rig, engine, monkeypatch):
    rig.paper("p", 1)
    # the header check itself is tested on real geometry in test_tableread
    monkeypatch.setattr(T, "CHECK_LOST_HEADER", True)
    monkeypatch.setattr(T, "lost_header", lambda rows, words, spans: ["group"])
    engine.tables = [TableReply(text=markdown(rows_of(0), head=["Item", "Set 1", "Set 2"]))]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "lost_header") and "Item A" in table_text(rig, "p")
    s = counted(rig.state("p"))
    assert s["kept"] == 1 and s["kept_why"] == ["words of the table's header were missing from the reading"]


def test_a_reading_the_checks_reject_is_a_kept_record_not_a_failure(rig, engine):
    rig.paper("p", 1)
    engine.tables = [TableReply(text=markdown(rows_of(0)), finish="length")]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "length")


# ---- j. two table blocks, one picture ----------------------------------------------------------------
def counted(s):
    """The counts of a paper's state must add up to its total, whatever the statuses."""
    assert s["replaced"] + s["same"] + s["kept"] + s["unchecked"] + s["merged"] == s["done"], s
    return s


def test_two_blocks_that_share_a_picture_are_read_once_and_the_second_points_at_the_first(rig, engine):
    _, tables = rig.paper("p", 2, twins=(0,))
    twin = "t" + tables[0]
    corrected = rows_of(0)
    corrected[0][0] = "Item Q"   # another row name, same numbers: replaced
    engine.tables = [TableReply(text=markdown(corrected)), right(1)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG), rig.state("p")
    assert len(engine.chat_requests()) == 2                        # three blocks, two pictures
    recs = rig.records("p")
    assert recs[tables[0]]["status"] == "replaced" and recs[twin]["status"] == "merged" and recs[twin]["reason"] == "shared_picture"
    s = counted(rig.state("p"))
    assert (s["state"], s["done"], s["total"], s["replaced"], s["same"], s["merged"]) == ("done", 3, 3, 1, 1, 1)
    t = table_text(rig, "p")
    assert t.count("Item Q") == 1 and t.count(T.SHARED_ROWS) == 1 and TWIN_TEXT not in t


def test_when_the_shared_reading_is_refused_both_blocks_keep_the_parsers_text(rig, engine):
    _, tables = rig.paper("p", 1, twins=(0,))
    engine.tables = [wrong(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG), rig.state("p")
    assert len(engine.chat_requests()) == 1
    recs = rig.records("p")
    assert [(r["status"], r["reason"]) for r in recs.values()] == [("kept", "unverified_numbers")] * 2
    s = counted(rig.state("p"))
    assert (s["kept"], s["merged"], s["total"], s["kept_why"]) == (2, 0, 2, ["a number did not match the PDF"])
    t = table_text(rig, "p")
    assert "Item A" in t and TWIN_TEXT[2:] in t and T.SHARED_ROWS not in t


def test_a_shared_table_waits_for_its_first_and_is_finished_without_the_engine_after_a_restart(rig, engine):
    _, tables = rig.paper("p", 1, twins=(0,))
    twin = "t" + tables[0]
    job = next(j for j in T.table_jobs(rig.lib.pdf_path("p"), json.loads(rig.lib.blocks_path("p").read_text())) if j["block"] == tables[0])
    # the app stopped between the two records: the first one is stored, the second is not
    rig.store.put("p", rig.version, {**T.read_one(job, b"", lambda body: {"choices": [{"finish_reason": "stop", "message": {"content": markdown(rows_of(0))}}]}),
                                       "jobhash": job["hash"]})
    assert list(rig.records("p")) == [tables[0]]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG), rig.state("p")
    assert engine.chat_requests() == [] and rig.records("p")[twin]["status"] == "merged"
    assert counted(rig.state("p"))["total"] == 2


def test_a_shared_table_is_stored_again_when_its_first_is_read_again(rig, engine):
    _, tables = rig.paper("p", 1, twins=(0,))
    twin = "t" + tables[0]
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert rig.records("p")[twin]["status"] == "merged"
    # a re-read that is refused turns the shared block's pointer back into the parser's text
    rig.queue.stop()
    job = next(j for j in rig.queue._plans["p"]["jobs"] if j["block"] == tables[0])
    rig.store.put("p", rig.version, {**T.decide({"text": job["text"]}, None, None, "ragged"), "block": tables[0], "raw": "", "fallback": False,
                                       "seconds": 0, "jobhash": job["hash"]})
    rig.start()
    assert wait_for(lambda: rig.records("p")[twin]["status"] == "kept", LONG), rig.records("p")[twin]
    assert rig.records("p")[twin]["text"] == TWIN_TEXT and rig.records("p")[twin]["reason"] == "ragged"


def test_a_change_of_the_link_alone_makes_the_first_block_be_read_again(rig, engine):
    data, tables = rig.paper("p", 1, twins=(0,))
    twin = "t" + tables[0]
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert rig.records("p")[twin]["status"] == "merged" and len(engine.chat_requests()) == 1
    rig.queue.stop()
    # a new parse moves only the second block, below the first: they no longer share a picture, the first block's own text,
    # page and box are as they were, and its stored reading (of the union) must still not be taken for its own
    bp = rig.lib.blocks_path("p")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    first = next(b for b in doc["blocks"] if b["id"] == tables[0])
    second = next(b for b in doc["blocks"] if b["id"] == twin)
    second["bbox"] = [first["bbox"][0], first["bbox"][3] + 40, first["bbox"][2], first["bbox"][3] + 70]
    bp.write_text(json.dumps(doc), encoding="utf-8")
    engine.tables = [right(0), right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p") and len(engine.chat_requests()) == 3, LONG), rig.state("p")
    jobs = {j["block"]: j for j in rig.queue._plans["p"]["jobs"]}
    assert jobs[tables[0]]["shares"] is None and jobs[twin]["shares"] is None
    assert rig.records("p")[tables[0]]["jobhash"] == jobs[tables[0]]["hash"] == rig.hash("p", tables[0])
    assert rig.records("p")[twin]["status"] != "merged"


def test_deleting_a_paper_with_a_shared_table_removes_both_records_and_adding_it_again_reads_it_again(rig, engine):
    rig.paper("p", 1, twins=(0,))
    engine.tables = [right(0), right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert len(rig.records("p")) == 2
    rig.lib.remove("p")
    rig.queue.discard("p")
    assert rig.store.get("p", rig.version) == {}
    rig.paper("p", 1, twins=(0,))
    assert wait_for(lambda: rig.marked("p"), LONG), rig.state("p")
    assert len(engine.chat_requests()) == 2 and len(rig.records("p")) == 2 and counted(rig.state("p"))["merged"] == 1


# ---- k. deleting a paper ----------------------------------------------------------------------------
def test_a_reading_that_comes_back_after_the_paper_was_deleted_is_dropped(rig, engine):
    rig.paper("gone", 1, added="2026-01-01T00:00:00+00:00")
    rig.paper("stays", 1, base=4, added="2026-02-01T00:00:00+00:00")
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held), right(4)]
    rig.start()
    assert wait_for(lambda: rig.queue._flights, LONG)
    rig.lib.remove("gone")   # the delete went through while the engine was still working on this table
    rig.queue.discard("gone")
    held.set()   # ... and now the reading comes back
    assert wait_for(lambda: rig.marked("stays") and engine.table_log[:2] == ["start", "done"], LONG)
    assert rig.store.get("gone", rig.version) == {}
    assert rig.queue.paper_state("gone") is None


def test_discard_alone_removes_a_papers_rows(rig, engine):
    rig.paper("p", 1)
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    rig.lib.remove("p")
    rig.queue.discard("p")
    assert rig.store.get("p", rig.version) == {}


# ---- l. restart -------------------------------------------------------------------------------------
def test_a_half_read_paper_continues_where_it_stopped_after_a_restart(rig, engine):
    rig.paper("p", 3)
    held = threading.Event()
    engine.tables = [right(0), right(1), TableReply(text="", gate=held)]
    rig.start()
    assert wait_for(lambda: len(rig.records("p")) == 2 and rig.queue._flights, LONG)
    rig.queue.stop()   # the app goes away mid-read
    assert len(rig.records("p")) == 2 and not rig.marked("p")
    assert wait_for(lambda: engine.table_log[-1:] == ["cut"], LONG)
    engine.table_log.clear()
    engine.tables = [right(2)]
    rig.start()   # a new queue on the same files, as after a restart
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.table_log == ["start", "done"] and len(rig.records("p")) == 3


def test_a_paper_whose_last_record_was_stored_but_not_marked_is_marked_without_reading_again(rig, engine):
    data, tables = rig.paper("p", 2)
    for t in tables:
        rig.store.put("p", rig.version, {"block": t, "status": "same", "text": "- x", "raw": "", "reason": None,
                                         "unverified": [], "missing": [], "fallback": False, "seconds": 1,
                                         "jobhash": rig.hash("p", t)})
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.chat_requests() == []


# ---- the PDF work runs in a child process with a time limit ----------------------------------
def test_a_jobs_child_that_hangs_is_ended_by_its_limit_and_the_queue_goes_on(rig, engine, monkeypatch):
    rig.paper("a", 1)
    rig.paper("b", 1, base=1)
    real = tablequeue.jobs_command
    monkeypatch.setattr(tablequeue, "JOBS_LIMIT", 20)   # the healthy paper's child starts a Python: seconds on a busy machine
    monkeypatch.setattr(tablequeue, "jobs_command", lambda pdf, blocks: HANG + ["x"] if "/a/" in str(pdf) else real(pdf, blocks))
    engine.tables = [right(1)]
    rig.start()
    assert wait_for(lambda: rig.marked("b"), LONG)        # the hung paper did not stall the next one
    s = rig.state("a")
    assert s["state"] == "waiting" and s["total"] is None and s["why"] == "the PDF's tables could not be listed; trying again later"
    assert not rig.marked("a")


def test_a_paper_whose_tables_cannot_be_listed_is_given_up_after_a_few_tries(rig, engine, monkeypatch):
    rig.paper("a", 1)
    monkeypatch.setattr(tablequeue, "JOBS_PAUSE", 0.0)
    monkeypatch.setattr(tablequeue, "jobs_command", lambda pdf, blocks: CRASH)
    rig.start()
    assert wait_for(lambda: rig.state("a")["state"] == "none", LONG)
    assert rig.state("a")["why"] == "the PDF's tables could not be listed" and engine.chat_requests() == []


def test_a_render_child_that_exits_non_zero_is_a_render_failure(rig, engine, monkeypatch):
    rig.paper("p", 1)
    monkeypatch.setattr(tablequeue, "render_command", lambda pdf, out, job: CRASH)
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    [r] = rig.records("p").values()
    assert (r["status"], r["reason"]) == ("kept", "render_failed") and engine.chat_requests() == []


@pytest.mark.parametrize("which", ["jobs", "render"])
def test_stop_during_a_hanging_child_returns_and_leaves_no_child(rig, engine, monkeypatch, which):
    rig.paper("p", 1)
    marker = f"hang-{which}-{os.getpid()}-{time.monotonic_ns()}"
    cmd = [sys.executable, "-c", f"import time; time.sleep(600)  # {marker}"]
    if which == "jobs":
        monkeypatch.setattr(tablequeue, "jobs_command", lambda pdf, blocks: cmd)
    else:
        monkeypatch.setattr(tablequeue, "render_command", lambda pdf, out, job: cmd)
    rig.start()
    assert wait_for(lambda: rig.queue._child is not None, LONG)
    pid = rig.queue._child.pid
    t = rig.queue._thread
    rig.queue.stop()
    assert not t.is_alive() and rig.queue._child is None
    assert wait_for(lambda: not pid_alive(pid), LONG)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# ---- readings are tied to the table they were read for -----------------------------------------
def test_a_reading_made_for_another_parse_is_read_again_and_the_paper_is_applied_afresh(rig, engine):
    data, tables = rig.paper("p", 1)
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    rig.queue.stop()
    bp = rig.lib.blocks_path("p")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    block = next(b for b in doc["blocks"] if b["id"] == tables[0])
    block["text"] += "\n- Item = Item Z; Group 1 = 1.5"   # a new parse of the same table: the stored reading no longer fits it
    bp.write_text(json.dumps(doc), encoding="utf-8")
    held = threading.Event()
    engine.table_log.clear()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    rig.start()
    assert wait_for(lambda: rig.queue._flights, LONG)
    assert not rig.marked("p") and rig.state("p")["done"] == 0      # pending again, and nothing stale is applied meanwhile
    held.set()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.table_log[:2] == ["start", "done"] and rig.records("p")[tables[0]]["jobhash"] == rig.hash("p", tables[0])


def test_a_paper_whose_readings_go_stale_tells_the_applied_hook_so_the_open_paper_is_read_again(rig, engine):
    data, tables = rig.paper("p", 1)
    engine.tables = [right(0)]
    told = []
    rig.start(applied=told.append)
    assert wait_for(lambda: rig.marked("p") and told == ["p"], LONG)
    rig.queue.stop()
    bp = rig.lib.blocks_path("p")
    doc = json.loads(bp.read_text(encoding="utf-8"))
    block = next(b for b in doc["blocks"] if b["id"] == tables[0])
    block["text"] += "\n- Item = Item Z; Group 1 = 1.5"
    bp.write_text(json.dumps(doc), encoding="utf-8")
    held = threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)]
    rig.start(applied=told.append)
    assert wait_for(lambda: rig.queue._flights, LONG)
    assert not rig.marked("p") and told == ["p", "p"]   # the paper's text went back to the parser's: the model's read of it is stale
    held.set()
    assert wait_for(lambda: rig.marked("p") and told == ["p", "p", "p"], LONG)


# ---- l. the open paper's tables first ----------------------------------------------------------
def spy_reads(monkeypatch):
    """The first decimal of each table sent, in order: table k carries 10(k+1).5, so it names the table."""
    seen, real = [], T.read_one

    def spy(job, png, post):
        seen.append(next(w for w in job["words"] if w.endswith(".5")))
        return real(job, png, post)
    monkeypatch.setattr(T, "read_one", spy)
    return seen


def three_papers(rig, n=2):
    for i, pid in enumerate("abc"):
        rig.paper(pid, n, base=5 * i, added=f"2026-0{i + 1}-01T00:00:00+00:00")


def test_the_open_papers_tables_are_read_first_then_the_others_in_the_old_order(rig, engine, monkeypatch):
    three_papers(rig)
    seen = spy_reads(monkeypatch)
    engine.tables = [right(k) for k in (5, 6, 0, 1, 10, 11)]
    rig.start(open_paper=lambda: "b")
    assert wait_for(lambda: all(rig.marked(p) for p in "abc"), LONG)
    assert seen == ["60.5", "70.5", "10.5", "20.5", "110.5", "120.5"]
    assert len(engine.chat_requests()) == 6 and all(len(rig.records(p)) == 2 for p in "abc")   # no table twice


def test_opening_another_paper_mid_way_redirects_the_next_table_and_no_table_is_read_twice(rig, engine, monkeypatch):
    three_papers(rig)
    seen = spy_reads(monkeypatch)
    opened, held = [None], threading.Event()
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=held)] + [right(k) for k in (10, 11, 1, 5, 6)]
    rig.start(open_paper=lambda: opened[0])
    assert wait_for(lambda: seen == ["10.5"] and rig.queue._flights, LONG)   # a's first table is in flight
    opened[0] = "c"
    held.set()
    assert wait_for(lambda: all(rig.marked(p) for p in "abc"), LONG)
    assert seen == ["10.5", "110.5", "120.5", "20.5", "60.5", "70.5"]   # the table in flight finished; c's came next
    assert len(engine.chat_requests()) == 6 and all(len(rig.records(p)) == 2 for p in "abc")


def test_an_open_paper_with_nothing_left_to_read_changes_nothing(rig, engine, monkeypatch):
    rig.paper("a", 1, added="2026-01-01T00:00:00+00:00")
    engine.tables = [right(0)]
    rig.start()
    assert wait_for(lambda: rig.marked("a"), LONG)
    rig.queue.stop()
    rig.paper("b", 1, base=5, added="2026-02-01T00:00:00+00:00")
    rig.paper("c", 1, base=10, added="2026-03-01T00:00:00+00:00")
    seen = spy_reads(monkeypatch)
    engine.tables = [right(5), right(10)]
    rig.start(open_paper=lambda: "a")
    assert wait_for(lambda: rig.marked("b") and rig.marked("c"), LONG)
    assert seen == ["60.5", "110.5"] and len(engine.chat_requests()) == 3


@pytest.mark.parametrize("name", ["gone", None, "not a paper id"])
def test_an_open_paper_that_was_deleted_or_is_unknown_is_ignored(rig, engine, monkeypatch, name):
    three_papers(rig, 1)
    rig.paper("gone", 1, base=15, added="2026-04-01T00:00:00+00:00")
    rig.lib.remove("gone")
    seen = spy_reads(monkeypatch)
    engine.tables = [right(0), right(5), right(10)]
    rig.start(open_paper=lambda: name)
    assert wait_for(lambda: all(rig.marked(p) for p in "abc"), LONG)
    assert seen == ["10.5", "60.5", "110.5"]


def test_the_open_paper_that_finishes_is_applied_once_and_the_applied_hook_hears_of_it(rig, engine):
    three_papers(rig, 1)
    engine.tables = [right(10), right(0), right(5)]
    told = []
    rig.start(open_paper=lambda: "c", applied=told.append)
    assert wait_for(lambda: all(rig.marked(p) for p in "abc"), LONG)
    assert told == ["c", "a", "b"]   # one apply per paper, the open one first


# ---- what the page is told never carries an exception's own words -------------------------------
def test_a_failing_post_with_a_path_in_its_message_shows_a_fixed_phrase_and_logs_the_detail(rig, engine, capsys):
    rig.paper("p", 1)

    def post(body, stop, progress):
        raise OSError("[Errno 2] No such file or directory: '/Users/someone/data/secret.bin'")
    rig.start(post=post, retry_pause=60)
    assert wait_for(lambda: rig.state("p")["why"] == "the picture reader failed; trying again", LONG)
    assert "/Users" not in json.dumps(rig.state("p"))
    assert "/Users/someone/data/secret.bin" in capsys.readouterr().err


def test_a_cache_that_cannot_be_read_shows_a_fixed_phrase_and_logs_the_detail(rig, engine, capsys):
    rig.paper("p", 1)
    rig.start()
    assert wait_for(lambda: rig.state("p") and rig.state("p")["total"], LONG)

    def broken(*a, **k):
        raise sqlite3.OperationalError("unable to open database file /Users/someone/data/tables.db")
    rig.store.pending = broken
    s = rig.state("p")
    assert s["why"] == "the table cache could not be read" and "/Users" not in json.dumps(s)
    assert "/Users/someone/data/tables.db" in capsys.readouterr().err


# ---- several slots: tables side by side (see the module's docstring) ------------------------------
def by_picture(monkeypatch, rig, engine, **replies):
    """Answer each table request with the reading of the table in its picture, whatever order they arrive in.
    `replies`: {"t<k>": TableReply} for a first try of table k that is answered differently."""
    import base64
    pictures = {}
    real = T.read_one

    def spy(job, png, post):
        k = int(next(w for w in job["words"] if w.endswith(".5")).split(".")[0]) // 10 - 1
        pictures[png] = k
        return real(job, png, post)
    monkeypatch.setattr(T, "read_one", spy)
    first = {int(name[1:]): r for name, r in replies.items()}

    def answer(body):
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        k = pictures[base64.b64decode(url.split(",", 1)[1])]
        return first.pop(k, None) or right(k)
    engine.table_default = answer


def held(k):
    """A reading under way: its picture is taken in (pieces have come) and it does not end until `hold` is set."""
    return TableReply(text=markdown(rows_of(k)), hold=threading.Event())


def several(rig, **kw):
    return rig.make(slots=lambda: 4, pressure=lambda: 2, **kw)   # warning is this Mac's usual state: still four


def flying(rig):
    return len(rig.queue._flights)


def test_four_tables_are_read_at_once_each_on_its_own_slot_and_the_paper_is_applied_once(rig, engine, monkeypatch):
    rig.paper("p", 6)
    replies = {f"t{k}": held(k) for k in range(4)}
    by_picture(monkeypatch, rig, engine, **replies)
    applied = []
    several(rig, applied=applied.append).start()
    assert wait_for(lambda: engine.table_log.count("start") == 4, LONG), engine.table_log
    time.sleep(0.6)   # a few turns of the worker: no fifth one
    assert flying(rig) == 4 and engine.table_log.count("start") == 4
    assert sorted(engine.table_slots) == [1, 2, 3, 4] and rig.forgets == 0
    assert not rig.gate.locked()   # no table takes the question lock
    s = rig.state("p")
    assert s["state"] == "reading" and (s["done"], s["total"]) == (0, 6)
    for r in replies.values():
        r.hold.set()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert len(rig.records("p")) == 6 and engine.table_log.count("start") == 6 and applied == ["p"]
    assert {r["status"] for r in rig.records("p").values()} == {"same"}
    assert wait_for(lambda: flying(rig) == 0, LONG)
    erased = [r["path"] for r in engine.requests if "action=erase" in r["path"]]
    assert len(erased) == 6 and set(erased) <= {f"/slots/{i}?action=erase" for i in (1, 2, 3, 4)}   # never the chat's slot 0


def test_a_question_cuts_all_but_the_one_furthest_along_and_every_table_ends_with_one_record(rig, engine, monkeypatch):
    rig.paper("p", 4)
    ahead = TableReply(text=markdown(rows_of(2)), hold=threading.Event())   # has written its whole answer, not finished
    behind = {f"t{k}": TableReply(text="|", hold=threading.Event()) for k in (0, 1, 3)}   # one piece in, no more
    by_picture(monkeypatch, rig, engine, t2=ahead, **behind)
    several(rig, idle=1.0).start()
    assert wait_for(lambda: engine.table_log.count("start") == 4 and any(f.got for f in list(rig.queue._flights.values())), LONG)
    with rig.gate:   # the question
        assert rig.queue.yield_now() is True
        assert flying(rig) == 1 and [f.got > 0 for f in rig.queue._flights.values()] == [True]
        assert rig.queue.yield_now() is True and flying(rig) == 1   # asked again each turn of the wait: the same one stays
        assert wait_for(lambda: engine.table_log.count("cut") == 3, LONG)
        time.sleep(1.5)   # longer than the quiet time, but the answer is still being written
        assert engine.table_log.count("start") == 4 and rig.records("p") == {}
        ahead.hold.set()   # the one left finishes beside the answer
        assert wait_for(lambda: len(rig.records("p")) == 1, LONG)
        time.sleep(0.6)
        assert engine.table_log.count("start") == 4   # and no other takes its place
    assert rig.queue._failures == {} and rig.queue._pause_until == 0.0
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert len(rig.records("p")) == 4 and engine.table_log.count("start") == 7 and engine.table_log.count("done") == 4


def test_a_switch_cuts_every_table_and_a_delete_only_its_papers(rig, engine, monkeypatch):
    rig.paper("a", 2, base=0, added="2026-01-01T00:00:00+00:00")
    rig.paper("b", 2, base=2, added="2026-02-01T00:00:00+00:00")
    by_picture(monkeypatch, rig, engine, **{f"t{k}": held(k) for k in range(4)})
    several(rig, idle=3600).start()
    rig.queue._last_activity = float("-inf")
    assert wait_for(lambda: flying(rig) == 4, LONG)
    assert rig.queue.yield_all("a") is True
    assert sorted(pid for pid, _ in rig.queue._flights) == ["b", "b"]
    assert rig.queue.yield_all() is True and flying(rig) == 0
    assert wait_for(lambda: engine.table_log.count("cut") == 4, LONG) and rig.records("a") == rig.records("b") == {}


def test_when_memory_is_short_tables_are_read_one_at_a_time(rig, engine, monkeypatch):
    rig.paper("p", 3)
    first = held(0)
    by_picture(monkeypatch, rig, engine, t0=first)
    rig.make(slots=lambda: 4, pressure=lambda: 4).start()
    assert wait_for(lambda: engine.table_log == ["start"], LONG)
    time.sleep(0.6)
    assert engine.table_log == ["start"]
    first.hold.set()
    assert wait_for(lambda: rig.marked("p"), LONG)
    assert engine.table_log == ["start", "done"] * 3


def test_only_as_many_tables_as_fit_the_free_part_of_the_window_are_read_at_once(rig, engine, monkeypatch):
    rig.paper("p", 4)
    replies = {f"t{k}": held(k) for k in range(4)}
    by_picture(monkeypatch, rig, engine, **replies)
    monkeypatch.setattr(tablequeue, "table_tokens", lambda job: 1000)
    several(rig, room=lambda: 2500).start()
    assert wait_for(lambda: engine.table_log.count("start") == 2, LONG)
    time.sleep(0.6)
    assert engine.table_log.count("start") == 2
    for r in replies.values():
        r.hold.set()
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_a_tables_share_of_the_window_counts_its_picture_its_prompt_and_its_answer_cap():
    small = tablequeue.table_tokens({"box": [0, 0, 72, 72], "words": ["1"]})   # 300 x 300 px: 11 x 11 tiles of 28
    assert small == 121 + 8 + tablequeue.PROMPT_TOKENS + T.request_body(b"", ["1"])["max_tokens"]
    # the largest picture and the longest answer: two such tables still fit beside a full 40960 chat in 65536
    largest = tablequeue.table_tokens({"box": [0, 0, 600, 800], "words": []})
    assert 9000 < largest and 2 * largest <= 65536 - 40960


def test_a_question_does_not_wait_for_a_cut_tables_slot_to_be_emptied_nor_keep_a_finished_one(rig, engine, monkeypatch):
    rig.paper("p", 4)
    emptying = threading.Event()   # the engine answers an erase only when it has let go of the picture
    monkeypatch.setattr(tablequeue, "erase_slot", lambda url, slot: emptying.wait(LONG))
    by_picture(monkeypatch, rig, engine, t1=held(1), t2=held(2), t3=held(3))   # table 0 finishes at once
    several(rig, idle=3600).start()
    assert wait_for(lambda: len(rig.records("p")) == 1 and flying(rig) == 4, LONG)   # the finished one still holds its slot
    began = time.monotonic()
    assert rig.queue.yield_now() is True
    assert time.monotonic() - began < LONG / 2      # the erase would take LONG
    left = [f.done for f in rig.queue._flights.values()]
    assert sorted(left) == [False, True]   # one still reading goes on, beside the finished one
    emptying.set()


def test_no_table_starts_while_a_question_waits_for_the_cut_ones_to_end(rig, engine):
    rig.paper("p", 6)
    posts = []

    def slow_to_end(body, stop, progress):
        posts.append(body["id_slot"])
        progress()   # its picture is taken in, so the next is sent
        while not stop():
            time.sleep(0.01)
        time.sleep(1.0)   # longer than the quiet time
        raise tablequeue.Aborted()
    several(rig, idle=0.1, post=slow_to_end).start()
    assert wait_for(lambda: len(posts) == 4, LONG)
    with rig.gate:
        assert rig.queue.yield_now() is True
        assert len(posts) == 4 and flying(rig) == 1
    rig.queue.stop()


def test_the_last_table_beside_an_answer_changes_the_papers_text_only_after_the_answer(rig, engine, monkeypatch):
    rig.paper("p", 1)
    last = held(0)
    by_picture(monkeypatch, rig, engine, t0=last)
    several(rig).start()
    assert wait_for(lambda: flying(rig) == 1, LONG)
    before = table_text(rig, "p")
    with rig.gate:   # a question: the one table goes on beside it, and is the paper's last
        rig.queue.yield_now()
        last.hold.set()
        assert wait_for(lambda: len(rig.records("p")) == 1 and flying(rig) == 0, LONG)
        time.sleep(1.5)
        assert not rig.marked("p") and table_text(rig, "p") == before
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_no_picture_is_made_while_an_answer_is_written(rig, engine, monkeypatch):
    rig.paper("p", 2)
    made, real = [], tablequeue.render_command
    monkeypatch.setattr(tablequeue, "render_command", lambda *a: (made.append(1), real(*a))[1])
    with rig.gate:
        several(rig).start()
        assert wait_for(lambda: rig.state("p")["why"] == "an answer is being written", LONG)
        time.sleep(1.5)
        assert made == []
    assert wait_for(lambda: rig.marked("p"), LONG)


def test_a_table_that_ends_every_request_on_the_server_does_not_give_up_its_neighbours(rig, engine, monkeypatch):
    rig.paper("p", 4)
    real = T.read_one
    monkeypatch.setattr(T, "read_one", lambda job, png, post: real(job, png, lambda b: post({**b, "k": job["block"]})))
    bad = "b3"
    live, lock, down = set(), threading.Lock(), threading.Event()

    def post(body, stop, progress):
        k = body["k"]
        with lock:
            live.add(k)
        try:
            # the bad one ends the server's requests after 3 s: long enough for the others' pictures to be made
            end = time.monotonic() + (3 if k == bad else 4)
            while time.monotonic() < end and not down.is_set():
                time.sleep(0.05)
            if k == bad or down.is_set():
                down.set()
                time.sleep(0.3)
                raise OSError("server error for every slot")
            return {"choices": [{"finish_reason": "stop", "message": {"content": markdown(rows_of((int(k[1:]) - 3) // 4))}}]}
        finally:
            with lock:
                live.discard(k)
                if not live:
                    down.clear()
    monkeypatch.setattr(tablequeue, "erase_slot", lambda url, slot: None)
    several(rig, post=post).start()
    assert wait_for(lambda: rig.marked("p"), LONG)
    reasons = {b: r["reason"] for b, r in rig.records("p").items()}
    assert reasons.pop(bad) == "reader_failed" and "reader_failed" not in reasons.values()


def test_a_reading_that_ends_after_a_new_parse_moved_the_blocks_goes_to_the_moved_block(rig, engine, monkeypatch):
    data, tables = rig.paper("p", 2)
    second = held(1)
    by_picture(monkeypatch, rig, engine, t1=second)
    several(rig, idle=0.0).start()
    assert wait_for(lambda: len(rig.records("p")) == 1 and flying(rig) == 1, LONG)
    new = json.loads(json.dumps(data))   # four more blocks in front: every id moves up
    names = {b["id"]: f"b{int(b['id'][1:]) + 4}" for b in new["blocks"]}
    for b in new["blocks"]:
        b["id"], b["caption"] = names[b["id"]], names.get(b.get("caption"))
    new["blocks"][:0] = [{**data["blocks"][0], "id": f"b{i + 1}", "type": "paragraph", "text": f"new words {i}",
                          "bbox": [0, i, 5, i + 1], "caption": None} for i in range(4)]
    out = rig.lib.root / library.REPARSE / "p"
    out.mkdir(parents=True)
    (out / "blocks.json").write_text(json.dumps(new))
    rig.lib._swap_parse("p", out, new)
    second.hold.set()
    assert wait_for(lambda: rig.marked("p"), LONG)
    records = rig.records("p")
    assert {b: r["jobhash"] for b, r in records.items()} == {names[t]: rig.hash("p", names[t]) for t in tables}
    assert engine.table_log.count("start") == 2


def test_the_next_picture_is_sent_only_once_the_one_before_is_taken_in(rig, engine, monkeypatch):
    rig.paper("p", 3)
    first = TableReply(text=markdown(rows_of(0)), gate=threading.Event())   # held before its first piece: encoding
    by_picture(monkeypatch, rig, engine, t0=first, t1=held(1), t2=held(2))
    several(rig).start()
    assert wait_for(lambda: flying(rig) == 1, LONG)
    time.sleep(2)
    assert engine.table_log == ["start"]
    first.gate.set()
    assert wait_for(lambda: flying(rig) == 2 and engine.table_log.count("start") == 3, LONG)
