"""Saved processed papers (papercache.py): after a model switch or a paper change the first answer restores the state
the engine saved for (this model, this fixed prompt) instead of reading the prompt again. Runs on the stand-in
`llama-server` (tests/stand_in_llama.py), whose one slot remembers the last prompt, reports `cache_n` and saves and
restores it to a file. No real model is started."""
import json
import os
import re
import threading
import time

import pytest

import engine
import papercache
from conftest import FIX, PAPER_ID, ask, make_package
from standin import wait_for
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (srv is a fixture)
from test_models import F9, F27, api, idle, make, rig, wait_loaded  # noqa: F401  (fixtures and helpers)

HASH_FILE = re.compile(r"^[0-9a-f]{64}\.bin$")


def load(api, mid):
    api.models.select(mid)
    wait_loaded(api.models, mid)


def ask_paper(api, paper=PAPER_ID, text="What is the design?"):
    """One stateless question; returns the events."""
    status, events = api.chat({**ask(text), "paper": paper})
    assert status == 200, events
    assert not of(events, "error"), events
    return events


def pc(events, kind="done"):
    return of(events, kind)[0]["paper_cache"]


def slot_files(api):
    return sorted(api.models.slot_dir.glob("*"))


def slot_calls(api, model_file=F9):
    log = api.rig.ctl / f"{model_file}.slots.log"
    return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []


def add_paper(api, pid, title):
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(api.dir / "library", pid, {**blocks, "title": title})


# ---- saving ---------------------------------------------------------------------------
def test_the_first_answer_on_a_model_and_paper_saves_its_state_under_a_hash_name(api):
    load(api, "9b")
    assert api.models.slot_dir.is_dir() and slot_files(api) == []
    events = ask_paper(api)
    info = pc(events)
    assert info["saved"] is True and info["restored"] is False and info["used"] is False
    assert info["tokens_reused"] == 0 and info["seconds"] is not None and "no saved state" in info["reason"]
    assert pc(events, "context")["saved"] is False   # the page is told at the start what happened before the answer
    (f,) = slot_files(api)
    assert HASH_FILE.match(f.name)
    assert [c["action"] for c in slot_calls(api)] == ["save"]


def test_the_same_model_and_paper_again_does_not_save_a_second_time(api):
    load(api, "9b")
    ask_paper(api)
    (f,) = slot_files(api)
    stamp = f.stat().st_mtime_ns
    info = pc(ask_paper(api, text="And the results?"))
    assert info["saved"] is False and info["restored"] is False and "already holds" in info["reason"]
    assert info["tokens_reused"] > 0   # the engine's own memory of the prompt, no disk involved
    assert [c["action"] for c in slot_calls(api)] == ["save"] and f.stat().st_mtime_ns == stamp


def test_a_stopped_answer_saves_nothing_and_the_next_complete_one_does(api, monkeypatch):
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "3")
    load(api, "9b")
    c, r = api.request("POST", "/api/chat", {**ask("stop me"), "paper": PAPER_ID})
    try:
        while b'"type": "token"' not in r.readline():
            pass   # the answer has begun
    finally:
        r.close()
        c.close()   # Stop
    api.rig.release(F9)   # the engine goes on; the app finds the page gone at the next word
    assert wait_for(lambda: idle(api.app), 30)
    assert slot_calls(api) == [] and slot_files(api) == []
    assert pc(ask_paper(api))["saved"] is True
    assert [c["action"] for c in slot_calls(api)] == ["save"]


# ---- restoring ------------------------------------------------------------------------
def test_switching_away_and_back_restores_the_saved_state_and_the_model_reuses_it(api):
    load(api, "9b")
    first = ask_paper(api)
    fixed = pc(first, "context") and of(first, "context")[0]["fixed_tokens"]
    load(api, "27b")
    cold = pc(ask_paper(api))   # a model that has no file yet: the prompt is read from scratch
    assert cold["restored"] is False and cold["tokens_reused"] == 0 and cold["saved"] is True
    assert len(slot_files(api)) == 2   # one file per (model, prompt)
    load(api, "9b")
    events = ask_paper(api)
    ctx, done = pc(events, "context"), pc(events)
    assert ctx["restored"] is True and done["restored"] is True and done["used"] is True and done["saved"] is False
    assert done["tokens_reused"] >= fixed > 0   # the whole fixed prompt was read from the file, not by the model
    assert done["seconds"] is not None and "restored" in done["reason"]
    assert [c["action"] for c in slot_calls(api)] == ["save", "restore"]
    assert [c["action"] for c in slot_calls(api, F27)] == ["save"]


def test_another_paper_asked_in_between_does_not_cost_the_first_one_its_saved_state(api):
    add_paper(api, "second-paper", "A second paper")
    load(api, "9b")
    ask_paper(api)
    assert pc(ask_paper(api, "second-paper"))["saved"] is True
    assert len(slot_files(api)) == 2
    back = pc(ask_paper(api))   # the engine's slot holds the second paper now
    assert back["restored"] is True and back["used"] is True and back["tokens_reused"] > 0
    again = pc(ask_paper(api, "second-paper"))
    assert again["restored"] is True and again["saved"] is False


def test_the_stored_answer_carries_what_the_cache_did_and_a_restart_of_the_engine_restores(api):
    load(api, "9b")
    chat = new_chat(api)
    ask_saved(api, chat, "first")
    load(api, "27b")
    load(api, "9b")   # a fresh engine process: its slot is empty
    events = ask_saved(api, chat, "second")
    assert of(events, "done")[0]["paper_cache"]["used"] is True
    msgs = ok(api, "GET", f"/api/chats/{chat['id']}")["messages"]
    answers = [m for m in msgs if m["role"] == "assistant"]
    first, second = (a["meta"]["context"]["paper_cache"] for a in answers)
    assert first["saved"] is True and first["restored"] is False
    assert second["used"] is True and second["restored"] is True and second["tokens_reused"] > 0


def test_a_changed_fixed_prompt_is_another_key_and_does_not_restore_the_old_state(api, monkeypatch):
    load(api, "9b")
    fixed = of(ask_paper(api), "context")[0]["fixed_tokens"]
    load(api, "27b")
    load(api, "9b")
    monkeypatch.setitem(api.app.CFG, "fixed_limit", fixed - 200)   # a shorter prompt: sections are left out of it
    info = pc(ask_paper(api))
    assert info["restored"] is False and info["saved"] is True and info["tokens_reused"] == 0
    assert len(slot_files(api)) == 2
    assert [c["action"] for c in slot_calls(api)] == ["save", "save"]   # and no restore was even tried


def test_what_the_engine_was_started_with_is_part_of_the_key(api):
    load(api, "9b")
    ident = api.models.state_identity()
    cache = api.app.paper_cache()
    base = cache.key(ident, "text")
    assert base == cache.key({**ident, "start": 99}, "text")   # a restart on its own does not change what is valid
    for change in ({"flags": [*ident["flags"], "--extra"]}, {"files": [["x", 1, 2]]}, {"build": "b9999"}, {"model": "27b"}):
        assert cache.key({**ident, **change}, "text") != base, change
    assert cache.key(ident, "text!") != base
    other = papercache.PaperCache(cache.folder, 1, lambda: ident, cache._post, extra="other tools")
    assert other.key(ident, "text") != base
    assert cache.key({k: v for k, v in ident.items() if k != "build"}, "text") == cache.key({**ident, "build": None}, "text")


def test_the_build_the_engine_reports_is_in_the_key_and_a_changed_model_file_is_another_key(api, monkeypatch):
    monkeypatch.setenv("STAND_IN_BUILD", "b1234-test")
    load(api, "9b")
    ident = api.models.state_identity()
    assert ident["build"] == "b1234-test" and ident["start"] == 1 and ident["files"][0][0] == str(api.rig.cache / F9)
    ask_paper(api)
    key_before = os.listdir(api.models.slot_dir)
    api.models.select("27b")
    wait_loaded(api.models, "27b")
    (api.rig.cache / F9).write_bytes((api.rig.cache / F9).read_bytes() + b"\0")   # the file was replaced: size and mtime differ
    load(api, "9b")
    assert api.models.state_identity()["start"] == 3
    assert pc(ask_paper(api))["restored"] is False
    assert len(os.listdir(api.models.slot_dir)) == len(key_before) + 1


def test_without_a_build_in_props_the_key_is_made_without_it(api):
    load(api, "9b")
    assert api.models.state_identity()["build"] is None
    assert pc(ask_paper(api))["saved"] is True


# ---- failures never fail an answer ---------------------------------------------------------
@pytest.mark.parametrize("damage", ["garbage", "restore_fails"])
def test_a_saved_state_that_cannot_be_restored_is_deleted_and_the_answer_still_arrives(api, damage):
    load(api, "9b")
    ask_paper(api)
    load(api, "27b")
    load(api, "9b")
    (f,) = [p for p in slot_files(api)]
    if damage == "garbage":
        f.write_text("not a saved state")
    else:
        (api.rig.ctl / f"{F9}.slot_fail").write_text("restore")
    events = ask_paper(api)
    assert of(events, "done")[0]["finish"] == "stop" and of(events, "token")
    info = pc(events)
    assert info["restored"] is False and info["used"] is False and info["tokens_reused"] == 0
    assert "restoring the saved state failed" in info["reason"] and "deleted" in info["reason"]
    assert "restoring" in ok(api, "GET", "/api/models")["paper_cache"]["problem"]
    # the file was deleted, then this answer saved a good one under the same name
    assert info["saved"] is True and f.is_file() and json.loads(f.read_text())["tokens"]
    (api.rig.ctl / f"{F9}.slot_fail").unlink(missing_ok=True)
    load(api, "27b")
    load(api, "9b")
    assert pc(ask_paper(api))["used"] is True   # and it works


def test_a_failed_save_is_recorded_leaves_no_file_and_is_not_tried_again(api):
    (api.rig.ctl / f"{F9}.slot_fail").write_text("save")
    load(api, "9b")
    info = pc(ask_paper(api))
    assert info["saved"] is False and "saving the state failed" in info["reason"] and "no space left" in info["reason"]
    assert slot_files(api) == []
    again = pc(ask_paper(api, text="Another question"))
    assert again["saved"] is False and "earlier save failed" in again["reason"]
    assert [c["action"] for c in slot_calls(api)] == ["save"]   # one attempt, not one per answer
    assert "no space left" in ok(api, "GET", "/api/models")["paper_cache"]["problem"]


def test_a_save_folder_the_engine_cannot_write_to_is_a_failed_save_and_the_answer_arrives(api):
    load(api, "9b")
    api.models.slot_dir.rmdir()
    events = ask_paper(api)
    info = pc(events)
    assert of(events, "done")[0]["finish"] == "stop" and info["saved"] is False and "saving the state failed" in info["reason"]


# ---- size cap ---------------------------------------------------------------------------
def test_the_cap_removes_the_least_recently_used_file_first(api, monkeypatch):
    add_paper(api, "second-paper", "A second paper")
    add_paper(api, "third-paper", "A third paper")
    load(api, "9b")
    ask_paper(api)
    (a,) = slot_files(api)
    os.utime(a, (1, 1))   # long ago
    ask_paper(api, "second-paper")
    b = next(p for p in slot_files(api) if p != a)
    os.utime(b, (2, 2))
    size = max(a.stat().st_size, b.stat().st_size)
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 2 * size + size // 2)   # room for two, not three
    ask_paper(api, "third-paper")
    left = {p.name for p in slot_files(api)}
    assert a.name not in left and b.name in left and len(left) == 2
    assert ok(api, "GET", "/api/models")["paper_cache"]["files"] == 2


def test_using_a_file_makes_it_recent_so_the_cap_removes_another(api, monkeypatch):
    add_paper(api, "second-paper", "A second paper")
    add_paper(api, "third-paper", "A third paper")
    load(api, "9b")
    ask_paper(api)
    (a,) = slot_files(api)
    ask_paper(api, "second-paper")
    b = next(p for p in slot_files(api) if p != a)
    os.utime(a, (1, 1))
    os.utime(b, (2, 2))
    ask_paper(api)   # restores a: now the most recently used
    size = max(a.stat().st_size, b.stat().st_size)
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 2 * size + size // 2)
    ask_paper(api, "third-paper")
    left = {p.name for p in slot_files(api)}
    assert a.name in left and b.name not in left


def test_a_state_larger_than_the_whole_cap_is_removed_and_said_so(api, monkeypatch):
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 10)
    load(api, "9b")
    info = pc(ask_paper(api))
    assert info["saved"] is False and "larger than the whole size cap" in info["reason"] and slot_files(api) == []
    assert "earlier save failed" in pc(ask_paper(api))["reason"]


def test_the_cap_turned_to_zero_switches_the_cache_off_and_says_so(api, monkeypatch):
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 0)
    load(api, "9b")
    d = ok(api, "GET", "/api/models")["paper_cache"]
    assert d["enabled"] is False and "cap is 0" in d["reason"]
    info = pc(ask_paper(api))
    assert info["saved"] is False and info["used"] is False and info["reason"].startswith("off")
    assert slot_files(api) == [] and slot_calls(api) == []


def test_the_engine_gets_the_save_folder_and_it_exists(api):
    load(api, "9b")
    a = api.rig.args(F9)
    assert a[a.index("--slot-save-path") + 1] == str(api.models.slot_dir) and api.models.slot_dir.is_dir()
    d = ok(api, "GET", "/api/models")
    assert d["slot_dir"] == str(api.models.slot_dir)
    assert d["paper_cache"]["enabled"] is True and d["paper_cache"]["cap_bytes"] == 8 * 1000 ** 3
    assert set(d["paper_cache"]) == {"enabled", "reason", "cap_bytes", "files", "bytes", "problem"}   # counts, never names


# ---- external engine ------------------------------------------------------------------------
def test_with_an_engine_the_app_did_not_start_the_cache_is_off_and_says_so(srv, engine):
    d = ok(srv, "GET", "/api/models")
    assert d["managed"] is False and d["paper_cache"]["enabled"] is False
    assert "started outside the app" in d["paper_cache"]["reason"]
    status, events = srv.chat(ask("What is the design?"))
    assert status == 200
    info = of(events, "done")[0]["paper_cache"]
    assert info["used"] is False and info["saved"] is False and info["reason"].startswith("off")
    assert of(events, "context")[0]["paper_cache"]["reason"] == info["reason"]
    assert not [r for r in engine.requests if r["path"].startswith("/slots")]


# ---- files are private and named by hash only ----------------------------------------------------
def test_file_names_are_hashes_and_no_request_field_reaches_a_path(api):
    add_paper(api, "odd-paper", "../../etc/passwd .. / \\ title")
    load(api, "9b")
    hostile = {"filename": "../escape", "slot_file": "../../x", "folder": "/tmp", "chat_id_": "../y", "id": "../z"}
    status, events = api.chat({**ask("../../etc/passwd"), "paper": "odd-paper", **hostile})
    assert status == 200 and of(events, "done")
    ask_paper(api)
    names = [p.name for p in slot_files(api)]
    assert len(names) == 2 and all(HASH_FILE.match(n) for n in names)
    assert all(HASH_FILE.match(c["filename"]) for c in slot_calls(api))
    assert not [p for p in api.models.slot_dir.parent.iterdir() if p.name in ("escape", "x", "y", "z")]
    for url in ("/api/slots", "/slots/0", "/api/papercache", "/api/models/slots"):
        assert req(api, "GET", url)[0] == 404   # nothing lists or serves the files
    assert not any(n in json.dumps(ok(api, "GET", "/api/models")) for n in names)


def test_only_files_the_cache_made_are_touched_by_the_cap(api, monkeypatch):
    load(api, "9b")
    stray = api.models.slot_dir / "notes.txt"
    stray.write_text("not ours")
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", 10)
    ask_paper(api)
    assert stray.read_text() == "not ours"


# ---- never during a generation -------------------------------------------------------------------
def test_a_save_never_runs_while_an_answer_is_being_generated(api, monkeypatch):
    monkeypatch.setenv("STAND_IN_ANSWER_HOLD", "3")   # three words, then the stand-in waits to be released
    load(api, "9b")
    c, r = api.request("POST", "/api/chat", {**ask("hold"), "paper": PAPER_ID})
    try:
        while b'"type": "token"' not in r.readline():
            pass   # the answer has begun and the stand-in is holding it
        assert slot_calls(api) == [], "a slot call was made before the answer was over"
        api.rig.release(F9)
        assert b'"type": "done"' in r.read()
    finally:
        r.close()
        c.close()
    calls = slot_calls(api)
    assert [c["action"] for c in calls] == ["save"]
    assert calls[0]["active"] == 0   # the engine had no answer in progress when the save arrived
    load(api, "27b")
    load(api, "9b")
    ask_paper(api)
    assert [c["action"] for c in slot_calls(api)] == ["save", "restore"] and all(c["active"] == 0 for c in slot_calls(api))


# ---- the manager ---------------------------------------------------------------------------------
def test_state_identity_is_none_with_nothing_loaded_and_with_an_external_engine(rig, make):
    m = make()
    assert m.state_identity() is None
    assert engine.External(lambda: "http://x", lambda: None).state_identity() is None
