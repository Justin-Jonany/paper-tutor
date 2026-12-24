"""Saved processed papers (papercache.py): after a model switch or a paper change the first answer restores the state
the engine saved for (this model, this fixed prompt) instead of reading the prompt again. Runs on the stand-in
`llama-server` (tests/stand_in_llama.py), whose one slot remembers the last prompt, reports `cache_n` and saves and
restores it to a file. No real model is started."""
import json
import os
import re
import stat
import threading
import time

import pytest

import engine
import papercache
from conftest import FIX, PAPER_ID, ask, make_package
from standin import wait_for
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (srv is a fixture)
from test_models import F9, F27, api, idle, make, rig, wait_loaded  # noqa: F401  (fixtures and helpers)
from test_region_pictures import make_region_paper, region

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
    return sorted(api.models.slot_dir.glob("*.bin"))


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


def test_an_answer_to_a_question_with_a_picture_saves_nothing_and_the_next_one_without_saves(api):
    make_region_paper(api.dir, "regions-1")
    load(api, "9b")
    status, events = api.chat({"paper": "regions-1", "messages": [{"role": "user", "content": "What is this?", "attachments": [region()]}]})
    assert status == 200 and not of(events, "error") and of(events, "context")[0]["pictures"]["sent"] == 1
    info = pc(events)
    assert info["saved"] is False and "carried a picture" in info["reason"] and slot_files(api) == [] and slot_calls(api) == []
    info = pc(ask_paper(api, "regions-1"))
    assert info["saved"] is True and [c["action"] for c in slot_calls(api)] == ["save"] and len(slot_files(api)) == 1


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
    key_before = slot_files(api)
    api.models.select("27b")
    wait_loaded(api.models, "27b")
    (api.rig.cache / F9).write_bytes((api.rig.cache / F9).read_bytes() + b"\0")   # the file was replaced: size and mtime differ
    load(api, "9b")
    assert api.models.state_identity()["start"] == 3
    assert pc(ask_paper(api))["restored"] is False
    assert len(slot_files(api)) == len(key_before) + 1


def test_without_a_build_in_props_the_key_is_made_without_it(api):
    load(api, "9b")
    assert api.models.state_identity()["build"] is None
    assert pc(ask_paper(api))["saved"] is True


# ---- failures never fail an answer ---------------------------------------------------------
def test_a_saved_state_the_engine_calls_bad_is_deleted_and_the_answer_still_arrives(api):
    load(api, "9b")
    ask_paper(api)
    load(api, "27b")
    load(api, "9b")
    (f,) = [p for p in slot_files(api)]
    f.write_text("not a saved state")   # the engine answers HTTP 400 to this one
    events = ask_paper(api)
    assert of(events, "done")[0]["finish"] == "stop" and of(events, "token")
    info = pc(events)
    assert info["restored"] is False and info["used"] is False and info["tokens_reused"] == 0
    assert "restoring the saved state failed" in info["reason"] and "deleted" in info["reason"]
    assert "restoring" in ok(api, "GET", "/api/models")["paper_cache"]["problem"]
    # the file was deleted, then this answer saved a good one under the same name
    assert info["saved"] is True and f.is_file() and json.loads(f.read_text())["tokens"]
    load(api, "27b")
    load(api, "9b")
    assert pc(ask_paper(api))["used"] is True   # and it works


@pytest.mark.parametrize("how", ["server_error", "unreachable"])
def test_a_restore_that_fails_for_another_reason_keeps_the_good_file_and_skips_the_cache_for_the_question(api, monkeypatch, how):
    load(api, "9b")
    ask_paper(api)
    load(api, "27b")
    load(api, "9b")
    (f,) = slot_files(api)
    good = f.read_text()
    real = api.app.engine_json
    if how == "server_error":
        (api.rig.ctl / f"{F9}.slot_fail").write_text("restore")   # HTTP 500
    else:

        def engine_json(path, payload=None, timeout=120):
            if "action=restore" in path:
                raise api.app.EngineError("engine not reachable at x: timed out")   # no HTTP status at all
            return real(path, payload, timeout)
        monkeypatch.setattr(api.app, "engine_json", engine_json)
    events = ask_paper(api)
    assert of(events, "done")[0]["finish"] == "stop" and of(events, "token")
    info = pc(events)
    assert info["restored"] is False and info["saved"] is False and "kept" in info["reason"]
    assert f.read_text() == good
    assert "restoring" in ok(api, "GET", "/api/models")["paper_cache"]["problem"]
    (api.rig.ctl / f"{F9}.slot_fail").unlink(missing_ok=True)
    monkeypatch.setattr(api.app, "engine_json", real)
    load(api, "27b")
    load(api, "9b")
    assert pc(ask_paper(api))["used"] is True   # the file was fine all along


def test_the_slot_calls_time_out_after_a_minute_not_five(api, monkeypatch):
    seen = []
    monkeypatch.setattr(api.app, "engine_json", lambda path, payload=None, timeout=120: seen.append(timeout) or {})
    api.app.slot_post("/slots/0?action=save", {"filename": "x.bin"})
    assert seen == [60]


def test_a_cleanup_error_never_fails_the_answer(api, monkeypatch):
    import pathlib
    load(api, "9b")
    ask_paper(api)
    load(api, "27b")
    load(api, "9b")
    (f,) = slot_files(api)
    f.write_text("not a saved state")   # before() will want to delete it
    real = pathlib.Path.unlink
    folder = api.models.slot_dir

    def unlink(self, *a, **k):
        if self.parent == folder:
            raise PermissionError(13, "simulated: cannot remove")
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    events = ask_paper(api)
    assert of(events, "done")[0]["finish"] == "stop" and of(events, "token")
    assert "cannot remove" in ok(api, "GET", "/api/models")["paper_cache"]["problem"]


def test_a_trim_that_cannot_remove_a_file_never_fails_the_answer(api, monkeypatch):
    import pathlib
    add_paper(api, "second-paper", "A second paper")
    load(api, "9b")
    ask_paper(api)
    (a,) = slot_files(api)
    monkeypatch.setitem(api.app.CFG, "paper_cache_bytes", a.stat().st_size + 1)   # room for one
    real = pathlib.Path.unlink
    folder = api.models.slot_dir
    monkeypatch.setattr(pathlib.Path, "unlink", lambda self, *x, **k: (_ for _ in ()).throw(OSError(5, "simulated"))
                        if self.parent == folder else real(self, *x, **k))
    events = ask_paper(api, "second-paper")
    assert of(events, "done")[0]["finish"] == "stop" and pc(events)["saved"] is True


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
    assert d["paper_cache"]["enabled"] is True and d["paper_cache"]["cap_bytes"] == 20 * 1000 ** 3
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


# ---- a restored state that the engine did not reuse ---------------------------------------------
def cut_state(f, share):
    """Make the saved file hold only the first `share` of its tokens: it still restores, but covers little."""
    tokens = json.loads(f.read_text())["tokens"]
    f.write_text(json.dumps({"tokens": tokens[:int(len(tokens) * share)]}))
    return len(tokens)


def test_a_restored_state_the_engine_barely_reuses_is_saved_again_after_the_answer(api):
    load(api, "9b")
    ask_paper(api)
    (f,) = slot_files(api)
    full = cut_state(f, 0.1)
    load(api, "27b")
    load(api, "9b")
    info = pc(ask_paper(api))
    assert info["restored"] is True and info["tokens_reused"] < full / 2
    assert "stale" in info["reason"] and info["saved"] is True
    assert len(json.loads(f.read_text())["tokens"]) >= full   # the file covers the whole prompt again
    load(api, "27b")
    load(api, "9b")
    assert pc(ask_paper(api))["used"] is True and pc(ask_paper(api))["saved"] is False


def test_a_restored_state_that_covers_most_of_the_prompt_is_kept_as_it_is(api):
    load(api, "9b")
    ask_paper(api)
    (f,) = slot_files(api)
    cut_state(f, 0.8)
    kept = f.read_text()
    load(api, "27b")
    load(api, "9b")
    info = pc(ask_paper(api))
    assert info["restored"] is True and info["used"] is True and info["saved"] is False
    assert f.read_text() == kept


def unit(tmp_path, cap=10 ** 9, post=None, start=1):
    """A PaperCache with stubs: `post(path, payload)` is the engine; the identity is fixed."""
    state = {"start": start}
    return papercache.PaperCache(tmp_path, cap, lambda: dict(state, model="m"), post or (lambda path, payload: {}))


def test_a_restore_that_turned_out_useless_does_not_become_the_most_recently_used(tmp_path):
    f = unit(tmp_path)._file(unit(tmp_path).key({"model": "m"}, "the fixed prompt"))
    f.write_bytes(b"x" * 10)
    os.utime(f, (1, 1))
    use = unit(tmp_path).before("the fixed prompt", 1000)   # a fresh cache: the slot holds nothing yet
    assert use.info["restored"] is True
    c = unit(tmp_path)
    c.after(use, 3, finished=False)   # reused 3 of 1000 tokens
    assert f.stat().st_mtime_ns == 1_000_000_000
    c.after(use, 900, finished=False)
    assert f.stat().st_mtime > 100   # a restore that helped is a use


def test_the_file_just_written_is_not_the_one_trimmed_even_when_the_others_look_newer(tmp_path):
    c = unit(tmp_path, cap=25)
    others = []
    for i in range(2):
        p = tmp_path / (f"{i}" * 64 + ".bin")
        p.write_bytes(b"x" * 10)
        os.utime(p, (4_000_000_000 + i, 4_000_000_000 + i))   # in the future
        others.append(p)
    use = c.before("p", 10)
    c._post = lambda path, payload: (tmp_path / payload["filename"]).write_bytes(b"y" * 10)
    c.after(use, None, finished=True)
    assert use.info["saved"] is True and c._file(use.key).is_file()
    assert not others[0].exists() and others[1].exists()


def test_a_cap_smaller_than_one_file_removes_that_file_and_leaves_the_others(tmp_path):
    c = unit(tmp_path, cap=15)
    old = tmp_path / ("a" * 64 + ".bin")
    old.write_bytes(b"x" * 10)
    use = c.before("p", 10)
    c._post = lambda path, payload: (tmp_path / payload["filename"]).write_bytes(b"y" * 40)   # alone over the cap
    c.after(use, None, finished=True)
    assert use.info["saved"] is False and "larger than the whole size cap" in use.info["reason"]
    assert old.exists() and not c._file(use.key).exists()


def test_a_cap_of_zero_keeps_nothing_and_does_not_fail(tmp_path):
    c = unit(tmp_path, cap=0)
    use = c.before("p", 10)
    c._post = lambda path, payload: (tmp_path / payload["filename"]).write_bytes(b"y" * 5)
    c.after(use, None, finished=True)
    assert use.info["saved"] is False and list(tmp_path.iterdir()) == []


# ---- construction, folder and file modes -------------------------------------------------------------
def test_two_first_requests_build_one_cache(api, monkeypatch):
    load(api, "9b")
    monkeypatch.setattr(api.app, "_paper_cache", None)
    built, real = [], papercache.PaperCache

    def slow(*a, **k):
        built.append(1)
        time.sleep(0.2)   # a window wide enough that an unguarded second caller is inside it
        return real(*a, **k)
    monkeypatch.setattr(papercache, "PaperCache", slow)
    got, start = [], threading.Barrier(6)

    def first():
        start.wait()
        got.append(api.app.paper_cache())
    threads = [threading.Thread(target=first) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1 and len({id(c) for c in got}) == 1


def test_the_save_folder_is_private_even_when_it_already_existed_and_a_saved_file_is_not_readable_by_others(api):
    api.models.slot_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(api.models.slot_dir, 0o755)   # as an earlier version would have left it
    load(api, "9b")
    assert api.models.slot_dir.stat().st_mode & 0o777 == 0o700
    ask_paper(api)
    (f,) = slot_files(api)
    assert f.stat().st_mode & 0o077 == 0


# ---- forget: the slot was used for something else ---------------------------------------
def test_forget_makes_the_next_question_restore_instead_of_trusting_the_slot(tmp_path):
    calls = []

    def post(path, payload):
        calls.append(path.split("action=")[1])
        if path.endswith("save"):
            (tmp_path / payload["filename"]).write_bytes(b"state")
        return {}

    pc = papercache.PaperCache(tmp_path, 10 ** 9, lambda: {"model": "m", "start": 1}, post)
    use = pc.before("prompt")
    pc.after(use, None, True)
    assert calls == ["save"]
    assert "already holds" in pc.before("prompt").info["reason"] and calls == ["save"]
    pc.forget()
    again = pc.before("prompt")
    assert calls == ["save", "restore"] and again.info["restored"] is True
    # and what follows is not mis-saved: the file exists and the restore was useful, so `after` saves nothing more
    pc.after(again, 100, True)
    assert calls == ["save", "restore"]


# ---- a deleted paper's saved states ----------------------------------------------------------------
def test_deleting_a_paper_removes_its_saved_states_and_only_those(api):
    load(api, "9b")
    ask_paper(api)
    (f,) = slot_files(api)
    note = f.with_suffix(".json")
    assert json.loads(note.read_text()) == {"paper": PAPER_ID} and stat.S_IMODE(note.stat().st_mode) == 0o600
    old, other = (api.models.slot_dir / (c * 64 + ".bin") for c in "ab")
    old.write_bytes(b"from before the note")
    other.write_bytes(b"another paper's")
    other.with_suffix(".json").write_text(json.dumps({"paper": "another"}))
    assert req(api, "DELETE", f"/api/papers/{PAPER_ID}")[0] == 200
    assert slot_files(api) == sorted([old, other]) and not note.exists() and other.with_suffix(".json").exists()
