"""The embedding server (engine.EmbedServer), the app's search indexes (retrieval.PaperSearch) and how tutor.py wires
them, with the stand-in `llama-server`. No real model is started."""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

import engine
import library
import retrieval
from conftest import FIX, PAPER_ID, ROOT, make_package
from fake_engine import FakeEngine
from standin import StandIn, alive, tiny_gguf, wait_for
from test_models import F9, make, models_of, ok_get, rig, app_proc   # noqa: F401  (fixtures)

EMBED = engine.EMBED_FILE
VECTORS = f"vectors-{EMBED}"


@pytest.fixture
def server(rig, tmp_path):
    """A factory for embedding servers on the rig's stand-in; each is stopped at the end."""
    made = []

    def build(present=True, **kw):
        if present:
            tiny_gguf(rig.models / EMBED)
        s = engine.EmbedServer(rig.models / EMBED, tmp_path / "logs", binary=str(rig.bin / "llama-server"), poll=0.05,
                               **kw)
        made.append(s)
        return s
    yield build
    for s in made:
        s.shutdown()


def on(s):
    assert wait_for(lambda: s.status()["meaning"] == "on"), s.status()
    return s


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / "library"
    make_package(root, PAPER_ID, json.loads((FIX / "synth" / "blocks.json").read_text()))
    return library.Library(root)


@pytest.fixture
def search(lib):
    made = []

    def build(server, **kw):
        s = retrieval.PaperSearch(lambda: lib, server, **kw)
        made.append(s)
        return s
    yield build
    for s in made:
        s.stop()


@pytest.fixture
def fake():
    e = FakeEngine()
    e.start()
    yield e
    e.stop()


# ---- the server ----------------------------------------------------------------
def test_the_server_starts_on_its_own_port_on_the_cpu_and_stops_with_its_child(rig, server):
    s = server()
    assert s.memory() == 0
    s.start()
    assert s.status()["meaning"] in ("starting", "on") and s.memory() == engine.EMBED_MEMORY
    on(s)
    a = rig.args(EMBED)
    assert a[:2] == ["-m", str(rig.models / EMBED)] and a[a.index("--host") + 1] == "127.0.0.1"
    assert "--embedding" in a and a[a.index("-ngl") + 1] == "0" and a[a.index("--device") + 1] == "none"
    assert s.url() == f"http://127.0.0.1:{a[a.index('--port') + 1]}"
    pid = rig.pid(EMBED)
    s.shutdown()
    assert not alive(pid) and s.url() is None and s.status()["meaning"] == "off"


@pytest.mark.parametrize("how, why", [("missing", "missing"), ("exit", "exit code 3")])
def test_a_server_that_cannot_run_is_off_with_why_and_says_so_once(rig, server, capsys, how, why):
    if how == "exit":
        rig.mode(EMBED, "exit")
    s = server(present=how != "missing")
    s.start()
    assert wait_for(lambda: s.status()["meaning"] == "off")
    assert why in s.status()["why"] and s.url() is None and s.memory() == 0
    s.status()
    assert capsys.readouterr().err.count("search by meaning is off") == 1


def test_a_server_that_stops_by_itself_is_noticed(rig, server):
    s = server()
    s.start()
    on(s)
    os.kill(rig.pid(EMBED), signal.SIGKILL)   # the child this test's server started
    assert wait_for(lambda: s.status()["meaning"] == "off") and "stopped by itself" in s.status()["why"]


def test_the_server_counts_in_every_chat_models_memory_check(make):
    plain, beside = make(), make(beside=lambda: engine.EMBED_MEMORY)
    for a, b in zip(plain.describe()["models"], beside.describe()["models"]):
        assert b["memory"]["need"] - a["memory"]["need"] == engine.EMBED_MEMORY
    tight = make(beside=lambda: engine.EMBED_MEMORY, memory=lambda: 6 * engine.GB)
    assert "search by meaning" in tight.describe()["models"][0]["memory"]["message"]


# ---- the indexes ---------------------------------------------------------------
def test_words_at_once_then_meaning_from_vectors_kept_with_the_paper(lib, search, fake):
    s = search(engine.ExternalEmbed(fake.url))
    first = s.for_paper(PAPER_ID)
    assert first.vectors is None and first.passages
    assert not [r for r in fake.requests if r["path"] == "/v1/embeddings"], "the paper was embedded while asked for"
    s.start()
    cache = lib.root / PAPER_ID / VECTORS
    assert wait_for(cache.is_file)
    asked = [r for r in fake.requests if r["path"] == "/v1/embeddings"]
    assert max(len(r["body"]["input"]) for r in asked) <= retrieval.BACKGROUND_BATCH
    ready = s.for_paper(PAPER_ID)
    assert len(ready.vectors) == len(ready.passages)
    assert ready.search([["kiln"]], 4) and not ready.problem
    lib.remove(PAPER_ID)
    assert not cache.exists() and s.for_paper(PAPER_ID) is None


def test_no_vectors_are_made_while_held_and_a_new_parse_makes_them_again(lib, search, fake, monkeypatch):
    monkeypatch.setattr(retrieval, "LOOK_EVERY", 0.05)
    held = [True]
    s = search(engine.ExternalEmbed(fake.url), hold=lambda: held[0])
    s.start()
    cache = lib.root / PAPER_ID / VECTORS
    time.sleep(0.4)
    assert not cache.exists()
    held[0] = False
    assert wait_for(cache.is_file)
    before = cache.read_bytes()
    path = lib.root / PAPER_ID / "blocks.json"
    data = json.loads(path.read_text())
    next(b for b in data["blocks"] if b["type"] == "paragraph" and b["zone"] == "body")["text"] += " A new sentence."
    path.write_text(json.dumps(data))
    assert wait_for(lambda: cache.read_bytes() != before)


def test_without_a_server_search_is_by_words(search):
    s = search(engine.ExternalEmbed())
    s.start()
    index = s.for_paper(PAPER_ID)
    assert index.vectors is None and not index.problem


def test_a_question_waits_no_longer_than_the_query_timeout_for_a_hung_server(lib, search, fake):
    s = search(engine.ExternalEmbed(fake.url))
    s.start()
    assert wait_for((lib.root / PAPER_ID / VECTORS).is_file)
    index = s.for_paper(PAPER_ID)
    index.embed.query_timeout = 0.3
    fake.embed_delay = 3
    t = time.monotonic()
    index.search([["kiln"]], 4)
    assert time.monotonic() - t < 2 and index.problem


# ---- the app -------------------------------------------------------------------
def search_of(t):
    return models_of(t)["search"]


def test_the_app_runs_the_server_makes_the_vectors_and_stops_it_on_exit(app_proc, rig, tmp_path):
    tiny_gguf(rig.models / EMBED)
    t, _ = app_proc()
    assert wait_for(lambda: search_of(t) == {"meaning": "on", "why": ""}), search_of(t)
    pid = rig.pid(EMBED)
    assert wait_for((tmp_path / "appdata" / "library" / PAPER_ID / VECTORS).is_file)
    assert (tmp_path / "logs" / "llama-search.log").is_file()
    t.proc.terminate()
    t.proc.wait(timeout=30)
    assert wait_for(lambda: not alive(pid), 10), "the app left its embedding server running"


@pytest.mark.parametrize("extra, present, why", [((), False, "missing"),
                                                 (("--meaning-search", "off"), True, "turned off")])
def test_the_app_without_search_by_meaning_starts_no_second_server(app_proc, rig, extra, present, why):
    if present:
        tiny_gguf(rig.models / EMBED)
    t, _ = app_proc("9b", *extra)
    assert search_of(t)["meaning"] == "off" and why in search_of(t)["why"]
    assert wait_for(lambda: models_of(t)["loaded"] == "9b") and rig.pid(EMBED) is None


def test_with_an_engine_the_embedding_server_is_the_one_given_or_none(start_tutor, fake):
    plain = start_tutor()
    assert search_of(plain)["meaning"] == "off"
    given = start_tutor("--embed-url", fake.url, "--embed-model", "other-model.gguf")
    assert search_of(given) == {"meaning": "on", "why": ""}


@pytest.mark.parametrize("args, why", [
    (("--embed-url", "http://127.0.0.1:1", "--embed-model", "m.gguf"), "--engine"),
    (("--engine", "http://127.0.0.1:1", "--embed-url", "http://127.0.0.1:1"), "--embed-model"),
    (("--engine", "http://127.0.0.1:1", "--embed-model", "m.gguf"), "--embed-url")])
def test_embed_url_needs_an_engine_and_the_name_of_its_model(args, why):
    r = subprocess.run([sys.executable, str(ROOT / "tutor.py"), *args], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and why in r.stderr


# ---- the background thread and what goes wrong --------------------------------------
OTHER = "zz-other"


def add_paper(lib, pid=OTHER, data=None):
    make_package(lib.root, pid, data or json.loads((FIX / "synth" / "blocks.json").read_text()))
    return lib.root / pid / VECTORS


def texts(data):
    return [b for b in data["blocks"] if b.get("type") == "paragraph" and b.get("zone") == "body"]


def embeddings(fake):
    return [r["body"]["input"] for r in fake.requests if r["path"] == "/v1/embeddings"]


def test_a_paper_with_no_searchable_text_does_not_keep_the_thread_busy(lib, search, fake, monkeypatch):
    empty = json.loads((FIX / "synth" / "blocks.json").read_text())
    empty["blocks"] = []
    add_paper(lib, "aa-empty", empty)
    s = search(engine.ExternalEmbed(fake.url), first=lambda: "aa-empty")
    looks, real = [], s._next
    monkeypatch.setattr(s, "_next", lambda: looks.append(1) or real())
    assert not s.for_paper("aa-empty").passages
    s.start()
    assert wait_for((lib.root / PAPER_ID / VECTORS).is_file)
    time.sleep(0.5)
    assert len(looks) < 10


@pytest.mark.parametrize("how", ["damaged", "deleted"])
def test_one_paper_that_cannot_be_embedded_does_not_hold_up_the_others(lib, search, fake, monkeypatch, how):
    cache = add_paper(lib)
    if how == "damaged":
        path = lib.root / PAPER_ID / "blocks.json"
        data = json.loads(path.read_text())
        data["blocks"].insert(0, "not a block")
        path.write_text(json.dumps(data))
    s = search(engine.ExternalEmbed(fake.url), first=lambda: PAPER_ID)
    if how == "deleted":
        real = s._source
        monkeypatch.setattr(s, "_source", lambda pid: None if pid == PAPER_ID else real(pid))
        real_next = s._next
        chosen = []   # the deleted paper is chosen once, then gone from the list
        monkeypatch.setattr(s, "_next", lambda: real_next() if not chosen.append(1) and len(chosen) == 1
                            else (OTHER, "seen") if not cache.is_file() else None)
    s.start()
    assert wait_for(cache.is_file, 5)


def test_vectors_that_no_longer_fit_are_made_again_when_asked_for(lib, search, fake, monkeypatch):
    monkeypatch.setattr(retrieval, "LOOK_EVERY", 0.05)
    s = search(engine.ExternalEmbed(fake.url))
    s.start()
    cache = lib.root / PAPER_ID / VECTORS
    assert wait_for(cache.is_file)
    whole = cache.read_bytes()
    cache.write_bytes(whole[:len(whole) // 2])
    assert s.for_paper(PAPER_ID).vectors is None
    assert wait_for(lambda: cache.read_bytes() == whole, 5)


def test_vectors_that_cannot_be_written_are_not_made_again_every_minute(lib, search, fake, monkeypatch):
    monkeypatch.setattr(retrieval, "LOOK_EVERY", 0.05)
    monkeypatch.setattr(retrieval, "RETRY_AFTER", 0.1)
    (lib.root / PAPER_ID / (VECTORS + ".tmp")).mkdir()   # in the way of the write
    s = search(engine.ExternalEmbed(fake.url))
    s.start()
    assert wait_for(lambda: embeddings(fake))
    time.sleep(0.3)
    made = len(embeddings(fake))
    time.sleep(0.6)
    assert len(embeddings(fake)) == made


def test_a_query_is_cut_at_once_sent_once_and_rests_after_a_timeout(fake):
    embed = retrieval.Embedder(fake.url, "m", query_timeout=0.2)
    embed(["x " * 4000], "query")
    assert [len(t) for t in embeddings(fake)[0]] == [retrieval.RETRY_CHARS]
    fake.embed_delay = 1
    with pytest.raises(OSError):
        embed(["a"], "query")
    asked, t = len(embeddings(fake)), time.monotonic()
    with pytest.raises(OSError):
        embed(["a"], "query")
    assert time.monotonic() - t < 0.1 and len(embeddings(fake)) == asked
    embed.resting_until = 0   # the rest is over
    fake.embed_delay = 0
    assert embed(["a"], "query")


def test_the_rest_holds_for_the_next_question_too(search, fake):
    s = search(engine.ExternalEmbed(fake.url))
    assert s.for_paper(PAPER_ID).embed is s.for_paper(PAPER_ID).embed


def test_a_refused_query_is_not_sent_again(fake, monkeypatch):
    sent = []

    def refuse(self, texts, kind, cut):
        sent.append(cut)
        raise urllib.error.HTTPError(fake.url, 400, "too long", {}, None)
    monkeypatch.setattr(retrieval.Embedder, "_post", refuse)
    with pytest.raises(OSError):
        retrieval.Embedder(fake.url, "m")(["a", "b"], "query")
    assert sent == [retrieval.RETRY_CHARS]


def test_a_paper_is_removed_whole_while_its_folder_is_being_written_to(lib, monkeypatch):
    pkg, real = lib.root / PAPER_ID, library.shutil.rmtree

    def rmtree(path, *a, **kw):
        if Path(path) == pkg:   # emptying the folder writers still know: a write lands before it can be removed
            raise OSError("Directory not empty")
        return real(path, *a, **kw)
    monkeypatch.setattr(library.shutil, "rmtree", rmtree)
    lib.remove(PAPER_ID)
    assert not pkg.exists() and lib.get(PAPER_ID) is None and not list((lib.root / library.REPARSE).iterdir())


def test_another_program_on_the_port_is_not_taken_for_the_server(rig, server, fake, monkeypatch):
    ports = [fake.port]
    real = engine.free_port
    monkeypatch.setattr(engine, "free_port", lambda host="127.0.0.1": ports.pop() if ports else real(host))
    s = server()
    s.start()
    on(s)
    assert s.url() != fake.url


@pytest.mark.parametrize("second", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_second_signal_does_not_cut_the_clean_up_short(app_proc, rig, second):
    tiny_gguf(rig.models / EMBED)
    rig.mode(F9, "deaf")   # the chat model's program is slow to stop
    t, _ = app_proc()
    assert wait_for(lambda: search_of(t)["meaning"] == "on" and models_of(t)["loaded"] == "9b")
    chat, embed = rig.pid(F9), rig.pid(EMBED)
    t.proc.terminate()
    assert wait_for(lambda: (rig.ctl / f"{F9}.term").exists())
    t.proc.send_signal(second)
    t.proc.wait(timeout=40)
    assert wait_for(lambda: not alive(chat) and not alive(embed), 5)


def test_a_closed_terminal_stops_both_servers(app_proc, rig):
    tiny_gguf(rig.models / EMBED)
    t, _ = app_proc()
    assert wait_for(lambda: search_of(t)["meaning"] == "on" and models_of(t)["loaded"] == "9b")
    chat, embed = rig.pid(F9), rig.pid(EMBED)
    t.proc.send_signal(signal.SIGHUP)
    t.proc.wait(timeout=40)
    assert wait_for(lambda: not alive(chat) and not alive(embed), 5)
