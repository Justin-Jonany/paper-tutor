"""The embedding server (engine.EmbedServer), the app's search indexes (retrieval.PaperSearch) and how tutor.py wires
them, with the stand-in `llama-server`. No real model is started."""
import json
import os
import signal
import subprocess
import sys
import time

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
    given = start_tutor("--embed-url", fake.url)
    assert search_of(given) == {"meaning": "on", "why": ""}


def test_embed_url_needs_engine():
    r = subprocess.run([sys.executable, str(ROOT / "tutor.py"), "--embed-url", "http://127.0.0.1:1"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "--engine" in r.stderr
