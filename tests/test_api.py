"""tutor.py as a real server process in front of the fake engine."""
import http.client
import json
import threading
import time

import pytest

from conftest import PAPER_ID, ask, ev
from fake_engine import Turn, say


def wait_for(cond, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def tokens(events):
    return "".join(e["text"] for e in ev(events, "token"))


# ---- plain endpoints --------------------------------------------------------
def test_page_and_assets_are_served(tutor_server):
    c, r = tutor_server.request("GET", "/")
    html = r.read().decode()
    assert r.status == 200 and r.getheader("Content-Type").startswith("text/html") and "Paper tutor" in html
    assert r.getheader("Cache-Control") == "no-store"
    c.close()
    c, r = tutor_server.request("GET", "/app.js")
    assert r.status == 200 and r.getheader("Content-Type") == "text/javascript"
    r.read()
    c.close()
    assert tutor_server.get("/vendor/marked.min.js")[0] == 200
    assert tutor_server.get("/nope.html")[0] == 404


def test_papers_endpoint_lists_the_library(tutor_server):
    status, body = tutor_server.get("/api/papers")
    papers = {p["id"]: p for p in json.loads(body)}
    assert status == 200 and set(papers) == {PAPER_ID}
    p = papers[PAPER_ID]
    assert p["state"] == "ready" and p["title"] == "Quadrat: Estimating Mussel Density With Few Plots"
    assert p["pages"] == 4 and p["low_quality"] is False and p["flagged_pages"] == 0 and p["error"] is None
    assert p["source"] == "upload" and p["added"] and "progress" in p
    files = {f["name"]: f["status"] for f in p["files"]}
    assert files["system.md"] == "ok" and files["profile.md"] == "missing" and files["main/map.md"] == "ok"


def test_health_reports_the_engine(tutor_server, engine):
    engine.n_ctx = 12345
    status, body = tutor_server.get("/api/health")
    got = json.loads(body)
    assert got.pop("chats") == {"ok": True, "error": None, "recovered": None}   # the saved-chat store is reported too
    assert got == {"engine": "ok", "url": engine.url, "ctx": 12345, "model": "fake-model-q4",
                   "temperature": 0.2, "max_gen": 2048, "max_tool_calls": 4, "tool_cap": 2500}
    engine.health_status = 503
    assert json.loads(tutor_server.get("/api/health")[1])["engine"] == "down"


def test_health_when_the_engine_is_down(tutor_server, engine):
    engine.stop()
    status, body = tutor_server.get("/api/health")
    assert status == 200 and json.loads(body)["engine"] == "down" and "not reachable" in json.loads(body)["error"]
    # the app's own settings do not depend on the engine
    assert {k: json.loads(body)[k] for k in ("temperature", "max_gen", "max_tool_calls", "tool_cap")} == \
        {"temperature": 0.2, "max_gen": 2048, "max_tool_calls": 4, "tool_cap": 2500}


# ---- a normal chat ----------------------------------------------------------
def test_chat_streams_context_tokens_and_done(tutor_server, engine):
    engine.script(say("Quadrat reaches 2.7% error.", chunk_words=2))
    status, events = tutor_server.chat(ask("How accurate is it?"))
    assert status == 200
    assert [e["type"] for e in events][0] == "context" and events[-1]["type"] == "done"
    assert tokens(events) == "Quadrat reaches 2.7% error."
    assert len(ev(events, "token")) == 2   # arrived in pieces, not one blob
    done = events[-1]
    assert done["finish"] == "stop" and done["unverified"] == []   # 2.7% is in the loaded notes
    assert done["prompt_tokens"] and done["completion_tokens"] and done["truncated"] is False


def test_unverified_numbers_come_back_in_done(tutor_server, engine):
    engine.script(say("Error is 2.7% but memory is 77 KB."))
    done = tutor_server.chat(ask("numbers?"))[1][-1]
    assert done["unverified"] == ["77"]   # 2.7% is in the loaded notes; 77 is nowhere


def test_answer_cut_by_the_length_limit_is_flagged(tutor_server, engine):
    engine.script(say("A long answer that", finish="length"))
    assert tutor_server.chat(ask("x"))[1][-1]["truncated"] is True


def test_the_page_can_send_earlier_tool_results_as_extra_sources(tutor_server, engine):
    engine.script(say("The 31.5 comes from before."))
    done = tutor_server.chat({**ask("x"), "extra_sources": ["a table said 31.5", 7, None]})[1][-1]
    assert done["unverified"] == []


def test_extra_sources_keep_the_last_30(tutor_server, engine):
    extra = ["early note 111.5", "second note 333.5"] + [f"filler {i}" for i in range(28)] + ["late note 222.5"]
    engine.script(say("Numbers 111.5, 333.5 and 222.5."))
    done = tutor_server.chat({**ask("x"), "extra_sources": extra})[1][-1]
    assert done["unverified"] == ["111.5"]   # 31 sent, 30 kept: only the oldest fell off


# ---- bad requests -----------------------------------------------------------
@pytest.mark.parametrize("raw", [b"{not json", b"", b"\xff\xfe", b"{'a': 1}"])
def test_bad_json_is_a_400_and_never_reaches_the_engine(tutor_server, engine, raw):
    status, body = tutor_server.chat(raw=raw)
    assert status == 400 and body == {"error": "bad json"}
    assert engine.chat_requests() == []


@pytest.mark.parametrize("payload, message", [
    ([], "bad request"),
    ("hello", "bad request"),
    ({"paper": PAPER_ID}, "bad request"),
    ({"paper": PAPER_ID, "messages": "hi"}, "bad request"),
    ({"messages": [{"role": "user", "content": "x"}]}, "bad request"),
    ({"paper": 5, "messages": [{"role": "user", "content": "x"}]}, "bad request"),
    ({"paper": PAPER_ID, "messages": [{"role": "user", "content": 5}]}, "every message needs a text"),
    ({"paper": PAPER_ID, "messages": [None]}, "every message needs a text"),
    ({"paper": "nope", "messages": [{"role": "user", "content": "x"}]}, "unknown paper"),
    ({"paper": "main", "messages": [{"role": "user", "content": "x"}]}, "unknown paper"),   # the old key is gone
    ({"paper": "../tutor", "messages": [{"role": "user", "content": "x"}]}, "unknown paper"),
    ({"paper": PAPER_ID, "messages": []}, "last message must be from the user"),
    ({"paper": PAPER_ID, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]},
     "last message must be from the user"),
])
def test_bad_chat_payloads_are_reported_as_an_error_event(tutor_server, engine, payload, message):
    status, events = tutor_server.chat(payload)
    assert status == 200 and events[-1]["type"] == "error" and message in events[-1]["message"]
    assert engine.chat_requests() == []
    assert tutor_server.chat(ask("still alive?"))[1][-1]["type"] == "done"   # and the server carries on


def test_unknown_post_path_is_404(tutor_server):
    c, r = tutor_server.request("POST", "/api/other", {"x": 1})
    assert r.status == 404
    r.read()
    c.close()


# ---- Host and Origin --------------------------------------------------------
@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "evil.example:8765", "[::1]", ""])
def test_a_foreign_host_header_is_refused(tutor_server, engine, host):
    assert tutor_server.get("/api/papers", headers={"Host": host})[0] == 403
    assert tutor_server.get("/", headers={"Host": host})[0] == 403
    status, _ = tutor_server.chat(ask("x"), headers={"Host": host})
    assert status == 404   # today's value (do_POST checks the host and the path together); 403 would say more, so a change should be noticed
    assert engine.chat_requests() == []


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "localhost:1", "127.0.0.1:9999"])
def test_local_host_headers_are_accepted(tutor_server, host):
    assert tutor_server.get("/api/papers", headers={"Host": host})[0] == 200


@pytest.mark.parametrize("origin", ["http://evil.example", "https://127.0.0.1.evil.example", "null", "file://"])
def test_a_foreign_origin_cannot_post_a_chat(tutor_server, engine, origin):
    status, body = tutor_server.chat(ask("x"), headers={"Origin": origin})
    assert status == 403 and body == {"error": "bad origin"}
    assert engine.chat_requests() == []


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_the_servers_own_origin_may_post_a_chat(tutor_server, host):
    origin = f"http://{host}:{tutor_server.port}"
    assert tutor_server.chat(ask("x"), headers={"Origin": origin})[1][-1]["type"] == "done"


@pytest.mark.parametrize("origin", ["http://localhost:8765", "http://127.0.0.1:3000", "http://localhost", "http://127.0.0.1"])
def test_another_local_origin_cannot_post_a_chat(tutor_server, engine, origin):
    # a page served by another program on this machine is as foreign as any website (8765 is not this test server's port)
    assert tutor_server.port != 8765
    status, body = tutor_server.chat(ask("x"), headers={"Origin": origin})
    assert status == 403 and body == {"error": "bad origin"}
    assert engine.chat_requests() == []


# ---- path traversal ---------------------------------------------------------
@pytest.mark.parametrize("path", [
    "/../tutor.py", "/web/../tutor.py", "/%2e%2e/tutor.py", "/..%2ftutor.py", "/vendor/../../tutor.py",
    "//tutor.py", "/..\\tutor.py", "/../../../../../../etc/passwd", "/vendor", "/vendor/",
    "/app.js/../../tutor.py", "/%00", "/./../tutor.py"])
def test_paths_outside_web_are_404(tutor_server, path):
    c = http.client.HTTPConnection("127.0.0.1", tutor_server.port, timeout=10)
    c.putrequest("GET", path, skip_accept_encoding=True)   # http.client sends the path as given, with no normalizing
    c.endheaders()
    r = c.getresponse()
    body = r.read()
    c.close()
    assert r.status == 404, path
    assert b"def main" not in body and b"root:" not in body


# ---- engine trouble ---------------------------------------------------------
def test_engine_down_is_an_error_event_and_the_server_recovers(tutor_server, engine):
    engine.stop()
    status, events = tutor_server.chat(ask("anyone there?"))
    assert status == 200 and events[-1]["type"] == "error" and "not reachable" in events[-1]["message"]
    engine.start()
    engine.script(say("back again"))
    assert tokens(tutor_server.chat(ask("and now?"))[1]) == "back again"   # the lock was released


def test_engine_error_status_is_an_error_event(tutor_server, engine):
    engine.script(Turn(status=500, body="model crashed"))
    events = tutor_server.chat(ask("x"))[1]
    assert events[-1]["type"] == "error" and "HTTP 500" in events[-1]["message"] and "model crashed" in events[-1]["message"]


def test_engine_still_loading_is_an_error_event(tutor_server, engine):
    engine.script(Turn(status=503, body="loading model"))
    assert "HTTP 503" in tutor_server.chat(ask("x"))[1][-1]["message"]


def test_engine_cut_off_inside_an_event_is_an_error_event(tutor_server, engine):
    engine.script(say("The answer starts here and then " * 5, die_after=6, die_mode="torn"))
    events = tutor_server.chat(ask("x"))[1]
    assert tokens(events).startswith("The answer starts")
    assert events[-1]["type"] == "error" and not ev(events, "done")


@pytest.mark.xfail(strict=True, reason="When the engine closes the stream without [DONE] or a finish reason, "
                   "stream_completion treats the cut-off text as a complete answer and sends 'done' with no warning.")
def test_engine_closing_mid_answer_is_not_a_finished_answer(tutor_server, engine):
    engine.script(say("The answer starts here and then " * 5, die_after=6, die_mode="eof"))
    events = tutor_server.chat(ask("x"))[1]
    assert tokens(events).startswith("The answer starts")
    assert ev(events, "error") or (ev(events, "done") and ev(events, "done")[0]["truncated"])


def test_server_survives_garbage_from_the_engine(tutor_server, engine):
    engine.script(Turn(raw=b"data: {this is not json\n\n"))
    events = tutor_server.chat(ask("x"))[1]
    assert events[-1]["type"] == "error"
    assert tutor_server.chat(ask("again"))[1][-1]["type"] == "done"


# ---- clients ----------------------------------------------------------------
def read_event(resp):
    """Read one SSE event off a live response."""
    buf = b""
    while not buf.endswith(b"\n\n"):
        chunk = resp.read(1)
        if not chunk:
            raise EOFError(buf)
        buf += chunk
    return json.loads(buf[6:])


def test_tokens_stream_before_the_answer_is_finished(tutor_server, engine):
    gate = threading.Event()
    engine.script(say("one two three four five", pause_after=2, gate=gate))
    c, r = tutor_server.request("POST", "/api/chat", ask("stream please"))
    try:
        assert read_event(r)["type"] == "context"
        assert read_event(r) == {"type": "token", "text": "one"}   # while the engine is still holding the rest
        assert not gate.is_set()
    finally:
        gate.set()
    rest = []
    while True:
        e = read_event(r)
        rest.append(e)
        if e["type"] == "done":
            break
    c.close()
    assert "".join(e["text"] for e in rest if e["type"] == "token") == " two three four five"


def test_client_disconnect_stops_the_engine_and_frees_the_server(tutor_server, engine):
    gate = threading.Event()
    engine.script(say("word " * 3000, pause_after=2, gate=gate, delay=0.002))
    c, r = tutor_server.request("POST", "/api/chat", ask("a long answer"))
    assert read_event(r)["type"] == "context" and read_event(r)["type"] == "token"
    r.close()   # the user pressed Stop or closed the tab; the response owns the socket, so closing c alone is not enough
    c.close()
    gate.set()
    assert wait_for(lambda: engine.disconnects >= 1), "tutor kept the engine generating after the client left"
    engine.script(say("fresh answer"))
    assert tokens(tutor_server.chat(ask("next"))[1]) == "fresh answer"   # busy lock released, no 409


def test_a_question_uses_the_engines_slot_0(tutor_server, engine):
    """The other slots are the table readings'; the paper stays in the chat's."""
    tutor_server.chat(ask("a question"))
    assert engine.chat_requests()[-1]["body"]["id_slot"] == 0


def reply_by_question(body):
    last = body["messages"][-1]["content"]
    return Turn(text=("ALPHA " * 6 if "first tab" in last else "BETA " * 6), delay=0.05)


def test_two_tabs_at_once_are_served_in_turn_without_mixing(tutor_server, engine):
    engine.script(reply_by_question, reply_by_question)
    results = {}

    def go(name, question):
        results[name] = tutor_server.chat(ask(question))

    a = threading.Thread(target=go, args=("a", "first tab question"))
    b = threading.Thread(target=go, args=("b", "second tab question"))
    a.start()
    time.sleep(0.1)
    b.start()
    a.join(30)
    b.join(30)
    assert results["a"][0] == results["b"][0] == 200
    assert tokens(results["a"][1]).split() == ["ALPHA"] * 6
    assert tokens(results["b"][1]).split() == ["BETA"] * 6
    assert results["a"][1][-1]["type"] == results["b"][1][-1]["type"] == "done"
    # One at a time: the second request reached the engine only after the first had been fully answered.
    assert len(engine.chat_requests()) == 2


def test_a_second_tab_gets_a_409_if_the_first_stays_busy(start_tutor, engine):
    srv = start_tutor()   # its own server, so a held lock cannot leak into other tests
    gate = threading.Event()
    engine.script(say("slow", pause_after=0, gate=gate))
    first = threading.Thread(target=lambda: srv.chat(ask("first")), daemon=True)
    first.start()
    assert wait_for(lambda: engine.chat_requests())
    try:
        status, body = srv.chat(ask("second"))   # waits for the lock for 15 seconds, then gives up
        assert status == 409 and body == {"error": "another question is still running"}
    finally:
        gate.set()
        first.join(30)
    assert srv.chat(ask("third"))[1][-1]["type"] == "done"


# ---- sampling fields over HTTP ----------------------------------------------
def test_chat_passes_temperature_and_seed_and_reports_totals(tutor_server, engine):
    engine.script(say("fine"))
    events = tutor_server.chat({**ask("x"), "temperature": 0.7, "seed": 42})[1]
    body = engine.chat_requests()[0]["body"]
    assert body["temperature"] == 0.7 and body["seed"] == 42
    done = events[-1]
    assert done["type"] == "done" and done["engine_calls"] == 1 and done["cap_hit"] is False
    assert done["prompt_tokens_total"] == done["prompt_tokens"] and done["completion_tokens_total"] == done["completion_tokens"]


def test_chat_with_a_bad_seed_is_an_error_event_and_the_server_carries_on(tutor_server, engine):
    events = tutor_server.chat({**ask("x"), "seed": "abc"})[1]
    assert events[-1]["type"] == "error" and "seed" in events[-1]["message"]
    assert tutor_server.chat(ask("again"))[1][-1]["type"] == "done"
