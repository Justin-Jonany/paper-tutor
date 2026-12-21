"""Saved chats across a restart and across kill -9, with the real server as a child process and the fake engine."""
import json
import signal
import time

import pytest

from conftest import FIX, PAPER_ID, make_package
from fake_engine import Turn, say


@pytest.fixture
def data(tmp_path):
    make_package(tmp_path / "library", PAPER_ID, json.loads((FIX / "synth" / "blocks.json").read_text()))
    return tmp_path


def get(t, path):
    s, body = t.get(path)
    assert s == 200, (path, s, body)
    return json.loads(body)


def send(t, method, path, body):
    c, r = t.request(method, path, body)
    try:
        return r.status, json.loads(r.read())
    finally:
        c.close()


def stop(t, sig=signal.SIGTERM):
    t.proc.send_signal(sig)
    t.proc.wait(timeout=10)


def test_chats_and_every_branch_survive_a_restart(start_tutor, engine, data):
    t = start_tutor(data=data)
    assert (data / "chats.db").is_file()   # created at start-up, not at the first request
    s, made = send(t, "POST", "/api/chats", {"paper_id": PAPER_ID, "title": "kept"})
    cid = made["chat"]["id"]
    engine.script(say("A1"), say("A2"), say("A2 edited answer"), say("A2 again"))

    def ask(parent, text=None, **kw):
        status, events = t.chat({"chat_id": cid, "parent_id": parent, **({"message": text} if text else {}), **kw})
        assert status == 200
        return events[0]

    a1 = ask(None, "Q1")["assistant_message"]["id"]
    first = ask(a1, "Q2")
    edited = ask(a1, "Q2 edited")
    again = ask(edited["user_message"]["id"], regenerate=True)
    send(t, "PATCH", f"/api/chats/{cid}", {"switch_to": first["user_message"]["id"]})
    send(t, "POST", f"/api/papers/{PAPER_ID}/highlights", {"page": 1, "rects": [[0, 0, 1, 1]], "text": "t", "note": "n"})
    before = get(t, f"/api/chats/{cid}")
    tree_before = get(t, f"/api/chats/{cid}/tree")
    stop(t)

    t = start_tutor(data=data)
    assert get(t, f"/api/chats/{cid}") == before
    assert get(t, f"/api/chats/{cid}/tree") == tree_before
    assert [m["content"] for m in before["messages"]] == ["Q1", "A1", "Q2", "A2"]
    assert before["messages"][2]["siblings"]["count"] == 2 and len(tree_before["messages"]) == 7
    # the other branches are still switchable after the restart
    after = send(t, "PATCH", f"/api/chats/{cid}", {"switch_to": edited["user_message"]["id"]})[1]
    assert [m["content"] for m in after["messages"]] == ["Q1", "A1", "Q2 edited", "A2 again"]
    assert after["messages"][3]["siblings"]["count"] == 2 and again["assistant_message"]["id"] == after["messages"][3]["id"]
    assert get(t, f"/api/papers/{PAPER_ID}/highlights")["highlights"][0]["note"] == "n"
    assert [c["title"] for c in get(t, "/api/chats")["chats"]] == ["kept"]
    stop(t)


def test_kill_minus_nine_in_the_middle_of_an_answer_keeps_the_partial_answer(start_tutor, engine, data):
    t = start_tutor(data=data)
    cid = send(t, "POST", "/api/chats", {"paper_id": PAPER_ID})[1]["chat"]["id"]
    engine.script(Turn(text=" ".join(f"word{i}" for i in range(60)), delay=0.1))
    c, r = t.request("POST", "/api/chat", {"chat_id": cid, "parent_id": None, "message": "a long answer please"})
    seen = b""
    while b'"type": "token"' not in seen:
        seen += r.read1(4096)
    time.sleep(1.8)   # past the write interval, so the file holds more than the first word
    while seen.count(b'"type": "token"') < 5:
        seen += r.read1(4096)
    stop(t, signal.SIGKILL)
    r.close()
    c.close()
    streamed = "".join(json.loads(l[6:])["text"] for l in seen.decode(errors="replace").split("\n\n")
                       if l.startswith("data: ") and '"type": "token"' in l and l.endswith("}"))

    t2 = start_tutor(data=data)
    got = get(t2, f"/api/chats/{cid}")
    q, a = got["messages"]
    assert (q["status"], q["content"]) == ("complete", "a long answer please")   # saved before generation started
    assert a["status"] == "partial"   # not "generating" for ever, and not "complete"
    assert a["content"].startswith("word0 word1") and a["content"].count("word") >= 2
    assert streamed.startswith(a["content"][:20]) and len(a["content"]) < len(" ".join(f"word{i}" for i in range(60)))
    # the chat is usable straight away: continue from the partial answer
    engine.script(say("Carry on."))
    status, events = t2.chat({"chat_id": cid, "parent_id": a["id"], "message": "continue"})
    assert status == 200 and events[-1]["type"] == "done"
    sent = [m["content"] for m in engine.chat_requests()[-1]["body"]["messages"]][1:]
    assert sent[1] == a["content"]   # the model sees what was written before the kill
    assert [m["status"] for m in get(t2, f"/api/chats/{cid}")["messages"]] == ["complete", "partial", "complete", "complete"]
    stop(t2)


def test_a_damaged_file_at_start_up_is_set_aside_and_reported(start_tutor, data):
    (data / "chats.db").write_bytes(b"\x00garbage" * 1000)
    t = start_tutor(data=data)
    health = get(t, "/api/health")["chats"]
    assert health["ok"] and health["recovered"]["moved_to"].startswith("chats.db.corrupt-")
    assert (data / health["recovered"]["moved_to"]).read_bytes() == b"\x00garbage" * 1000
    assert get(t, "/api/chats") == {"chats": []}
    assert send(t, "POST", "/api/chats", {"paper_id": PAPER_ID})[0] == 201
    stop(t)
