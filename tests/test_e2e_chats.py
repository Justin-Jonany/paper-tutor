"""Saved chats in the real page: they survive a reload, a restart and kill -9; switching never mixes answers up;
rename, delete, search, many chats and a very long one; changing paper; branches; text from anywhere stays text."""
import json
import os
import signal
import threading
import time

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeout, expect

import chats
from conftest import FIX, PAPER_ID, make_package
from fake_engine import Turn, say

pytestmark = pytest.mark.e2e


@pytest.fixture
def data(tmp_path):
    make_package(tmp_path / "library", PAPER_ID, json.loads((FIX / "synth" / "blocks.json").read_text()), title="Kiln paper")
    return tmp_path


@pytest.fixture
def srv(start_tutor, data):
    return start_tutor(data=data)


def jget(t, path):
    s, body = t.get(path)
    assert s == 200, (path, s, body)
    return json.loads(body)


def jsend(t, method, path, body=None):
    c, r = t.request(method, path, body)
    try:
        return r.status, json.loads(r.read() or b"{}")
    finally:
        c.close()


def make_chat(t, title=None):
    status, body = jsend(t, "POST", "/api/chats", {"paper_id": PAPER_ID, **({"title": title} if title else {})})
    assert status == 201
    return body["chat"]["id"]


def say_in(t, cid, parent, text):
    """One question through the saved form of /api/chat; returns (user message id, answer id)."""
    status, events = t.chat({"chat_id": cid, "parent_id": parent, "message": text})
    assert status == 200 and events[-1]["type"] == "done", events[-1]
    return events[0]["user_message"]["id"], events[0]["assistant_message"]["id"]


def stop_server(t, sig=signal.SIGTERM):
    t.proc.send_signal(sig)
    t.proc.wait(timeout=10)


def ask(page, text):
    page.fill("#q", text)
    page.press("#q", "Enter")


def open_page(page, srv):
    page.goto(srv.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#engine")).to_contain_text("ok, context")


def chats_tab(page):
    page.click("#stab-chats")
    expect(page.locator("#pane-chats")).to_be_visible()


def pick_paper(page, title):
    page.click("#stab-lib")
    page.locator(".paper", has_text=title).locator(".open").click()


def item(page, title):
    return page.locator("#cl-list li.chat", has_text=title)


# ---- U5: a conversation comes back -------------------------------------------------------------
def test_a_chat_is_created_on_the_first_question_and_survives_a_reload(page, srv, engine, watched):
    engine.script(say("Because of **scaling**."))
    open_page(page, srv)
    assert jget(srv, "/api/chats")["chats"] == []   # nothing is saved until a question is asked
    chats_tab(page)
    expect(page.locator("#cl-note")).to_contain_text("No chats")
    ask(page, "Why a scaled sum?")
    expect(page.locator(".msg.bot strong")).to_have_text("scaling")
    expect(item(page, "Why a scaled sum?")).to_have_count(1)   # titled by its first question
    assert len(jget(srv, "/api/chats")["chats"]) == 1
    page.reload()
    expect(page.locator(".msg.user")).to_have_text("Why a scaled sum?")
    expect(page.locator(".msg.bot strong")).to_have_text("scaling")
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []


def test_a_chat_comes_back_after_the_server_restarts(page, start_tutor, srv, data, engine, watched):
    engine.script(say("First answer."), say("Second answer."))
    open_page(page, srv)
    ask(page, "one")
    expect(page.locator(".msg.bot")).to_have_text("First answer.")
    ask(page, "two")
    expect(page.locator(".msg.bot")).to_have_count(2)
    expect(page.locator("#send")).to_be_enabled()
    stop_server(srv)
    again = start_tutor(data=data)
    open_page(page, again)
    expect(page.locator(".msg.user")).to_have_text(["one", "two"])
    expect(page.locator(".msg.bot")).to_have_text(["First answer.", "Second answer."])
    engine.script(say("Third answer."))
    ask(page, "three")   # and the chat carries on
    expect(page.locator(".msg.bot").nth(2)).to_have_text("Third answer.")
    assert [m["content"] for m in jget(again, f"/api/chats/{jget(again, '/api/chats')['chats'][0]['id']}")["messages"]][-1] == "Third answer."


def test_a_server_killed_in_the_middle_of_an_answer_leaves_a_partial_answer_marked_as_such(page, start_tutor, srv, data, engine, watched):
    words = [f"word{i}" for i in range(80)]
    engine.script(Turn(text=" ".join(words), delay=0.1))
    open_page(page, srv)
    ask(page, "write a long answer")
    expect(page.locator(".msg.bot")).to_contain_text("word3")
    cid = jget(srv, "/api/chats")["chats"][0]["id"]
    deadline = time.monotonic() + 20   # the file is written to about once a second: wait until it holds some words
    while time.monotonic() < deadline and jget(srv, f"/api/chats/{cid}")["messages"][-1]["content"].count("word") < 4:
        time.sleep(0.2)
    os.kill(srv.proc.pid, signal.SIGKILL)
    srv.proc.wait(timeout=10)
    again = start_tutor(data=data)
    page.goto(again.base)
    expect(page.locator(".msg.user")).to_have_text("write a long answer")
    expect(page.locator(".msg.bot")).to_contain_text("word0 word1")
    expect(page.locator(".mrow.bot .badge.warn")).to_contain_text("Stopped early")
    assert "word79" not in page.locator(".msg.bot").inner_text()
    expect(page.locator("#send")).to_be_enabled()   # the chat is usable straight away
    engine.script(say("Carry on."))
    ask(page, "continue")
    expect(page.locator(".msg.bot").nth(1)).to_have_text("Carry on.")


def test_an_answer_that_ended_in_an_error_is_marked_and_stays_after_a_reload(page, srv, engine, watched):
    engine.script(Turn(status=500, body="model crashed"))
    open_page(page, srv)
    ask(page, "hello")
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    # The mark shows before the answer's stream, the PDF and the chat list have finished. A reload
    # cancels whatever is still in flight and the browser reports that as a failed request, which
    # `watched` would count as a page error.
    expect(page.locator("#send")).to_be_enabled()
    page.wait_for_load_state("networkidle")
    page.reload()
    expect(page.locator(".msg.user")).to_have_text("hello")
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    assert watched == []


def test_a_stopped_answer_is_kept_as_a_partial_one(page, srv, engine, watched):
    engine.script(Turn(text=" ".join(f"w{i}" for i in range(60)), delay=0.1))
    open_page(page, srv)
    ask(page, "slow")
    expect(page.locator(".msg.bot")).to_contain_text("w2")
    page.click("#stop")
    expect(page.locator(".mrow.bot .badge.warn")).to_contain_text("Stopped early")
    expect(page.locator("#send")).to_be_enabled()
    page.reload()
    expect(page.locator(".mrow.bot .badge.warn")).to_contain_text("Stopped early", timeout=10000)
    assert "w59" not in page.locator(".msg.bot").inner_text()


# ---- U6: answers go where they belong -------------------------------------------------------
def test_switching_chats_while_an_answer_streams_never_shows_its_tokens_in_the_other_chat(page, srv, engine, watched):
    a, b = make_chat(srv, "Chat A"), make_chat(srv, "Chat B")
    say_in(srv, b, None, "earlier question in B")
    gate = threading.Event()
    engine.script(Turn(text="alpha beta gamma delta epsilon zeta", chunk_words=1, pause_after=2, gate=gate))
    open_page(page, srv)
    chats_tab(page)
    item(page, "Chat A").locator(".copen").click()
    expect(page.locator("#log")).to_have_text("")
    ask(page, "question for A")
    expect(page.locator(".msg.bot")).to_have_text("alpha beta")
    item(page, "Chat B").locator(".copen").click()
    expect(page.locator(".msg.user")).to_have_text("earlier question in B")
    expect(page.locator("#chat-reason")).to_contain_text("Another answer is still being written")
    expect(page.locator("#send")).to_be_disabled()
    gate.set()   # the rest of A's answer arrives while B is on screen
    expect(page.locator("#stop")).to_be_disabled(timeout=15000)
    assert "gamma" not in page.locator("#log").inner_text()
    expect(page.locator(".msg.user")).to_have_count(1)
    item(page, "Chat A").locator(".copen").click()   # the finished answer is there when the reader comes back
    expect(page.locator(".msg.bot")).to_have_text("alpha beta gamma delta epsilon zeta")
    assert watched == []


def test_coming_back_to_a_chat_still_streaming_shows_the_answer_so_far_and_it_goes_on(page, srv, engine, watched):
    a, b = make_chat(srv, "Chat A"), make_chat(srv, "Chat B")
    gate = threading.Event()
    engine.script(Turn(text="one two three four five six", chunk_words=1, pause_after=3, gate=gate))
    open_page(page, srv)
    chats_tab(page)
    item(page, "Chat A").locator(".copen").click()
    ask(page, "to A")
    expect(page.locator(".msg.bot")).to_have_text("one two three")
    item(page, "Chat B").locator(".copen").click()
    expect(page.locator("#log .msg")).to_have_count(0)
    item(page, "Chat A").locator(".copen").click()
    expect(page.locator(".msg.bot")).to_have_text("one two three")   # from the stream, the file may not have it yet
    expect(page.locator("#stop")).to_be_enabled()
    gate.set()
    expect(page.locator(".msg.bot")).to_have_text("one two three four five six", timeout=15000)
    assert watched == []


def test_a_question_refused_because_an_answer_is_being_written_says_so_and_is_not_lost(page, srv, engine, watched):
    cid = make_chat(srv, "Busy chat")
    gate = threading.Event()
    engine.script(Turn(text="a b c d", chunk_words=1, pause_after=1, gate=gate))
    t = threading.Thread(target=lambda: srv.chat({"chat_id": cid, "parent_id": None, "message": "from elsewhere"}))
    t.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not jget(srv, f"/api/chats/{cid}")["messages"]:
            time.sleep(0.1)
        open_page(page, srv)
        expect(page.locator(".mrow.bot .badge")).to_contain_text("Still being written")
        ask(page, "my own question")
        expect(page.locator("#chat-flash")).to_contain_text("still being written")
        expect(page.locator("#q")).to_have_value("my own question")
    finally:
        gate.set()
        t.join(timeout=20)
    expect(page.locator(".mrow.bot .badge")).to_have_count(0, timeout=15000)   # the page notices the answer has ended


def test_an_answer_written_elsewhere_for_longer_than_a_minute_still_shows_when_it_ends(page, srv, engine, watched):
    cid = make_chat(srv, "Slow chat")
    gate = threading.Event()
    engine.script(Turn(text="late words arrive", chunk_words=1, pause_after=1, gate=gate))
    t = threading.Thread(target=lambda: srv.chat({"chat_id": cid, "parent_id": None, "message": "from elsewhere"}))
    t.start()

    def tick(ms):
        """Move the page's clock on; True if the page then asked the server about the chat and got its answer."""
        try:
            with page.expect_response(lambda r: r.url.endswith(f"/api/chats/{cid}"), timeout=5000):
                page.clock.run_for(ms)
        except PlaywrightTimeout:
            return False
        page.evaluate("0")   # let the page handle the answer and set its next timer
        return True

    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not jget(srv, f"/api/chats/{cid}")["messages"]:
            time.sleep(0.1)
        page.clock.install()
        open_page(page, srv)
        expect(page.locator(".mrow.bot .badge")).to_contain_text("Still being written")
        # 40 polls at 1.5 s are a minute; the page used to stop there
        for i in range(46):
            assert tick(1500 if i < 40 else 5000), f"the page stopped asking after {i} polls"
    finally:
        gate.set()
        t.join(timeout=20)
    for _ in range(6):
        tick(5000)
        if page.locator(".mrow.bot .badge").count() == 0:
            break
    expect(page.locator(".msg.bot")).to_have_text("late words arrive")
    expect(page.locator(".mrow.bot .badge")).to_have_count(0)
    assert watched == []


# ---- U7: managing chats ---------------------------------------------------------------------
def test_chats_can_be_renamed_deleted_after_a_confirm_and_searched(page, srv, engine, watched):
    ids = {t: make_chat(srv, t) for t in ("Alpha notes", "Beta notes", "Gamma notes")}
    say_in(srv, ids["Beta notes"], None, "what is the zebra count?")
    open_page(page, srv)
    chats_tab(page)
    expect(page.locator("#cl-list li.chat")).to_have_count(3)
    # newest first: the chat that has just been talked in comes first
    expect(page.locator("#cl-list li.chat").first).to_contain_text("Beta notes")
    # rename
    item(page, "Gamma notes").locator(".crn").click()
    page.fill(".ctitle-in", "Gamma renamed")
    page.press(".ctitle-in", "Enter")
    expect(item(page, "Gamma renamed")).to_have_count(1)
    assert jget(srv, f"/api/chats/{ids['Gamma notes']}")["chat"]["title"] == "Gamma renamed"
    # search: by title and by what was said, with a snippet
    page.fill("#cl-q", "zebra")
    expect(page.locator("#cl-list li.chat")).to_have_count(1)
    expect(page.locator("#cl-list li.chat")).to_contain_text("zebra count")
    page.fill("#cl-q", "no such words here")
    expect(page.locator("#cl-note")).to_contain_text("No chat matches")
    page.fill("#cl-q", "renamed")
    expect(page.locator("#cl-list li.chat")).to_have_count(1)
    page.fill("#cl-q", "")
    expect(page.locator("#cl-list li.chat")).to_have_count(3)
    # delete asks first; cancelling deletes nothing
    item(page, "Alpha notes").locator(".cdel").click()
    expect(item(page, "Alpha notes").locator(".confirm")).to_contain_text("Delete this chat")
    item(page, "Alpha notes").locator(".confirm button", has_text="Cancel").click()
    assert len(jget(srv, "/api/chats")["chats"]) == 3
    item(page, "Alpha notes").locator(".cdel").click()
    item(page, "Alpha notes").locator(".confirm .danger").click()
    expect(page.locator("#cl-list li.chat")).to_have_count(2)
    assert srv.get(f"/api/chats/{ids['Alpha notes']}")[0] == 404
    assert watched == []


def test_a_title_being_typed_survives_the_list_redrawing_when_an_answer_ends(page, srv, engine, watched):
    make_chat(srv, "Chat A")
    make_chat(srv, "Chat B")
    gate = threading.Event()
    engine.script(Turn(text="alpha beta gamma delta", chunk_words=1, pause_after=2, gate=gate))
    open_page(page, srv)
    chats_tab(page)
    item(page, "Chat A").locator(".copen").click()
    ask(page, "question for A")
    expect(page.locator(".msg.bot")).to_have_text("alpha beta")
    item(page, "Chat B").locator(".crn").click()
    box = page.locator(".ctitle-in")
    expect(box).to_be_focused()
    box.press_sequentially("brand new title")
    for key in ["Home"] + ["ArrowRight"] * 5:
        box.press(key)   # the caret is after "brand"
    gate.set()   # the answer ends and the list is redrawn with the new message count
    expect(page.locator("#stop")).to_be_disabled(timeout=15000)
    expect(item(page, "Chat A")).to_contain_text("2 messages")
    expect(box).to_have_value("brand new title")
    expect(box).to_be_focused()
    assert box.evaluate("(e) => [e.selectionStart, e.selectionEnd]") == [5, 5]
    page.press(".ctitle-in", "Enter")
    expect(item(page, "brand new title")).to_have_count(1)
    assert watched == []


def test_deleting_the_open_chat_leaves_an_empty_new_one(page, srv, engine, watched):
    engine.script(say("an answer"))
    open_page(page, srv)
    ask(page, "will be deleted")
    expect(page.locator(".msg.bot")).to_have_text("an answer")
    chats_tab(page)
    item(page, "will be deleted").locator(".cdel").click()
    item(page, "will be deleted").locator(".confirm .danger").click()
    expect(page.locator("#log .msg")).to_have_count(0)
    expect(page.locator("#cl-list li.chat")).to_have_count(0)
    expect(page.locator("#send")).to_be_enabled()
    assert jget(srv, "/api/chats")["chats"] == []


def test_two_hundred_chats_stay_usable(page, srv, engine, watched):
    for i in range(200):
        make_chat(srv, f"Chat number {i:03d}")
    say_in(srv, make_chat(srv, "Chat with words"), None, "findable pelican question")
    open_page(page, srv)
    chats_tab(page)
    expect(page.locator("#cl-list li.chat")).to_have_count(201)
    expect(page.locator("#cl-list li.chat").first).to_contain_text("Chat with words")   # newest first
    page.fill("#cl-q", "number 137")
    expect(page.locator("#cl-list li.chat")).to_have_count(1)
    expect(page.locator("#cl-list li.chat")).to_contain_text("Chat number 137")
    page.fill("#cl-q", "pelican")
    expect(page.locator("#cl-list li.chat")).to_have_count(1)
    page.fill("#cl-q", "")
    expect(page.locator("#cl-list li.chat")).to_have_count(201)
    last = page.locator("#cl-list li.chat").last
    last.scroll_into_view_if_needed()
    last.locator(".copen").click()   # the oldest one opens, and its (empty) conversation is shown
    expect(last).to_have_attribute("aria-current", "true")
    expect(page.locator("#log .msg")).to_have_count(0)
    assert watched == []


def test_one_very_long_chat_opens_at_the_end_and_scrolls(page, start_tutor, data, watched):
    store = chats.ChatStore(data)
    cid = store.create_chat(PAPER_ID, "A long one")["id"]
    parent = None
    for i in range(150):
        q, a = store.begin_turn(cid, parent, f"Question {i}: " + "why " * 20, [], False)
        store.finish(a["id"], "complete", f"Answer {i}.\n\n- point one\n- point **two** with `code`\n\n" + "words " * 80, {})
        parent = a["id"]
    store.close()
    srv = start_tutor(data=data)
    open_page(page, srv)
    expect(page.locator(".msg.bot")).to_have_count(150, timeout=20000)
    assert page.evaluate("() => { const l = document.getElementById('log'); return l.scrollHeight - l.scrollTop - l.clientHeight <= 16; }")
    expect(page.locator(".msg.bot").last).to_contain_text("Answer 149.")
    page.evaluate("() => { document.getElementById('log').scrollTop = 0; }")
    expect(page.locator("#jump")).to_be_visible()
    expect(page.locator(".msg.user").first).to_contain_text("Question 0:")
    page.click("#jump")
    expect(page.locator("#jump")).to_be_hidden()
    assert watched == []


# ---- U8: changing paper never erases a chat ---------------------------------------------------
def test_changing_paper_opens_its_latest_chat_or_a_new_one_and_erases_nothing(page, start_tutor, tmp_path, engine, watched):
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(tmp_path / "library", PAPER_ID, blocks, title="First paper")
    make_package(tmp_path / "library", "second-paper", blocks, title="Second paper")
    srv = start_tutor(data=tmp_path)
    old = make_chat(srv, "Older chat")
    say_in(srv, old, None, "older question")
    new = make_chat(srv, "Newer chat")
    say_in(srv, new, None, "newer question")
    open_page_two = lambda: (page.goto(srv.base), expect(page.locator(".paper")).to_have_count(2))
    open_page_two()
    pick_paper(page, "First paper")
    expect(page.locator(".msg.user")).to_have_text("newer question")   # the most recent chat of the paper
    page.fill("#q", "a draft I have not sent")
    pick_paper(page, "Second paper")
    expect(page.locator("#chat-title")).to_have_text("Second paper")
    expect(page.locator("#log .msg")).to_have_count(0)   # nothing yet: an empty new chat
    expect(page.locator("#q")).to_have_value("")
    engine.script(say("second answer"))
    ask(page, "about the second")
    expect(page.locator(".msg.bot")).to_have_text("second answer")
    pick_paper(page, "First paper")
    expect(page.locator(".msg.user")).to_have_text("newer question")
    expect(page.locator("#q")).to_have_value("a draft I have not sent")   # even the unsent text is still there
    chats_tab(page)
    expect(page.locator("#cl-list li.chat")).to_have_count(2)
    page.click("#new")   # a new chat is empty and unsaved until a question is asked
    expect(page.locator("#log .msg")).to_have_count(0)
    assert len(jget(srv, "/api/chats?paper=" + PAPER_ID)["chats"]) == 2
    pick_paper(page, "Second paper")
    expect(page.locator(".msg.user")).to_have_text("about the second")
    assert len(jget(srv, "/api/chats")["chats"]) == 3
    assert watched == []


# ---- U9: text from anywhere is text -------------------------------------------------------------
EVIL = '<img src=x onerror="window.__pwned=1"> <script>window.__pwned=2</script> **not bold** [a](javascript:window.__pwned=3)'


def test_html_script_and_markdown_in_questions_answers_titles_and_snippets_never_run(page, srv, engine, watched):
    requests, dialogs = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    engine.script(say(EVIL + " and $<img src=x onerror=window.__pwned=4>$"))
    open_page(page, srv)
    ask(page, EVIL)
    expect(page.locator(".msg.user")).to_have_text(EVIL)
    expect(page.locator(".msg.bot")).to_contain_text("not bold")
    expect(page.locator(".msg.user img, .msg.user script, .msg.user strong, .msg.user a")).to_have_count(0)
    expect(page.locator(".msg.bot img, .msg.bot script")).to_have_count(0)
    expect(page.locator("#send")).to_be_enabled()
    chats_tab(page)
    cid = jget(srv, "/api/chats")["chats"][0]["id"]
    jsend(srv, "PATCH", f"/api/chats/{cid}", {"title": EVIL})
    page.reload()
    chats_tab(page)
    expect(item(page, "javascript:").locator(".ctitle")).to_have_text(EVIL)
    page.fill("#cl-q", "not bold")
    expect(page.locator("#cl-list li.chat .csnip")).to_contain_text("<script>")   # the snippet is text too
    expect(page.locator("#pane-chats img, #pane-chats script, #pane-chats strong, #pane-chats a[href^=javascript]")).to_have_count(0)
    assert page.evaluate("window.__pwned") is None
    assert dialogs == [] and not [u for u in requests if u.endswith("/x")], requests


def test_hostile_text_from_every_source_is_inert_in_one_session(page, start_tutor, tmp_path, engine, watched):
    """The paper's own text, its title, the question, the model's answer, the chat's title and a highlight's note, all
    carrying markup and a script, in the one page: nothing runs, nothing is fetched, nothing becomes an element."""
    from test_e2e_selection import SEL_ID, make_selection_package, open_pdf, select
    make_selection_package(tmp_path)
    srv = start_tutor(data=tmp_path)
    requests, dialogs = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    assert jsend(srv, "PATCH", f"/api/papers/{SEL_ID}", {"title": EVIL})[0] == 200
    engine.script(say(EVIL + " $<img src=x onerror=window.__pwned=8>$"))
    open_pdf(page, srv)
    page.evaluate("document.querySelector('#viewer .page[data-page-number=\"2\"]').scrollIntoView()")
    select(page, (2, "<b>bold</b>"), (2, "& more"))
    page.click("#selmenu >> text=Highlight")
    select(page, (2, "<b>bold</b>"), (2, "& more"))
    page.click("#selmenu >> text=Add to chat")
    ask(page, EVIL)
    expect(page.locator(".msg.bot")).to_contain_text("not bold")
    expect(page.locator("#send")).to_be_enabled()
    cid = jget(srv, "/api/chats")["chats"][0]["id"]
    jsend(srv, "PATCH", f"/api/chats/{cid}", {"title": EVIL})
    page.click("#stab-marks")
    page.locator(".hnote").fill(EVIL)
    page.locator(".hnote").press("Enter")
    expect(page.locator(".hl").first).to_have_attribute("title", EVIL)
    page.reload()
    for tab in ("lib", "chats", "marks"):
        page.click(f"#stab-{tab}")
    page.click("#tab-ctx")
    page.click("#tab-chat")
    expect(page.locator(".msg.user")).to_have_text(EVIL)
    expect(page.locator("#chat-title")).to_have_text(EVIL)
    inert = "#library img, #library script, #library strong, #library a[href^=javascript], #chat img, #chat script, .msg.user *, #chat-title *, .ptitle *, .ctitle *, .htx *"
    expect(page.locator(inert)).to_have_count(0)
    expect(page.locator(".msg.bot a[href^=javascript]")).to_have_count(0)   # the model's Markdown is rendered, then sanitised
    assert page.evaluate("window.__pwned") is None
    assert dialogs == [] and not [u for u in requests if u.endswith("/x")], requests
    assert watched == []


# ---- export ----------------------------------------------------------------------------------------
def test_a_chat_can_be_exported_as_a_markdown_file(page, srv, engine, watched):
    engine.script(say("The answer is **forty-two**."))
    open_page(page, srv)
    ask(page, "What is the number?")
    expect(page.locator(".msg.bot")).to_contain_text("forty-two")
    expect(page.locator("#export")).to_be_enabled()
    with page.expect_download() as d:
        page.click("#export")
    download = d.value
    assert download.suggested_filename.endswith(".md")
    text = open(download.path(), encoding="utf-8").read()
    assert "What is the number?" in text and "**forty-two**" in text
    chats_tab(page)
    with page.expect_download() as d2:
        page.locator("#cl-list li.chat .cex").click()
    assert d2.value.suggested_filename.endswith(".md")


# ---- U13: branches --------------------------------------------------------------------------------
def versions(page, kind):
    return page.locator(f".mrow.{kind} .swn")


def test_edit_and_regenerate_make_branches_that_stay_switchable_after_a_restart(page, start_tutor, srv, data, engine, watched):
    engine.script(say("A1"), say("A2"), say("A2 second try"), say("A1 for the edited question"))
    open_page(page, srv)
    ask(page, "Q1")
    expect(page.locator(".msg.bot")).to_have_text("A1")
    ask(page, "Q2")
    expect(page.locator(".msg.bot")).to_have_text(["A1", "A2"])
    expect(page.locator(".sw")).to_have_count(0)   # no switcher until there is something to switch to
    # regenerate the last answer: a sibling under the same question
    page.locator(".mrow.bot").nth(1).locator(".regen").click()
    expect(page.locator(".msg.bot").nth(1)).to_have_text("A2 second try")
    expect(versions(page, "bot")).to_have_text("2 of 2")
    page.locator(".mrow.bot .swp").click()
    expect(page.locator(".msg.bot").nth(1)).to_have_text("A2")
    expect(versions(page, "bot")).to_have_text("1 of 2")
    page.locator(".mrow.bot .swx").click()
    expect(page.locator(".msg.bot").nth(1)).to_have_text("A2 second try")
    expect(versions(page, "bot")).to_have_text("2 of 2")
    # edit the first question: it opens in the box, and sending makes a sibling under the same parent
    page.locator(".mrow.user").first.locator(".edit").click()
    expect(page.locator("#q")).to_have_value("Q1")
    expect(page.locator("#q-banner")).to_contain_text("Editing a question")
    page.fill("#q", "Q1 edited")
    page.press("#q", "Enter")
    expect(page.locator(".msg.user")).to_have_text(["Q1 edited"])   # a list: it waits for the old branch to go
    expect(page.locator(".msg.bot")).to_have_text(["A1 for the edited question"])
    expect(page.locator("#q-banner")).to_be_hidden()
    expect(versions(page, "user")).to_have_text("2 of 2")
    sent = [m["content"] for m in engine.chat_requests()[-1]["body"]["messages"]][1:]
    assert sent == ["Q1 edited"]   # the model never sees the old branch
    # the old branch is intact and switchable
    page.locator(".mrow.user .swp").click()
    expect(page.locator(".msg.user")).to_have_text(["Q1", "Q2"])
    expect(page.locator(".msg.bot")).to_have_text(["A1", "A2 second try"])
    cid = jget(srv, "/api/chats")["chats"][0]["id"]
    assert len(jget(srv, f"/api/chats/{cid}/tree")["messages"]) == 7   # nothing was deleted
    assert watched == []
    # a restart and a reload keep every branch
    stop_server(srv)
    again = start_tutor(data=data)
    open_page(page, again)
    expect(page.locator(".msg.user")).to_have_text(["Q1", "Q2"])
    expect(versions(page, "user").first).to_have_text("1 of 2")
    page.locator(".mrow.bot").nth(1).locator(".swp").click()
    expect(page.locator(".msg.bot").nth(1)).to_have_text("A2")
    page.locator(".mrow.user").first.locator(".swx").click()
    expect(page.locator(".msg.user")).to_have_text(["Q1 edited"])
    expect(page.locator(".msg.bot")).to_have_text(["A1 for the edited question"])


def test_sending_an_edit_after_switching_the_version_of_an_earlier_answer_keeps_the_whole_chat(page, srv, engine, watched):
    engine.script(say("A1"), say("A1 again"), say("A2"), say("A2 edited"))
    open_page(page, srv)
    ask(page, "Q1")
    expect(page.locator(".msg.bot")).to_have_text("A1")
    page.locator(".mrow.bot .regen").click()
    expect(page.locator(".msg.bot")).to_have_text("A1 again")
    page.locator(".mrow.bot .swp").click()
    expect(page.locator(".msg.bot")).to_have_text("A1")
    ask(page, "Q2")
    expect(page.locator(".msg.bot")).to_have_text(["A1", "A2"])
    expect(page.locator("#send")).to_be_enabled()
    page.locator(".mrow.user").nth(1).locator(".edit").click()
    page.locator(".mrow.bot").first.locator(".swx").click()   # the edit's parent (answer 1) is no longer on screen
    expect(page.locator(".msg.bot")).to_have_text(["A1 again"])   # a list: it waits for the old branch to go
    page.fill("#q", "Q2 edited")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text(["A1", "A2 edited"])
    expect(page.locator(".msg.user")).to_have_text(["Q1", "Q2 edited"])
    expect(page.locator("#send")).to_be_enabled()
    cid = jget(srv, "/api/chats")["chats"][0]["id"]
    assert [m["content"] for m in jget(srv, f"/api/chats/{cid}")["messages"]] == ["Q1", "A1", "Q2 edited", "A2 edited"]
    assert watched == []


def test_cancelling_an_edit_puts_back_what_was_in_the_box(page, srv, engine, watched):
    engine.script(say("A1"))
    open_page(page, srv)
    ask(page, "Q1")
    expect(page.locator(".msg.bot")).to_have_text("A1")
    page.fill("#q", "half-typed follow-up")
    page.locator(".mrow.user").first.locator(".edit").click()
    expect(page.locator("#q")).to_have_value("Q1")
    page.locator("#q-banner button", has_text="Cancel").click()
    expect(page.locator("#q")).to_have_value("half-typed follow-up")
    expect(page.locator("#q-banner")).to_be_hidden()
    assert len(jget(srv, "/api/chats")["chats"]) == 1 and len(jget(srv, f"/api/chats/{jget(srv, '/api/chats')['chats'][0]['id']}/tree")["messages"]) == 2


def test_editing_the_first_question_of_a_chat_and_regenerating_after_a_failure(page, srv, engine, watched):
    engine.script(Turn(status=500, body="model crashed"), say("Second try works."))
    open_page(page, srv)
    ask(page, "first question")
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    page.locator(".mrow.bot .regen").click()   # an answer that failed can be asked for again
    expect(page.locator(".msg.bot")).to_have_text("Second try works.")
    expect(page.locator(".msg.err")).to_have_count(0)
    expect(versions(page, "bot")).to_have_text("2 of 2")
    page.locator(".mrow.bot .swp").click()
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    assert watched == []


def test_a_partial_answer_can_be_regenerated_and_both_stay(page, srv, engine, watched):
    engine.script(Turn(text=" ".join(f"w{i}" for i in range(60)), delay=0.1), say("The full answer."))
    open_page(page, srv)
    ask(page, "slow")
    expect(page.locator(".msg.bot")).to_contain_text("w2")
    page.click("#stop")
    expect(page.locator(".mrow.bot .badge.warn")).to_contain_text("Stopped early")
    page.locator(".mrow.bot .regen").click()
    expect(page.locator(".msg.bot")).to_have_text("The full answer.")
    expect(page.locator(".badge.warn")).to_have_count(0)
    page.locator(".mrow.bot .swp").click()
    expect(page.locator(".mrow.bot .badge.warn")).to_contain_text("Stopped early")
    assert watched == ["request failed: " + page.url + "api/chat"]   # only the request the reader stopped


# ---- smaller items ----------------------------------------------------------------------------------
def test_a_paper_can_get_a_title_of_the_readers_own_and_go_back_to_the_automatic_one(page, srv, watched):
    open_page(page, srv)
    auto = jget(srv, "/api/papers")[0]["title"]
    page.locator(".paper .ren").click()
    expect(page.locator(".paper .auto")).to_have_count(0)   # nothing to go back to yet
    page.fill(".rename-in", "My <b>kiln</b> notes")
    page.press(".rename-in", "Enter")
    expect(page.locator(".ptitle")).to_have_text("My <b>kiln</b> notes")
    expect(page.locator("#chat-title")).to_have_text("My <b>kiln</b> notes")
    expect(page.locator(".ptitle b")).to_have_count(0)
    entry = jget(srv, "/api/papers")[0]
    assert entry["title"] == "My <b>kiln</b> notes" and entry["title_custom"] is True
    page.reload()
    expect(page.locator(".ptitle")).to_have_text("My <b>kiln</b> notes")
    page.locator(".paper .ren").click()
    page.locator(".paper .auto").click()
    expect(page.locator(".paper .rename-in")).to_have_count(0)
    expect(page.locator(".ptitle")).to_have_text(auto)
    page.locator(".paper .ren").click()
    expect(page.locator(".paper .auto")).to_have_count(0)   # the list has the automatic title again, so nothing to go back to
    assert jget(srv, "/api/papers")[0]["title_custom"] is False
    assert watched == []


def test_the_delete_question_says_how_many_chats_and_highlights_go_with_the_paper(page, srv, watched):
    for t in ("One", "Two"):
        make_chat(srv, t)
    jsend(srv, "POST", f"/api/papers/{PAPER_ID}/highlights", {"page": 1, "rects": [[0, 0, 10, 10]], "text": "x"})
    open_page(page, srv)
    page.locator(".paper .del").click()
    expect(page.locator(".paper .confirm")).to_contain_text("2 chats and 1 highlight are deleted too")
    page.locator(".paper .confirm button", has_text="Cancel").click()
    assert len(jget(srv, "/api/chats")["chats"]) == 2
    page.locator(".paper .del").click()
    page.locator(".paper .confirm .danger").click()
    expect(page.locator(".paper")).to_have_count(0)
    assert jget(srv, "/api/chats")["chats"] == []
    assert watched == []


def test_a_damaged_chats_file_is_reported_in_one_plain_line(page, start_tutor, data, watched):
    (data / "chats.db").write_bytes(b"\x00garbage" * 1000)
    srv = start_tutor(data=data)
    page.goto(srv.base)
    expect(page.locator("#health-note")).to_contain_text("set aside as chats.db.corrupt-")
    expect(page.locator("#health-note")).to_be_visible()


def test_no_notice_when_the_chats_file_is_fine(page, srv, watched):
    open_page(page, srv)
    expect(page.locator("#health-note")).to_be_hidden()


# ---- the server saying no ------------------------------------------------------------------------------
# The server's own refusals are tested in test_chats_api.py; here the page is shown to say each one plainly.
def test_chat_routes_that_answer_503_leave_the_library_and_pdf_usable_and_say_why(page, srv):
    msg = "saved chats are unavailable: database is locked"
    page.route("**/api/chats**", lambda r: r.fulfill(status=503, json={"error": msg}))
    page.goto(srv.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#v-pages")).not_to_have_text("/ 0")   # the PDF still opens
    expect(page.locator("#chat-reason")).to_contain_text(msg)
    expect(page.locator("#q")).to_be_disabled()
    expect(page.locator("#send")).to_be_disabled()
    chats_tab(page)
    expect(page.locator("#cl-note")).to_contain_text(msg)
    expect(page.locator("#cl-new")).to_be_disabled()
    expect(page.locator("#cl-q")).to_be_disabled()


def test_a_question_that_is_too_large_is_refused_in_words_and_stays_in_the_box(page, srv):
    page.route("**/api/chat", lambda r: r.fulfill(status=413, json={"error": "the body is larger than 256 KB"}) if r.request.method == "POST" else r.continue_())
    open_page(page, srv)
    ask(page, "a long question")
    expect(page.locator("#chat-flash")).to_have_text("the body is larger than 256 KB")
    expect(page.locator("#q")).to_have_value("a long question")
    expect(page.locator("#send")).to_be_enabled()


def test_deleting_a_paper_while_an_answer_is_being_written_says_why_it_did_not_happen(page, srv):
    page.route(f"**/api/papers/{PAPER_ID}", lambda r: r.fulfill(status=409, json={"error": "an answer is being written for this paper"}) if r.request.method == "DELETE" else r.continue_())
    open_page(page, srv)
    page.locator(".paper .del").click()
    page.locator(".paper .confirm .danger").click()
    expect(page.locator("#results li.err")).to_contain_text("could not delete: an answer is being written for this paper")
    expect(page.locator(".paper")).to_have_count(1)


def test_what_is_typed_while_another_chat_is_opening_stays_and_goes_to_that_chat(page, srv, engine, watched):
    engine.script(say("an answer"))
    a, b = make_chat(srv, "Chat A"), make_chat(srv, "Chat B")
    open_page(page, srv)
    chats_tab(page)
    item(page, "Chat A").locator(".copen").click()
    expect(page.locator("#chat-title")).to_be_visible()
    held, hold = [], [1]

    def handle(route):
        if hold and route.request.method == "GET":
            held.append(route)
        else:
            route.continue_()
    page.route(f"**/api/chats/{b}", handle)
    item(page, "Chat B").locator(".copen").click()
    page.fill("#q", "typed while opening")
    deadline = time.monotonic() + 10
    while not held and time.monotonic() < deadline:
        page.wait_for_timeout(20)   # the held request has reached the route
    assert held
    hold.clear()
    held[0].continue_()
    expect(item(page, "Chat B")).to_have_attribute("aria-current", "true")
    page.wait_for_function("() => !document.getElementById('chat-reason').textContent")
    expect(page.locator("#q")).to_have_value("typed while opening")   # the arriving chat did not wipe it
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("an answer")
    assert [m["content"] for m in jget(srv, f"/api/chats/{b}")["messages"] if m["role"] == "user"] == ["typed while opening"]
    assert not jget(srv, f"/api/chats/{a}")["messages"]
    assert watched == []


def test_a_draft_survives_opening_two_other_chats_in_quick_succession(page, srv, engine, watched):
    # B's chat is still on its way when C is clicked: the emptied box must not be filed under A and wipe A's draft.
    make_chat(srv, "Chat A")
    b = make_chat(srv, "Chat B")
    make_chat(srv, "Chat C")
    open_page(page, srv)
    chats_tab(page)
    item(page, "Chat A").locator(".copen").click()
    expect(item(page, "Chat A")).to_have_attribute("aria-current", "true")
    page.fill("#q", "my draft for A")
    held = []
    page.route(f"**/api/chats/{b}", lambda r: held.append(r) if r.request.method == "GET" else r.continue_())
    item(page, "Chat B").locator(".copen").click()
    deadline = time.monotonic() + 10
    while not held and time.monotonic() < deadline:
        page.wait_for_timeout(20)
    assert held
    item(page, "Chat C").locator(".copen").click()
    expect(item(page, "Chat C")).to_have_attribute("aria-current", "true")
    held[0].continue_()   # B arrives late and is ignored
    item(page, "Chat A").locator(".copen").click()
    expect(item(page, "Chat A")).to_have_attribute("aria-current", "true")
    expect(page.locator("#q")).to_have_value("my draft for A")
    assert watched == []


def test_a_question_sent_from_a_new_chat_does_not_come_back_as_a_draft(page, srv, engine, watched):
    # The reader typed in a new chat, went to another chat (filing the box under the new chat's key) and came back:
    # sending that text must clear that draft too, not only the one under the key of the chat just created.
    older = make_chat(srv, "Older chat")
    say_in(srv, older, None, "older question")
    open_page(page, srv)
    chats_tab(page)
    page.click("#new")
    page.fill("#q", "the question I will send")
    item(page, "Older chat").locator(".copen").click()
    expect(item(page, "Older chat")).to_have_attribute("aria-current", "true")
    page.click("#new")
    expect(page.locator("#q")).to_have_value("the question I will send")   # the draft was kept
    engine.script(say("an answer"))
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("an answer")
    expect(page.locator("#send")).to_be_enabled()
    page.click("#new")
    expect(page.locator("#log .msg")).to_have_count(0)
    expect(page.locator("#q")).to_have_value("")   # the sent text is not a draft any more
    assert watched == []
