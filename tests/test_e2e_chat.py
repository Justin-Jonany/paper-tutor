"""Chat comfort in the real page: following the stream, the typing box, one conversation per paper, safe text."""
import json

import pytest
from playwright.sync_api import expect

from conftest import FIX, PAPER_ID, make_package, open_ready
from fake_engine import call, say

pytestmark = pytest.mark.e2e

# Enough paragraphs to fill the chat several times over, streamed slowly (about 6 s), ending in a marker.
LONG = "".join(f"Paragraph {i}: " + "alpha beta gamma delta " * 6 + "\n\n" for i in range(70)) + "THE END MARKER"
SLOW = dict(chunk_words=12, delay=0.04)

AT_BOTTOM = "() => { const l = document.getElementById('log'); return l.scrollHeight - l.scrollTop - l.clientHeight <= 16; }"


def log_state(page):
    return page.evaluate("() => { const l = document.getElementById('log'); return { top: l.scrollTop, height: l.scrollHeight, view: l.clientHeight }; }")


def start_long_answer(page, tutor_server, engine):
    engine.script(say(LONG, **SLOW))
    open_ready(page, tutor_server)
    page.fill("#q", "write a lot")
    page.press("#q", "Enter")
    page.wait_for_function("() => { const l = document.getElementById('log'); return l.scrollHeight > l.clientHeight + 300; }")


def test_the_chat_follows_the_stream_while_the_reader_is_at_the_bottom(page, tutor_server, engine, watched):
    start_long_answer(page, tutor_server, engine)
    for _ in range(3):
        before = log_state(page)["height"]
        page.wait_for_function("(h) => document.getElementById('log').scrollHeight > h + 150", arg=before)
        assert page.evaluate(AT_BOTTOM)
    expect(page.locator("#jump")).to_be_hidden()
    expect(page.locator(".msg.bot")).to_contain_text("THE END MARKER", timeout=20000)
    assert page.evaluate(AT_BOTTOM)
    assert watched == []


def test_scrolling_up_holds_the_position_and_jump_to_latest_resumes_following(page, tutor_server, engine, watched):
    start_long_answer(page, tutor_server, engine)
    box = page.locator("#log").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, -400)   # the reader scrolls up with the wheel while tokens keep coming
    page.wait_for_function("() => !(document.getElementById('log').scrollHeight - document.getElementById('log').scrollTop - document.getElementById('log').clientHeight <= 16)")
    held = log_state(page)
    expect(page.locator("#jump")).to_be_visible()
    text_len = page.evaluate("() => document.querySelector('.msg.bot').textContent.length")
    page.wait_for_function("(n) => document.querySelector('.msg.bot').textContent.length > n + 600", arg=text_len)   # tokens kept arriving
    after = log_state(page)
    assert after["height"] > held["height"] + 200
    assert after["top"] == held["top"], (held, after)   # exactly where it was left
    expect(page.locator("#jump")).to_be_visible()

    page.click("#jump")
    assert page.evaluate(AT_BOTTOM)
    expect(page.locator("#jump")).to_be_hidden()
    mid = log_state(page)["height"]
    page.wait_for_function("(h) => document.getElementById('log').scrollHeight > h + 150", arg=mid)
    assert page.evaluate(AT_BOTTOM)   # following again
    expect(page.locator(".msg.bot")).to_contain_text("THE END MARKER", timeout=20000)
    assert page.evaluate(AT_BOTTOM)
    assert watched == []


def test_a_new_question_returns_to_the_bottom(page, tutor_server, engine, watched):
    engine.script(say("short answer"), say(LONG, chunk_words=400))
    open_ready(page, tutor_server)
    page.fill("#q", "first")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("short answer")
    page.fill("#q", "second")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot").nth(1)).to_contain_text("THE END MARKER")
    page.evaluate("() => { document.getElementById('log').scrollTop = 0; }")
    expect(page.locator("#jump")).to_be_visible()
    engine.script(say("third answer"))
    page.fill("#q", "third")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot").nth(2)).to_have_text("third answer")
    assert page.evaluate(AT_BOTTOM)
    assert watched == []


def test_the_typing_box_grows_scrolls_and_can_be_dragged_taller(page, tutor_server, engine, watched):
    engine.script(say("ok"))
    open_ready(page, tutor_server)
    h = lambda: page.locator("#q").bounding_box()["height"]
    h0 = h()
    page.locator("#q").focus()
    for i in range(5):
        page.keyboard.type(f"line {i}")
        page.keyboard.press("Shift+Enter")
    assert h() > h0 + 40                     # grew with its content
    assert page.locator(".msg.user").count() == 0   # Shift+Enter only adds a line
    grown = h()
    for i in range(40):
        page.keyboard.press("Shift+Enter")
    assert 200 <= h() <= 260                 # stops growing at its limit ...
    assert page.evaluate("() => { const q = document.getElementById('q'); return q.scrollHeight > q.clientHeight; }")   # ... and scrolls
    # drag the top edge up: taller than the limit
    g = page.locator("#q-grip").bounding_box()
    page.mouse.move(g["x"] + g["width"] / 2, g["y"] + g["height"] / 2)
    page.mouse.down()
    page.mouse.move(g["x"] + g["width"] / 2, g["y"] - 60, steps=5)
    page.mouse.move(g["x"] + g["width"] / 2, g["y"] - 120, steps=5)
    page.mouse.up()
    assert h() > 300
    page.dblclick("#q-grip")
    assert h() <= 260
    # Enter sends the whole text, the box shrinks back and keeps focus
    page.locator("#q").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".msg.user")).to_have_count(1)
    assert page.locator(".msg.user").inner_text().startswith("line 0\nline 1")
    expect(page.locator("#q")).to_have_value("")
    assert abs(h() - h0) <= 2
    assert page.evaluate("document.activeElement.id") == "q"
    expect(page.locator(".msg.bot")).to_have_text("ok")
    assert page.evaluate("document.activeElement.id") == "q"
    assert grown > h0
    assert watched == []


def test_enter_sends_and_shift_enter_adds_a_line(page, tutor_server, engine, watched):
    engine.script(say("fine"))
    open_ready(page, tutor_server)
    page.locator("#q").focus()
    page.keyboard.type("a")
    page.keyboard.press("Shift+Enter")
    page.keyboard.type("b")
    expect(page.locator("#q")).to_have_value("a\nb")
    assert page.locator(".msg.user").count() == 0
    page.keyboard.press("Enter")
    expect(page.locator(".msg.user")).to_have_text("a\nb")
    expect(page.locator(".msg.bot")).to_have_text("fine")
    assert json.dumps(engine.chat_requests()[-1]["body"]["messages"][-1]["content"]) == json.dumps("a\nb")
    assert watched == []


@pytest.fixture
def two_papers(start_tutor, tmp_path):
    """A fresh data folder per test: the chats are saved now, so a shared one would carry them from test to test."""
    d = tmp_path
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(d / "library", PAPER_ID, blocks, title="First paper")
    make_package(d / "library", "second-paper", blocks, title="Second paper")
    return start_tutor(data=d)


def pick(page, title):
    page.locator(".paper", has_text=title).locator(".open").click()
    expect(page.locator("#chat-title")).to_have_text(title)


def test_each_paper_keeps_its_own_conversation_while_the_page_is_open(page, two_papers, engine, watched):
    engine.script(say("Answer about the first."), say("Answer about the second."))
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    pick(page, "First paper")
    page.fill("#q", "question one")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Answer about the first.")
    pick(page, "Second paper")
    expect(page.locator("#log .msg")).to_have_count(0)   # a fresh conversation, not the first one's
    page.fill("#q", "question two")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Answer about the second.")
    sent = engine.chat_requests()[-1]["body"]["messages"]
    assert "question one" not in json.dumps(sent) and "question two" in json.dumps(sent)
    pick(page, "First paper")
    expect(page.locator(".msg.user")).to_have_text("question one")   # still there
    expect(page.locator(".msg.bot")).to_have_text("Answer about the first.")
    page.click("#tab-ctx")
    expect(page.locator("#panel")).to_contain_text("Tool calls")
    assert watched == []


def test_switching_papers_during_an_answer_loses_nothing(page, two_papers, engine, watched):
    full = "one two three four five six seven eight"
    engine.script(say(full, chunk_words=1, delay=0.15))
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    pick(page, "First paper")
    page.fill("#q", "slow one")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_contain_text("one two")
    pick(page, "Second paper")
    expect(page.locator("#log .msg")).to_have_count(0)
    expect(page.locator("#send")).to_be_disabled()   # one answer at a time
    expect(page.locator("#chat-reason")).to_contain_text("Another answer is still being written")
    expect(page.locator("#stop")).to_be_enabled()
    expect(page.locator("#stop")).to_be_disabled(timeout=15000)   # the answer finished while out of sight ...
    expect(page.locator("#log .msg")).to_have_count(0)   # ... and none of it landed in the second paper's log
    pick(page, "First paper")
    expect(page.locator(".msg.bot")).to_have_text(full, timeout=15000)
    expect(page.locator("#send")).to_be_enabled()
    pick(page, "Second paper")
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []


def test_math_is_added_before_the_sanitiser_runs_so_nothing_slips_past_it(page, tutor_server, engine, watched):
    engine.script(say('See [x](https://x.test/$a$) and [y](/p "$b$") and <img src=x onerror="window.__pwned=1"> and $c^2$ end.'))
    open_ready(page, tutor_server)
    page.fill("#q", "math please")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot .katex")).to_have_count(1)   # only the plain one is math
    expect(page.locator("#send")).to_be_enabled()
    assert page.evaluate("window.__pwned") is None
    expect(page.locator(".msg.bot img")).to_have_count(0)
    assert page.evaluate("""() => [...document.querySelectorAll('.msg.bot *')]
      .flatMap((e) => e.getAttributeNames()).filter((n) => n.includes('katex'))""") == []
    expect(page.locator(".msg.bot a")).to_have_count(2)
    assert watched == []


def test_an_answer_cannot_cover_the_page_with_a_styled_element_even_after_a_reload(page, tutor_server, engine, watched):
    engine.script(say('Before.\n\n<div id="ovl" class="katex" style="position:fixed;inset:0;z-index:99999">cover</div>\n\n'
                      '<form><input name=x><button>go</button></form> After $c^2$ and a table:\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n```\ncode here\n```'))
    open_ready(page, tutor_server)
    page.fill("#q", "cover it")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot .katex")).to_have_count(1)   # the real math only: the model's own class is gone
    expect(page.locator("#send")).to_be_enabled()
    page.reload()   # answers are saved: what is in one comes back whenever its chat opens
    expect(page.locator(".msg.bot")).to_contain_text("cover")
    expect(page.locator(".msg.bot .katex")).to_have_count(1)
    expect(page.locator(".msg.bot table td")).to_have_text(["1", "2"])
    expect(page.locator(".msg.bot pre")).to_contain_text("code here")
    expect(page.locator(".msg.bot form, .msg.bot input, .msg.bot button")).to_have_count(0)
    assert page.evaluate("document.querySelector('.msg.bot [style]:not(.katex *):not(.katex)')") is None   # KaTeX's own styles stay
    assert page.evaluate("document.getElementById('ovl')") is None
    assert page.evaluate("document.elementFromPoint(20, 20).closest('.msg.bot')") is None
    page.click("#stab-chats")
    expect(page.locator("#pane-chats")).to_be_visible()
    assert [w for w in watched if "/pdf" not in w] == []   # the reload can cut off the PDF still loading


def test_links_in_answers_open_in_a_new_tab(page, tutor_server, engine, watched):
    engine.script(say("Read [the log](https://kiln.test/log) first."))
    open_ready(page, tutor_server)
    page.fill("#q", "where?")
    page.press("#q", "Enter")
    link = page.locator(".msg.bot a")
    expect(link).to_have_attribute("target", "_blank")
    expect(link).to_have_attribute("rel", "noopener noreferrer")
    assert watched == []


def test_what_the_reader_types_is_text_and_never_runs(page, tutor_server, engine, watched):
    evil = '<img src=x onerror="window.__pwned=1"> **not bold** <script>window.__pwned=2</script>'
    requests, dialogs = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    engine.script(say("ok"))
    open_ready(page, tutor_server)
    page.fill("#q", evil)
    page.press("#q", "Enter")
    expect(page.locator(".msg.user")).to_have_text(evil)
    expect(page.locator(".msg.user img, .msg.user script, .msg.user strong")).to_have_count(0)
    expect(page.locator(".msg.bot")).to_have_text("ok")
    assert page.evaluate("window.__pwned") is None
    assert dialogs == [] and not [u for u in requests if u.endswith("/x")]
    assert watched == []


def test_the_draft_of_one_paper_leaves_the_box_at_once_and_cannot_be_sent_into_another_papers_chat(page, two_papers, engine, watched):
    held, hold = [], []

    def handle(route):
        if hold:
            held.append(route)
        else:
            route.continue_()
    page.route("**/api/chats?paper=*", handle)
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    with page.expect_response(lambda r: "paper=second-paper" in r.url and "/api/chats" in r.url):
        pick(page, "Second paper")
    page.evaluate("0")   # its chats have arrived: the box is the reader's now
    page.fill("#q", "a draft for the second paper")
    hold.append(1)   # the first paper's chats now take their time to arrive
    pick(page, "First paper")
    expect(page.locator("#q")).to_have_value("")
    page.press("#q", "Enter")
    assert engine.chat_requests() == []
    hold.clear()
    for r in held:
        r.continue_()
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator("#q")).to_have_value("")
    assert json.loads(two_papers.get("/api/chats")[1])["chats"] == []   # nothing was sent into any chat
    pick(page, "Second paper")
    expect(page.locator("#q")).to_have_value("a draft for the second paper")
    assert [w for w in watched if "/pdf" not in w and "Transport destroyed" not in w] == []   # a PDF still loading is cut off by the switch


def test_new_chat_clears_only_the_open_paper(page, two_papers, engine, watched):
    engine.script(say("A answer"), say("B answer"))
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    pick(page, "First paper")
    page.fill("#q", "qa")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("A answer")
    pick(page, "Second paper")
    page.fill("#q", "qb")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("B answer")
    page.click("#new")
    expect(page.locator("#log .msg")).to_have_count(0)
    pick(page, "First paper")
    expect(page.locator(".msg.bot")).to_have_text("A answer")
    assert watched == []


def hold_chat_lists(page):
    """Delay every GET /api/chats?paper= until release() is called: the slow machine, made exact."""
    held, hold = [], [1]

    def handle(route):
        if hold:
            held.append(route)
        else:
            route.continue_()
    page.route("**/api/chats?paper=*", handle)

    def release():
        hold.clear()
        for r in held:
            r.continue_()
        held.clear()
    return held, release


def questions_in(two_papers, paper_id):
    out = []
    for c in json.loads(two_papers.get("/api/chats?paper=" + paper_id)[1])["chats"]:
        view = json.loads(two_papers.get("/api/chats/" + c["id"])[1])
        out += [m["content"] for m in view["messages"] if m["role"] == "user"]
    return out


def test_what_is_typed_while_the_new_papers_chats_are_loading_stays_in_the_box(page, two_papers, engine, watched):
    engine.script(say("Answer about the first."), say("Answer about the second."))
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    pick(page, "First paper")
    page.fill("#q", "question one")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Answer about the first.")
    held, release = hold_chat_lists(page)
    pick(page, "Second paper")
    page.fill("#q", "typed during the load")
    release()
    expect(page.locator("#log .msg")).to_have_count(0)
    page.wait_for_function("() => !document.getElementById('chat-reason').textContent")   # the page has settled
    expect(page.locator("#q")).to_have_value("typed during the load")   # not wiped when the chats arrived
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Answer about the second.")
    assert questions_in(two_papers, "second-paper") == ["typed during the load"]
    assert questions_in(two_papers, PAPER_ID) == ["question one"]
    assert watched == []


def test_enter_pressed_while_the_new_papers_chats_are_loading_asks_that_paper_once(page, two_papers, engine, watched):
    engine.script(say("Answer about the first."), say("Answer about the second."))
    page.goto(two_papers.base)
    expect(page.locator(".paper")).to_have_count(2)
    pick(page, "First paper")
    page.fill("#q", "question one")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Answer about the first.")
    held, release = hold_chat_lists(page)
    pick(page, "Second paper")
    page.fill("#q", "pressed during the load")
    page.press("#q", "Enter")
    page.wait_for_timeout(200)   # the question is waiting for the chats; nothing has been sent anywhere
    assert engine.chat_requests()[1:] == []
    release()
    expect(page.locator(".msg.bot")).to_have_text("Answer about the second.")
    expect(page.locator("#q")).to_have_value("")
    assert questions_in(two_papers, "second-paper") == ["pressed during the load"]
    assert questions_in(two_papers, PAPER_ID) == ["question one"]
    assert len(engine.chat_requests()) == 2
    assert watched == []


def test_media_and_svg_images_in_an_answer_are_never_requested_but_the_math_s_own_svg_stays(page, tutor_server, engine, watched):
    remote = "http://203.0.113.9"   # a documentation address: nothing answers there, so any request would also fail
    reqs = []
    page.on("request", lambda r: reqs.append(r.url) if "203.0.113.9" in r.url else None)
    engine.script(say("Start.\n\n"
                      f'<video poster="{remote}/p.png" src="{remote}/v.mp4"></video>\n\n'
                      f'<audio src="{remote}/a.mp3"></audio>\n\n'
                      f'<svg width="20" height="20"><image href="{remote}/i.png" width="10" height="10"/></svg>\n\n'
                      f'<picture><source srcset="{remote}/s.png"><track src="{remote}/t.vtt"></picture>\n\n'
                      "A root $\\sqrt{x+1}$ and an arrow $A \\xrightarrow{f} B$. End."))
    open_ready(page, tutor_server)
    page.fill("#q", "go")
    page.press("#q", "Enter")
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator(".msg.bot .katex")).to_have_count(2)
    expect(page.locator(".msg.bot")).to_contain_text("End.")
    expect(page.locator(".msg.bot video, .msg.bot audio, .msg.bot source, .msg.bot track, .msg.bot picture, .msg.bot image")).to_have_count(0)
    assert page.locator(".msg.bot .katex svg").count() >= 2   # KaTeX draws the root sign and the arrow with svg
    assert page.locator(".msg.bot .katex svg path").count() >= 2
    assert page.evaluate("document.querySelectorAll('.msg.bot > svg, .msg.bot :not(.katex *) > svg').length") == 0
    page.reload()   # the saved answer goes through the same sanitiser when its chat opens
    expect(page.locator(".msg.bot .katex")).to_have_count(2)
    assert reqs == []
    assert [w for w in watched if "/pdf" not in w] == []   # no CSP violation was logged


def test_the_panel_says_when_a_turn_was_dropped_for_the_passages(page, tutor_server, engine, watched):
    # The server's side is tested in test_autosearch.py; this is the page showing the reason it sends.
    reason = "to make room for the passages found for this question"

    def patch(route):
        real = route.fetch()
        out = []
        for line in real.text().split("\n"):
            if line.startswith("data: ") and json.loads(line[6:]).get("type") == "context":
                ev = json.loads(line[6:])
                ev["dropped_turns"] = [{"role": "user", "preview": "the oldest question", "tokens": 321, "reason": reason},
                                       {"role": "user", "preview": "an older one", "tokens": 99, "reason": ""}]
                line = "data: " + json.dumps(ev)
            out.append(line)
        route.fulfill(response=real, body="\n".join(out))

    engine.script(say("fine"))
    open_ready(page, tutor_server)
    page.route("**/api/chat", lambda r: patch(r) if r.request.method == "POST" else r.continue_())
    page.fill("#q", "a question")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("fine")
    page.click("#tab-ctx")
    items = page.locator("#panel h3.dropped + ul li")
    expect(items).to_have_count(2)
    expect(items.nth(0)).to_contain_text("(321 tokens) — " + reason)
    assert "—" not in items.nth(1).inner_text()
    assert watched == []


def test_the_panel_says_what_the_model_had_in_lean_mode(page, start_tutor, engine, watched):
    engine.script(call("search", query="plot"), say("One square metre."))
    open_ready(page, start_tutor("--context", "lean"))
    page.fill("#q", "How big is each plot?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot").last).to_contain_text("One square metre.")
    page.click("#tab-ctx")
    expect(page.locator("#context-mode")).to_contain_text("Lean: the paper itself is not in the prompt")
    expect(page.locator("#context-mode")).to_contain_text("overview made by code")
    panel = page.locator("#panel")
    expect(panel).to_contain_text("Found by the automatic search")
    expect(panel).to_contain_text("3.1 Plot layout, page 2")
    expect(panel).to_contain_text("tables and figures")
    expect(panel).to_contain_text("Tool calls (1)")
    assert watched == []
