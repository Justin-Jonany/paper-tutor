"""Browser smoke test: the real page, the real tutor.py, the fake engine."""
import pytest
from playwright.sync_api import expect

from conftest import make_package, open_ready
from fake_engine import Turn, call, say

pytestmark = pytest.mark.e2e


def test_page_loads_and_shows_the_engine_and_papers(page, tutor_server, watched):
    open_ready(page, tutor_server)
    expect(page).to_have_title("Paper tutor")
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator("#stop")).to_be_disabled()
    expect(page.locator("h1")).to_have_text("Paper tutor")
    assert watched == []


def test_an_empty_library_says_how_to_add_papers(page, start_tutor, tmp_path, watched):
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator("#libnote")).to_contain_text("No papers yet")
    expect(page.locator(".paper")).to_have_count(0)
    expect(page.locator("#q")).to_be_disabled()   # nothing to ask about, and the box says why
    expect(page.locator("#chat-reason")).to_contain_text("Open a paper")
    assert watched == []


def test_a_failed_paper_is_listed_with_its_message_and_cannot_be_asked_about(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", "broken", None, state="failed", error="the PDF could not be read")
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator(".paper")).to_have_count(1)
    expect(page.locator(".paper .perr")).to_have_text("the PDF could not be read")
    expect(page.locator(".paper[aria-current]")).to_have_count(0)   # a failed paper is not opened by itself
    expect(page.locator("#q")).to_be_disabled()
    assert watched == []


def test_a_paper_that_is_being_read_is_listed_once_it_is_ready(page, start_tutor, tmp_path, watched):
    from conftest import make_pdf
    import library
    lib = library.Library(tmp_path / "library")
    lib.add_pdf(make_pdf(["A page of text."]), "slow one.pdf")   # parsed by the server's worker
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator('.paper[data-state="ready"]')).to_have_count(1, timeout=15000)   # the page asks again while papers are being read
    expect(page.locator(".paper .ptitle")).to_have_text("slow one")   # no title found in the PDF: the file name
    expect(page.locator("#libnote")).to_have_text("")
    assert watched == []


def test_ask_a_question_and_see_the_streamed_answer_and_tool_log(page, tutor_server, engine, watched):
    engine.script(
        call("search", query="scaled sum"),
        say("The estimate uses a **scaled sum** (Sec 3.2) with $q^2$ in the numerator. "
            "It reaches 2.7% error, not 99.9%.", chunk_words=2, delay=0.02))
    open_ready(page, tutor_server)
    page.fill("#q", "Why a scaled sum?")
    page.press("#q", "Enter")

    expect(page.locator(".msg.user")).to_have_text("Why a scaled sum?")
    bot = page.locator(".msg.bot")
    expect(bot).to_contain_text("The estimate uses a scaled sum (Sec 3.2)")
    expect(bot.locator("strong")).to_have_text("scaled sum")          # markdown rendered
    expect(bot.locator(".katex")).to_have_count(1)                       # math rendered
    expect(bot.locator("u.unv")).to_have_text("99.9%")                   # the invented number is underlined
    expect(bot.locator("u.unv")).to_have_count(1)                        # and 2.7% (in the notes) is not
    expect(bot.locator(".chip")).to_have_text("search(scaled sum)")   # tool chip

    page.click("#tab-ctx")   # the context panel is reached from the chat
    panel = page.locator("#panel")
    expect(panel).to_be_visible()
    expect(panel).to_contain_text("What the model sees")
    expect(panel).not_to_contain_text("Qwen")
    expect(panel).to_contain_text("Tool calls (1)")
    expect(panel.locator("details summary")).to_contain_text("search")
    panel.locator("details summary").click()
    expect(panel.locator("details pre")).to_contain_text("scaled sum")   # the tool result is inspectable
    expect(panel.locator("tr.missing").first).to_contain_text("MISSING")    # absent notes files are called out
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []


def test_an_engine_error_is_shown_not_swallowed(page, tutor_server, engine, watched):
    engine.script(Turn(status=500, body="model crashed"))
    open_ready(page, tutor_server)
    page.fill("#q", "hello")
    page.press("#q", "Enter")
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []   # the engine's 500 reaches the page as an error event, not as a browser-level failure


def test_a_question_sent_before_the_paper_list_loads_is_sent_once_a_paper_is_open(page, tutor_server, engine):
    engine.script(say("Early answer."))
    held = []
    page.route("**/api/papers", lambda route: held.append(route))   # hold the list until after the early Enter
    page.goto(tutor_server.base)
    page.fill("#q", "too early?")
    page.press("#q", "Enter")   # the only Enter: the page must send the question by itself
    page.wait_for_function("() => document.getElementById('chat-reason').textContent.includes('still loading')")
    assert held, "the page never asked for /api/papers"
    held[0].continue_()
    expect(page.locator(".msg.bot")).to_contain_text("Early answer.")
    expect(page.locator(".msg.user")).to_have_count(1)
    expect(page.locator("#q")).to_have_value("")
    expect(page.locator("#send")).to_be_enabled()   # the turn has ended
    assert page.locator(".msg.err").count() == 0


def test_a_question_sent_before_the_list_loads_stays_in_the_box_when_there_is_no_paper(page, start_tutor, tmp_path):
    srv = start_tutor(data=tmp_path)
    held = []
    page.route("**/api/papers", lambda route: held.append(route))
    page.goto(srv.base)
    page.fill("#q", "too early?")
    page.press("#q", "Enter")
    page.wait_for_function("() => document.getElementById('chat-reason').textContent.includes('still loading')")
    held[0].continue_()
    expect(page.locator("#chat-reason")).to_contain_text("Open a paper")
    expect(page.locator("#q")).to_have_value("too early?")
    assert page.locator(".msg.user").count() == 0
