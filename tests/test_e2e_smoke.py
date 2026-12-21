"""Browser smoke test: the real page, the real tutor.py, the fake engine."""
import pytest
from playwright.sync_api import expect

from fake_engine import Turn, call, say

pytestmark = pytest.mark.e2e


@pytest.fixture
def watched(page):
    """Collect everything the page logs as an error, including blocked requests and uncaught exceptions."""
    problems = []
    page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    return problems


def open_ready(page, tutor_server):
    """Open the page and wait until init() has filled the paper list: the select is empty until /api/papers answers."""
    page.goto(tutor_server.base)
    expect(page.locator("#paper option")).to_have_count(3)
    expect(page.locator("#engine")).to_contain_text("ok, context")


def test_page_loads_and_shows_the_engine_and_papers(page, tutor_server, watched):
    open_ready(page, tutor_server)
    expect(page).to_have_title("Paper tutor")
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator("#stop")).to_be_disabled()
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

    panel = page.locator("#panel")
    expect(panel).to_contain_text("What Qwen sees")
    expect(panel).to_contain_text("Tool calls (1)")
    expect(panel.locator("details summary")).to_contain_text("search")
    panel.locator("details summary").click()
    expect(panel.locator("details pre")).to_contain_text("scaled sum")   # the tool result is inspectable
    expect(panel.locator("tr.missing").first).to_contain_text("MISSING")    # absent profile files are called out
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


@pytest.mark.xfail(strict=True, reason="app.js fills the paper select only after /api/papers answers, but the form is "
                   "usable at once; a question sent before that goes out with paper '' and fails with \"unknown paper ''\".")
def test_a_question_sent_before_the_paper_list_loads_is_not_an_error(page, tutor_server, engine):
    engine.script(say("Early answer."))
    held = []
    page.route("**/api/papers", lambda route: held.append(route))   # hold the list until after the early Enter
    page.goto(tutor_server.base)
    page.fill("#q", "too early?")
    page.press("#q", "Enter")
    page.wait_for_timeout(300)   # the early Enter has been handled (sent or ignored) before the list arrives
    assert held, "the page never asked for /api/papers"
    held[0].continue_()
    expect(page.locator("#paper option")).to_have_count(3)
    if page.locator(".msg.user").count() == 0:
        # a fix may ignore Enter until the list is in; the text is then still in the box
        page.press("#q", "Enter")
    expect(page.locator(".msg.user")).to_have_count(1)
    expect(page.locator("#send")).to_be_enabled()   # the turn has ended
    assert page.locator(".msg.err").count() == 0
    expect(page.locator(".msg.bot")).to_contain_text("Early answer.")
