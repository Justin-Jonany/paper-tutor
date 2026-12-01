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


def test_page_loads_and_shows_the_engine_and_papers(page, tutor_server, watched):
    page.goto(tutor_server.base)
    expect(page).to_have_title("Paper tutor")
    expect(page.locator("#engine")).to_contain_text("ok, context")
    expect(page.locator("#paper option")).to_have_count(3)
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator("#stop")).to_be_disabled()
    assert watched == []


def test_ask_a_question_and_see_the_streamed_answer_and_tool_log(page, tutor_server, engine, watched):
    engine.script(
        call("search", query="harmonic mean"),
        say("The estimate uses a **harmonic mean** (Sec 3.2) with $m^2$ in the numerator. "
            "It reaches 2.7% error, not 99.9%.", chunk_words=2, delay=0.02))
    page.goto(tutor_server.base)
    page.fill("#q", "Why a harmonic mean?")
    page.press("#q", "Enter")

    expect(page.locator(".msg.user")).to_have_text("Why a harmonic mean?")
    bot = page.locator(".msg.bot")
    expect(bot).to_contain_text("The estimate uses a harmonic mean (Sec 3.2)")
    expect(bot.locator("strong")).to_have_text("harmonic mean")          # markdown rendered
    expect(bot.locator(".katex")).to_have_count(1)                       # math rendered
    expect(bot.locator("u.unv")).to_have_text("99.9%")                   # the invented number is underlined
    expect(bot.locator("u.unv")).to_have_count(1)                        # and 2.7% (in the notes) is not
    expect(bot.locator(".chip")).to_have_text("search(harmonic mean)")   # tool chip

    panel = page.locator("#panel")
    expect(panel).to_contain_text("What Qwen sees")
    expect(panel).to_contain_text("Tool calls (1)")
    expect(panel.locator("details summary")).to_contain_text("search")
    panel.locator("details summary").click()
    expect(panel.locator("details pre")).to_contain_text("harmonic mean")   # the tool result is inspectable
    expect(panel.locator("tr.missing").first).to_contain_text("MISSING")    # absent profile files are called out
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []


def test_an_engine_error_is_shown_not_swallowed(page, tutor_server, engine, watched):
    engine.script(Turn(status=500, body="model crashed"))
    page.goto(tutor_server.base)
    page.fill("#q", "hello")
    page.press("#q", "Enter")
    expect(page.locator(".msg.err")).to_contain_text("HTTP 500")
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []   # the engine's 500 reaches the page as an error event, not as a browser-level failure
