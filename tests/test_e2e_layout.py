"""The three-area layout: dividers, collapsing, remembered sizes, and no sideways page scroll at 1000 and 1600 px."""
import pytest
from playwright.sync_api import expect

from conftest import open_ready
from fake_engine import say

pytestmark = pytest.mark.e2e


def width(page, sel):
    return page.locator(sel).bounding_box()["width"]


def reload_when_idle(page):
    """Reload once PDF.js has drawn the open paper's first page: a reload while it is still fetching aborts its requests,
    and the page's own log (`watched`) records those aborts as failures."""
    expect(page.locator('.page[data-page-number="1"] canvas')).to_be_visible()
    page.reload()


def drag(page, sel, dx):
    box = page.locator(sel).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx / 2, y, steps=4)
    page.mouse.move(x + dx, y, steps=4)
    page.mouse.up()


def no_sideways_scroll(page):
    return page.evaluate("""() => ({
      page: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      chat: document.getElementById('chat').scrollWidth - document.getElementById('chat').clientWidth,
      log: document.getElementById('log').scrollWidth - document.getElementById('log').clientWidth,
      lib: document.getElementById('library').classList.contains('collapsed') ? 0 :
           document.getElementById('library').scrollWidth - document.getElementById('library').clientWidth})""")


def test_dividers_drag_and_double_click_resets(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    open_ready(page, tutor_server)
    lib0, chat0 = width(page, "#library"), width(page, "#chat")
    drag(page, "#div-lib", 80)
    assert abs(width(page, "#library") - (lib0 + 80)) <= 2
    drag(page, "#div-chat", -60)   # dragging the chat divider to the left makes the chat wider
    assert abs(width(page, "#chat") - (chat0 + 60)) <= 2
    assert width(page, "#library") > lib0 + 70
    page.dblclick("#div-lib")
    assert abs(width(page, "#library") - lib0) <= 1
    page.dblclick("#div-chat")
    assert abs(width(page, "#chat") - chat0) <= 1
    # a divider cannot squeeze the PDF away or the side panels to nothing
    drag(page, "#div-chat", -2000)
    assert width(page, "#reader") >= 370
    drag(page, "#div-chat", 4000)
    assert width(page, "#chat") >= 290
    assert all(v <= 0 for v in no_sideways_scroll(page).values())
    assert watched == []


def test_panels_collapse_with_buttons_and_shortcuts_and_come_back(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    open_ready(page, tutor_server)
    reader0 = width(page, "#reader")
    page.click("#toggle-lib")
    expect(page.locator("#library")).to_be_hidden()
    expect(page.locator("#toggle-lib")).to_have_attribute("aria-pressed", "false")
    assert width(page, "#reader") > reader0 + 200
    page.click("#toggle-lib")
    expect(page.locator("#library")).to_be_visible()
    assert abs(width(page, "#reader") - reader0) <= 2
    page.keyboard.press("Alt+2")
    expect(page.locator("#chat")).to_be_hidden()
    expect(page.locator("#div-chat")).to_be_hidden()
    page.keyboard.press("Alt+1")
    expect(page.locator("#library")).to_be_hidden()
    page.keyboard.press("Alt+2")
    page.keyboard.press("Alt+1")
    expect(page.locator("#chat")).to_be_visible()
    expect(page.locator("#library")).to_be_visible()
    assert abs(width(page, "#reader") - reader0) <= 2
    assert all(v <= 0 for v in no_sideways_scroll(page).values())
    assert watched == []


def test_sizes_and_collapsed_states_survive_a_reload(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    open_ready(page, tutor_server)
    drag(page, "#div-lib", 70)
    drag(page, "#div-chat", -40)
    lib, chat = width(page, "#library"), width(page, "#chat")
    reload_when_idle(page)
    expect(page.locator(".paper")).to_have_count(1)
    assert abs(width(page, "#library") - lib) <= 1 and abs(width(page, "#chat") - chat) <= 1
    page.click("#toggle-chat")
    reload_when_idle(page)
    expect(page.locator(".paper")).to_have_count(1)
    expect(page.locator("#chat")).to_be_hidden()
    expect(page.locator("#toggle-chat")).to_have_attribute("aria-pressed", "false")
    assert abs(width(page, "#library") - lib) <= 1
    page.click("#toggle-chat")   # reopening gives back the size it had
    assert abs(width(page, "#chat") - chat) <= 1
    page.click("#toggle-lib")
    reload_when_idle(page)
    expect(page.locator("#library")).to_be_hidden()
    assert watched == []


def test_the_library_collapses_by_itself_on_a_narrow_window(page, tutor_server, watched):
    page.set_viewport_size({"width": 1000, "height": 800})
    open_ready(page, tutor_server)
    expect(page.locator("#library")).to_be_hidden()   # the PDF and the chat keep their room
    assert width(page, "#reader") >= 380 and width(page, "#chat") >= 300
    assert all(v <= 0 for v in no_sideways_scroll(page).values())
    page.click("#toggle-lib")   # the reader may open it anyway; the chat gives way, nothing scrolls sideways
    expect(page.locator("#library")).to_be_visible()
    assert width(page, "#reader") >= 370
    assert all(v <= 0 for v in no_sideways_scroll(page).values())
    page.set_viewport_size({"width": 1600, "height": 800})
    assert width(page, "#library") >= 189
    assert watched == []


def test_the_page_refits_when_the_pdf_pane_changes_width(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    open_ready(page, tutor_server)
    expect(page.locator("#v-next")).to_be_enabled()   # the pages are laid out
    fits = """() => { const c = document.getElementById('vcontainer'), p = document.querySelector('.page');
      return p.getBoundingClientRect().width <= c.clientWidth && c.scrollWidth <= c.clientWidth; }"""
    page_w = "() => document.querySelector('.page').getBoundingClientRect().width"
    wide = page.evaluate(page_w)
    page.set_viewport_size({"width": 1000, "height": 800})   # a window resize: the pane shrinks
    page.wait_for_function(fits)
    narrow = page.evaluate(page_w)
    assert narrow < wide
    page.click("#toggle-chat")   # no window resize at all: only the pane grows
    page.wait_for_function(f"() => ({page_w})() > {narrow} + 100")
    page.wait_for_function(fits)
    assert watched == []


def test_hiding_the_chat_does_not_open_a_library_that_was_closed_for_lack_of_room(page, tutor_server, watched):
    page.set_viewport_size({"width": 900, "height": 800})
    open_ready(page, tutor_server)
    expect(page.locator("#library")).to_be_hidden()
    page.click("#toggle-chat")
    expect(page.locator("#chat")).to_be_hidden()
    expect(page.locator("#library")).to_be_hidden()
    page.click("#toggle-lib")   # the reader can still ask for it
    expect(page.locator("#library")).to_be_visible()
    assert watched == []


def test_stored_sizes_and_flags_that_make_no_sense_are_pulled_back(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    page.add_init_script("""localStorage.setItem('pt.layout', JSON.stringify({lib: -500, chat: 99999, libCollapsed: 'false'}));
      localStorage.setItem('pt.view.2608.26762', JSON.stringify({page: 'x', zoom: 'abc'}));""")
    open_ready(page, tutor_server)
    expect(page.locator("#v-next")).to_be_enabled()
    expect(page.locator("#library")).to_be_visible()
    assert 189 <= width(page, "#library") <= 521
    assert width(page, "#reader") >= 379 and width(page, "#chat") >= 299
    expect(page.locator("#v-page")).to_have_value("1")
    expect(page.locator("#v-zoom option:checked")).to_contain_text("Fit width")
    assert watched == []


def test_alt_digit_shortcuts_are_ignored_while_typing(page, tutor_server, watched):
    page.set_viewport_size({"width": 1600, "height": 900})
    open_ready(page, tutor_server)
    page.focus("#q")
    page.keyboard.press("Alt+1")
    expect(page.locator("#library")).to_be_visible()
    page.locator("#toggle-chat").focus()   # a button, not a text field
    page.keyboard.press("Alt+1")
    expect(page.locator("#library")).to_be_hidden()
    assert watched == []


WIDE_TABLE = "| " + " | ".join(f"column{i}" for i in range(40)) + " |\n| " + " | ".join("---" for _ in range(40)) + " |\n| " + " | ".join(f"value{i}x" for i in range(40)) + " |\n"
LONG_MATH = "$$" + " + ".join(f"a_{{{i}}} x^{{{i}}}" for i in range(120)) + "$$"
INLINE_MATH = "Inline: $" + " + ".join(f"b_{{{i}}}" for i in range(150)) + "$ end."
LONG_CODE = "```\n" + "x = " + " + ".join(f"value_number_{i}" for i in range(80)) + "\n```\n"
LONG_WORD = "https://example.test/" + "segment/" * 40


@pytest.mark.parametrize("w", [1000, 1600])
def test_a_wide_table_long_math_and_long_code_scroll_inside_their_box(page, tutor_server, engine, watched, w):
    page.set_viewport_size({"width": w, "height": 800})
    engine.script(say(f"{WIDE_TABLE}\n{LONG_MATH}\n\n{INLINE_MATH}\n\n{LONG_CODE}\n{LONG_WORD}\n", chunk_words=500))
    open_ready(page, tutor_server)
    page.fill("#q", "show me everything wide")
    page.press("#q", "Enter")
    bot = page.locator(".msg.bot")
    expect(bot.locator("table")).to_have_count(1)
    expect(bot.locator(".katex-display")).to_have_count(1)
    expect(page.locator("#send")).to_be_enabled()
    wide = page.evaluate("""() => {
      const q = (s) => document.querySelector('.msg.bot ' + s);
      return { table: q('table').scrollWidth - q('table').clientWidth, math: q('.katex-display').scrollWidth - q('.katex-display').clientWidth,
               code: q('pre').scrollWidth - q('pre').clientWidth }; }""")
    assert wide["table"] > 0 and wide["math"] > 0 and wide["code"] > 0, wide   # each is wider than its box and scrolls there
    assert all(v <= 0 for v in no_sideways_scroll(page).values()), no_sideways_scroll(page)
    assert width(page, ".msg.bot") <= width(page, "#log")
    assert watched == []
