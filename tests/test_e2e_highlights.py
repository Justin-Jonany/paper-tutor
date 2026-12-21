"""Highlights: saved from the selection menu, drawn over the page, kept across reload and zoom, listed, found, edited, deleted."""
import json

import pytest
from playwright.sync_api import expect

from test_e2e_selection import SEL_ID, make_selection_package, open_pdf, select

pytestmark = pytest.mark.e2e


@pytest.fixture
def hl_srv(start_tutor, tmp_path):
    make_selection_package(tmp_path)
    return start_tutor(data=tmp_path)


def saved(srv):
    return json.loads(srv.get(f"/api/papers/{SEL_ID}/highlights")[1])["highlights"]


def marks(page, n=None):
    sel = ".hl-layer .hl" if n is None else f'.page[data-page-number="{n}"] .hl-layer .hl'
    return page.locator(sel)


def highlight(page, start, end=None):
    select(page, start, end)
    page.click("#selmenu >> text=Highlight")
    expect(page.locator("#selmenu")).to_be_hidden()


# Where a mark lies on its page, as fractions of the page: the same at every zoom.
FRACTION = """(n) => {
  const p = document.querySelector(`#viewer .page[data-page-number="${n}"]`).getBoundingClientRect();
  const r = document.querySelector(`#viewer .page[data-page-number="${n}"] .hl`).getBoundingClientRect();
  return [(r.left - p.left) / p.width, (r.top - p.top) / p.height, r.width / p.width, r.height / p.height];
}"""


def test_highlight_saves_the_selection_and_draws_it_over_the_text(page, hl_srv, watched):
    open_pdf(page, hl_srv)
    highlight(page, (1, "Alpha line one"))
    expect(marks(page, 1)).to_have_count(1)
    (h,) = saved(hl_srv)
    assert (h["page"], h["text"], h["block_id"], h["colour"], h["note"]) == (1, "Alpha line one", "b1", "yellow", "")
    x0, y0, x1, y1 = h["rects"][0]
    assert 60 < x0 < 90 and 80 < y0 < 105 and 100 < x1 < 200 and 95 < y1 < 115   # block units: points from the top-left of the page
    # the mark lies on the words it was made from
    on_text = page.evaluate("""() => {
      const layer = document.querySelector('#viewer .page[data-page-number="1"] .textLayer');
      const w = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
      let r = null;
      for (let n = w.nextNode(); n && !r; n = w.nextNode()) { const i = n.nodeValue.indexOf('Alpha line one'); if (i >= 0) { r = document.createRange(); r.setStart(n, i); r.setEnd(n, i + 14); } }
      const t = r.getBoundingClientRect(), m = document.querySelector('#viewer .hl').getBoundingClientRect();
      const w2 = Math.min(t.right, m.right) - Math.max(t.left, m.left), h2 = Math.min(t.bottom, m.bottom) - Math.max(t.top, m.top);
      return (w2 * h2) / (t.width * t.height);
    }""")
    assert on_text > 0.6, on_text
    assert watched == []


def test_highlights_survive_a_reload_and_zoom_changes(page, hl_srv, watched):
    open_pdf(page, hl_srv)
    highlight(page, (1, "Beta line two"))
    expect(marks(page, 1)).to_have_count(1)
    before = page.evaluate(FRACTION, 1)
    page.select_option("#v-zoom", "1")
    page.wait_for_function("() => document.querySelector('#viewer .page').getBoundingClientRect().width > 700")
    expect(marks(page, 1)).to_have_count(1)   # drawn again once the page has been redrawn at the new zoom
    after = page.evaluate(FRACTION, 1)
    assert all(abs(a - b) < 0.01 for a, b in zip(before, after)), (before, after)
    page.select_option("#v-zoom", "0.5")
    page.wait_for_function("() => document.querySelector('#viewer .page').getBoundingClientRect().width < 450")
    expect(marks(page, 1)).to_have_count(1)
    page.reload()
    expect(page.locator("#v-pages")).to_have_text("/ 2")
    expect(marks(page, 1)).to_have_count(1)
    again = page.evaluate(FRACTION, 1)
    assert all(abs(a - b) < 0.02 for a, b in zip(before, again)), (before, again)
    assert watched == []


def test_highlights_are_listed_and_clicking_one_goes_to_its_page_and_flashes_it(page, hl_srv, watched):
    open_pdf(page, hl_srv)
    highlight(page, (1, "Gamma line three"))
    highlight(page, (2, "Delta opening"))
    expect(page.locator("#stab-marks")).to_have_text("Highlights (2)")
    page.click("#stab-marks")
    items = page.locator("#hl-list li")
    expect(items).to_have_count(2)
    expect(items.nth(0)).to_contain_text("p. 1")
    expect(items.nth(0)).to_contain_text("Gamma line three")
    expect(items.nth(1)).to_contain_text("p. 2")
    expect(items.nth(1)).to_contain_text("Delta opening")
    page.fill("#v-page", "1")
    page.press("#v-page", "Enter")
    page.evaluate("document.getElementById('vcontainer').scrollTop = 0")
    items.nth(1).locator(".hgo").click()
    expect(page.locator("#v-page")).to_have_value("2")
    expect(page.locator(".hl.flash")).not_to_have_count(0)
    box = page.locator('.page[data-page-number="2"] .hl').first.bounding_box()
    view = page.locator("#vcontainer").bounding_box()
    assert view["y"] <= box["y"] <= view["y"] + view["height"]   # it is on screen
    assert watched == []


def test_a_highlight_can_get_a_colour_and_a_note_and_be_deleted(page, hl_srv, watched):
    open_pdf(page, hl_srv)
    highlight(page, (1, "Alpha line one"))
    page.click("#stab-marks")
    item = page.locator("#hl-list li").first
    item.locator("select").select_option("green")
    expect(page.locator(".hl.hl-green")).to_have_count(1)
    assert saved(hl_srv)[0]["colour"] == "green"
    item.locator(".hnote").fill("check this against the log")
    item.locator(".hnote").press("Enter")
    expect(page.locator(".hl").first).to_have_attribute("title", "check this against the log")
    assert saved(hl_srv)[0]["note"] == "check this against the log"
    page.reload()
    page.click("#stab-marks")
    expect(page.locator("#hl-list li .hnote")).to_have_value("check this against the log")
    expect(page.locator(".hl.hl-green")).to_have_count(1)
    page.locator("#hl-list li .hdel").click()
    expect(page.locator("#hl-list li")).to_have_count(0)
    expect(marks(page)).to_have_count(0)
    expect(page.locator("#hl-note")).to_contain_text("No highlights yet")
    assert saved(hl_srv) == []
    assert watched == []


def test_a_highlight_with_a_stored_hex_colour_shows_that_colour_in_the_picker(page, hl_srv, watched):
    c, r = hl_srv.request("POST", f"/api/papers/{SEL_ID}/highlights",
                          {"page": 1, "rects": [[72, 100, 200, 114]], "text": "Alpha line one", "block_id": "b1", "colour": "#12ab9f"})
    assert r.status == 201
    c.close()
    open_pdf(page, hl_srv)
    page.click("#stab-marks")
    expect(page.locator("#hl-list li select")).to_have_value("#12ab9f")
    expect(page.locator("#hl-list li select option:checked")).to_have_text("#12ab9f")
    expect(page.locator(".hl")).to_have_css("background-color", "rgb(18, 171, 159)")
    assert watched == []


def test_keys_that_turn_pages_do_nothing_while_typing_in_a_note_or_the_chat_box(page, hl_srv, watched):
    open_pdf(page, hl_srv)
    highlight(page, (1, "Alpha line one"))
    page.click("#stab-marks")
    page.locator(".hnote").click()
    page.keyboard.type("nnnjj")
    page.locator("#q").click()
    page.keyboard.type("nnnjj")
    expect(page.locator("#v-page")).to_have_value("1")
    assert saved(hl_srv)[0]["note"] == "nnnjj"   # typed into the note (saved on leaving it), not taken as page keys
    assert watched == []


def test_text_from_the_paper_and_notes_stay_text_in_the_list_and_on_the_page(page, hl_srv, watched):
    dialogs = []
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    open_pdf(page, hl_srv)
    page.evaluate("document.querySelector('#viewer .page[data-page-number=\"2\"]').scrollIntoView()")
    highlight(page, (2, "<b>bold</b>"), (2, "& more"))
    page.click("#stab-marks")
    expect(page.locator("#hl-list .htx")).to_have_text("<b>bold</b> <img src=x onerror=window.__pwned=5> & more")
    note = '<img src=x onerror="window.__pwned=6"><script>window.__pwned=7</script>'
    page.locator(".hnote").fill(note)
    page.locator(".hnote").press("Enter")
    expect(page.locator(".hl").first).to_have_attribute("title", note)
    page.reload()
    page.click("#stab-marks")
    expect(page.locator(".hnote")).to_have_value(note)
    expect(page.locator("#pane-marks img, #pane-marks script, #pane-marks b")).to_have_count(0)
    assert page.evaluate("window.__pwned") is None and dialogs == []
