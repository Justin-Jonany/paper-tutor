"""The PDF viewer in the real page: opening, scrolling, zoom, search, a 250-page file, and no outside requests."""
import re

import pytest
from playwright.sync_api import expect

from conftest import make_doc_pdf, make_package

pytestmark = pytest.mark.e2e

TOC = [[1, "Preparing the clay", 1], [2, "Wedging", 2], [1, "Glazing", 12], [1, "Firing", 20]]


@pytest.fixture(scope="session")
def viewer_server(start_tutor, tmp_path_factory):
    """A library of two papers that are only PDFs (ready, but never parsed: the chat is not used here)."""
    d = tmp_path_factory.mktemp("viewer_data")
    make_package(d / "library", "kiln-log", None, title="Kiln log", pages=30,
                 pdf=make_doc_pdf(30, marks={12: "The celadon glaze crawled at the rim."}, toc=TOC, link=(1, 17)))
    make_package(d / "library", "big-log", None, title="Big log", pages=250,
                 pdf=make_doc_pdf(250, marks={200: "Entry for the tessellate vase."}, title="Big log"))
    return start_tutor(data=d)


LOCAL = re.compile(r"^https?://(?!(127\.0\.0\.1|localhost)[:/])")


@pytest.fixture
def offline(page):
    """Every request to a host that is not this machine is aborted and recorded; the list must stay empty."""
    seen = []
    page.route(LOCAL, lambda route: (seen.append(route.request.url), route.abort()))
    return seen


def open_paper(page, srv, title):
    page.goto(srv.base)
    expect(page.locator("#v-next")).to_be_enabled()   # the paper opened by itself is laid out: switching now cancels no download
    page.locator(".paper", has_text=title).locator(".open").click()
    expect(page.locator(".paper[aria-current] .ptitle")).to_have_text(title)
    expect(page.locator("#v-next")).to_be_enabled()


def canvases(page):
    return page.locator("#viewer canvas").count()


def current_page(page):
    return int(page.input_value("#v-page"))


def test_a_pdf_opens_scrolls_zooms_and_searches_with_the_network_blocked(page, viewer_server, offline, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    expect(page.locator('.page[data-page-number="1"] canvas')).to_be_visible()
    expect(page.locator('.page[data-page-number="1"] .textLayer')).to_contain_text("Kiln log, page 1")
    assert current_page(page) == 1

    # scrolling moves on to the next pages, and the page box follows
    page.locator("#vcontainer").evaluate("el => el.scrollTop = el.scrollHeight / 3")
    expect(page.locator("#v-page")).not_to_have_value("1")
    assert current_page(page) > 3
    page.click("#v-prev")
    page.click("#v-next")

    # zoom: the page gets wider, the menu follows, and fit-width brings it back
    before = page.locator('.page[data-page-number="1"]').bounding_box()["width"]
    page.click("#v-zin")
    expect(page.locator("#v-zoom option:checked")).not_to_contain_text("Fit width")
    page.wait_for_function("(w) => document.querySelector('.page').getBoundingClientRect().width > w + 20", arg=before)
    page.click("#v-fit")
    expect(page.locator("#v-zoom option:checked")).to_contain_text("Fit width")

    # search: a word that is only on page 12
    page.click("#v-find-toggle")
    page.fill("#v-q", "celadon")
    page.press("#v-q", "Enter")
    expect(page.locator("#v-count")).to_have_text("1 of 1")
    expect(page.locator("#viewer .textLayer .highlight")).to_have_count(1)
    expect(page.locator("#viewer .textLayer .highlight.selected")).to_have_text("celadon")
    assert current_page(page) == 12
    page.fill("#v-q", "no-such-word-anywhere")
    expect(page.locator("#v-count")).to_have_text("Not found")
    assert page.workers, "PDF.js should run in its worker"
    assert offline == []
    assert watched == []


def test_text_can_be_selected(page, viewer_server, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    line = page.locator('.page[data-page-number="1"] .textLayer span', has_text="Firing 1.0")
    expect(line).to_be_visible()
    line.click(click_count=3)
    assert "Firing 1.0" in page.evaluate("window.getSelection().toString()")
    assert watched == []


def test_an_internal_link_jumps_to_its_page(page, viewer_server, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    page.locator('.page[data-page-number="1"] .linkAnnotation a').click()   # a real click: nothing may cover the link
    expect(page.locator("#v-page")).to_have_value("17")
    assert watched == []


def test_search_counts_matches_steps_through_them_and_clears(page, viewer_server, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    page.keyboard.press("Control+f")   # the reader's own find box, not the browser's
    expect(page.locator("#vfind")).to_be_visible()
    page.fill("#v-q", "glaze matured")
    expect(page.locator("#v-count")).to_have_text(re.compile(r"1 of 180"))   # 6 lines on each of 30 pages
    page.click("#v-fnext")
    expect(page.locator("#v-count")).to_have_text(re.compile(r"2 of 180"))
    page.click("#v-fprev")
    page.click("#v-fprev")
    expect(page.locator("#v-count")).to_have_text(re.compile(r"180 of 180"))   # wraps round
    page.uncheck("#v-hl")
    expect(page.locator("#viewer .textLayer .highlight:not(.selected)")).to_have_count(0)
    page.press("#v-q", "Escape")
    expect(page.locator("#vfind")).to_be_hidden()
    expect(page.locator("#viewer .textLayer .highlight")).to_have_count(0)
    assert watched == []


def test_the_outline_tab_appears_only_when_the_pdf_has_one_and_jumps(page, viewer_server, watched):
    open_paper(page, viewer_server, "Big log")   # no outline
    expect(page.locator("#v-pages")).to_have_text("/ 250")
    expect(page.locator("#v-outline")).to_be_hidden()
    page.locator(".paper", has_text="Kiln log").locator(".open").click()
    expect(page.locator("#v-outline")).to_be_visible()
    page.click("#v-outline")
    expect(page.locator("#voutline")).to_contain_text("Preparing the clay")
    page.locator("#voutline .olink", has_text="Glazing").click()
    expect(page.locator("#v-page")).to_have_value("12")
    assert watched == []


def test_page_and_zoom_are_remembered_per_paper(page, viewer_server, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    page.fill("#v-page", "9")
    page.press("#v-page", "Enter")
    expect(page.locator('.page[data-page-number="9"] canvas')).to_be_in_viewport()   # scrolled there and drawn
    page.select_option("#v-zoom", "1.5")
    expect(page.locator("#v-zoom option:checked")).to_have_text("150%")
    # the viewer saves a moment after the last change
    page.wait_for_function("""() => { try { const v = JSON.parse(localStorage.getItem('pt.view.kiln-log'));
      return v && v.page === 9 && v.zoom === '1.5'; } catch { return false; } }""")
    page.reload()
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    expect(page.locator("#v-page")).to_have_value("9")
    expect(page.locator("#v-zoom option:checked")).to_have_text("150%")
    page.locator(".paper", has_text="Big log").locator(".open").click()   # another paper starts at its own top
    expect(page.locator("#v-pages")).to_have_text("/ 250")
    assert current_page(page) == 1
    assert watched == []


def on_page(page, n):
    """The viewer shows page n, has scrolled to it and has stopped moving. PDF.js reports the new page number the moment it
    is asked to move, scrolls a little later and only then updates the position it zooms around: under load a zoom
    pressed in between jumps back to the old page."""
    expect(page.locator("#v-page")).to_have_value(str(n))
    page.wait_for_function("""async (n) => {
      const c = document.getElementById("vcontainer");
      const near = () => {
        const top = document.querySelector(`.page[data-page-number="${n}"]`)?.getBoundingClientRect().top;
        return top !== undefined && Math.abs(top - c.getBoundingClientRect().top) < 30;
      };
      let at = c.scrollTop, calm = 0;
      while (calm < 6) {   // six quiet 50 ms steps in a row
        await new Promise((r) => setTimeout(r, 50));
        calm = c.scrollTop === at && near() ? calm + 1 : 0;
        at = c.scrollTop;
      }
      return true;
    }""", arg=n)


def test_keyboard_shortcuts_page_and_zoom_only_while_reading(page, viewer_server, watched):
    open_paper(page, viewer_server, "Kiln log")
    expect(page.locator("#v-pages")).to_have_text("/ 30")
    page.locator("#vcontainer").focus()
    page.keyboard.press("n")
    on_page(page, 2)
    page.keyboard.press("p")
    on_page(page, 1)
    page.keyboard.press("End")
    on_page(page, 30)
    page.keyboard.press("Home")
    on_page(page, 1)
    page.keyboard.press("+")
    expect(page.locator("#v-zoom option:checked")).not_to_contain_text("Fit width")
    on_page(page, 1)
    page.keyboard.press("0")
    expect(page.locator("#v-zoom option:checked")).to_contain_text("Fit width")
    on_page(page, 1)
    page.fill("#q", "")
    page.locator("#q").focus()
    page.keyboard.type("nnp")   # typing in the chat box never turns pages
    expect(page.locator("#q")).to_have_value("nnp")   # the keys arrived, so a page turn would have started by now
    page.wait_for_timeout(500)   # nothing to wait on when nothing should happen
    on_page(page, 1)
    assert watched == []


@pytest.mark.slow
def test_a_250_page_pdf_renders_only_the_pages_near_the_reader(page, viewer_server, offline, watched):
    open_paper(page, viewer_server, "Big log")
    expect(page.locator("#v-pages")).to_have_text("/ 250")
    page.fill("#v-page", "200")
    page.press("#v-page", "Enter")
    expect(page.locator('.page[data-page-number="200"] canvas')).to_be_visible(timeout=5000)
    expect(page.locator('.page[data-page-number="200"] .textLayer')).to_contain_text("tessellate", timeout=5000)
    assert 0 < canvases(page) < 40, canvases(page)   # lazily rendered: nowhere near 250
    for target in (10, 120, 250):
        page.fill("#v-page", str(target))
        page.press("#v-page", "Enter")
        expect(page.locator(f'.page[data-page-number="{target}"] canvas')).to_be_visible(timeout=5000)
        assert canvases(page) < 40, canvases(page)
    page.click("#v-find-toggle")
    page.fill("#v-q", "tessellate")
    page.press("#v-q", "Enter")
    expect(page.locator("#v-count")).to_have_text("1 of 1", timeout=10000)
    assert current_page(page) == 200
    assert offline == []
    assert watched == []


def test_a_pdf_that_cannot_be_read_says_so_and_the_page_keeps_working(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", "bad-pdf", None, title="Bad file", pdf=b"%PDF-1.4\nthis is not a real pdf\n")
    make_package(tmp_path / "library", "good-pdf", None, title="Good file", pdf=make_doc_pdf(3))
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    page.locator(".paper", has_text="Bad file").locator(".open").click()
    expect(page.locator("#vmsg")).to_contain_text("could not be shown")
    expect(page.locator("#vmsg button")).to_have_text("Try again")
    expect(page.locator("#v-next")).to_be_disabled()
    page.locator(".paper", has_text="Good file").locator(".open").click()   # another paper opens normally
    expect(page.locator("#vmsg")).to_be_hidden()
    expect(page.locator("#v-pages")).to_have_text("/ 3")
    assert watched == []   # the failure is shown on the page, not as a console error
