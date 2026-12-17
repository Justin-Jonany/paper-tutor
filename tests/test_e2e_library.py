"""The library panel in the real page: states, adding files and arXiv ids, deleting, opening, and untrusted names."""
import json
import re

import pytest
from playwright.sync_api import expect

from conftest import drop_files, make_doc_pdf, make_package, make_pdf

pytestmark = pytest.mark.e2e


def entry(pid, title, state="ready", **kw):
    return {"id": pid, "title": title, "state": state, "progress": None, "error": None, "pages": 4, "low_quality": False,
            "flagged_pages": 0, "source": "upload", "added": "2026-01-01T00:00:00+00:00", **kw}


def script_list(page, *lists):
    """Answer GET /api/papers with these lists in turn (the last one repeats); returns the list of GET times."""
    calls = []

    def handle(route):
        if route.request.method != "GET":
            return route.continue_()
        calls.append(1)
        route.fulfill(json=lists[min(len(calls), len(lists)) - 1])
    page.route("**/api/papers", handle)
    return calls


def stub_pdfs(page):
    """Scripted lists name papers the server does not have. The page opens the first ready one by itself, and the 404 it
    gets would land in `watched` only when the test is slow enough to still be running: answer it with a real PDF."""
    pdf = make_pdf()
    page.route("**/api/papers/*/pdf", lambda route: route.fulfill(body=pdf, content_type="application/pdf"))


def row(page, title):
    return page.locator(".paper", has_text=title)


@pytest.fixture
def empty_server(start_tutor, tmp_path):
    return start_tutor(data=tmp_path)


def test_every_state_is_shown_the_way_it_is(page, tutor_server, watched):
    stub_pdfs(page)
    script_list(page, [
        entry("q", "Queued one", "queued", pages=None),
        entry("p", "Parsing one", "parsing", pages=None, progress={"done": 12, "total": 40}),
        entry("r", "Ready one", "ready", pages=9),
        entry("f", "Failed one", "failed", pages=None, error="the PDF is encrypted"),
        entry("l", "Poor text one", "ready", low_quality=True, flagged_pages=3),
        entry("o", "One flagged page", "ready", flagged_pages=1),
    ])
    page.route("**/api/papers/r/highlights", lambda route: route.fulfill(json={"highlights": []}))   # the paper the page opens is not on the server
    page.goto(tutor_server.base)
    expect(page.locator(".paper")).to_have_count(6)
    expect(row(page, "Queued one")).to_have_attribute("data-state", "queued")
    expect(row(page, "Queued one")).to_contain_text("Queued")
    p = row(page, "Parsing one")
    expect(p).to_have_attribute("data-state", "parsing")
    expect(p.locator(".pprog")).to_have_text("12 of 40 pages")
    assert re.search(r"width:\s*30(\.0)?%", p.locator(".bar i").get_attribute("style"))
    expect(row(page, "Ready one")).to_contain_text("Ready")
    expect(row(page, "Ready one")).to_contain_text("9 pages")
    f = row(page, "Failed one")
    expect(f).to_have_attribute("data-state", "failed")
    expect(f.locator(".perr")).to_have_text("the PDF is encrypted")
    expect(row(page, "Poor text one").locator(".badge")).to_have_text("low-quality text")
    expect(row(page, "Poor text one").locator(".pnote")).to_have_text("3 pages may be misread (equations or layout)")
    expect(row(page, "One flagged page").locator(".pnote")).to_have_text("1 page may be misread (equations or layout)")
    expect(row(page, "Ready one").locator(".badge, .pnote")).to_have_count(0)
    assert watched == []


def test_the_list_is_polled_while_a_paper_is_being_read_and_then_stops(page, tutor_server, watched):
    stub_pdfs(page)
    calls = script_list(page,
                        [entry("p", "Slow one", "parsing", pages=None, progress={"done": 5, "total": 20})],
                        [entry("p", "Slow one", "parsing", pages=None, progress={"done": 15, "total": 20})],
                        [entry("p", "Slow one", "ready", pages=20)])
    page.goto(tutor_server.base)
    expect(row(page, "Slow one").locator(".pprog")).to_have_text("5 of 20 pages")
    expect(row(page, "Slow one").locator(".pprog")).to_have_text("15 of 20 pages", timeout=6000)
    expect(row(page, "Slow one")).to_have_attribute("data-state", "ready", timeout=6000)
    n = len(calls)
    page.wait_for_timeout(3500)   # more than two polling periods
    assert len(calls) == n, "the page kept asking after nothing was left to read"
    assert watched == []


def test_a_title_being_typed_in_the_rename_box_survives_the_list_redrawing_on_a_poll(page, tutor_server, watched):
    stub_pdfs(page)
    page.route("**/api/papers/r/highlights", lambda route: route.fulfill(json={"highlights": []}))
    ready = entry("r", "Ready one")
    script_list(page,
                [ready, entry("p", "Slow one", "parsing", pages=None, progress={"done": 5, "total": 20})],
                [ready, entry("p", "Slow one", "parsing", pages=None, progress={"done": 15, "total": 20})],
                [ready, entry("p", "Slow one", "ready", pages=20)])
    page.goto(tutor_server.base)
    expect(row(page, "Slow one").locator(".pprog")).to_have_text("5 of 20 pages")
    page.locator('.paper[data-id="r"] .ren').click()
    box = page.locator(".rename-in")
    expect(box).to_be_focused()
    box.press_sequentially("my own title")
    for key in ["Home"] + ["ArrowRight"] * 2:
        box.press(key)
    expect(row(page, "Slow one").locator(".pprog")).to_have_text("15 of 20 pages", timeout=6000)   # the list was redrawn
    expect(row(page, "Slow one")).to_have_attribute("data-state", "ready", timeout=6000)             # and again
    expect(box).to_have_value("my own title")
    expect(box).to_be_focused()
    assert box.evaluate("(e) => [e.selectionStart, e.selectionEnd]") == [2, 2]
    assert watched == []


def test_the_could_not_reach_note_goes_when_the_server_answers_again_with_the_same_list(page, tutor_server):
    queued = [entry("kiln-log", "Kiln log", state="queued")]   # a queued paper keeps the list polling
    calls = []

    def handle(route):
        if route.request.method != "GET":
            return route.continue_()
        calls.append(1)
        if len(calls) == 2:
            return route.fulfill(status=500, json={"error": "down"})
        route.fulfill(json=queued)
    page.route("**/api/papers", handle)
    page.goto(tutor_server.base)
    expect(page.locator("#libnote")).to_contain_text("Could not reach the server")
    expect(page.locator("#libnote")).to_have_text("", timeout=10000)   # the next poll succeeded with an unchanged list
    assert len(calls) >= 3


def test_a_dropped_link_or_text_is_cancelled_everywhere_except_in_a_text_field(page, tutor_server, watched):
    page.goto(tutor_server.base)
    expect(page.locator(".paper")).to_have_count(1)
    # Until PDF.js has drawn its first page it has document-level drag listeners that throw "this[#Z] is not iterable" for any
    # dragged data (its editor types are registered with the first page); that is PDF.js's, not what this test checks.
    expect(page.locator('.page[data-page-number="1"] canvas')).to_be_visible()
    probe = """([sel, type]) => { const dt = new DataTransfer(); dt.setData('text/uri-list', 'https://kiln.test/');
      const e = new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true });
      document.querySelector(sel).dispatchEvent(e); return e.defaultPrevented; }"""
    for sel in ("#library", "#reader", "#log"):
        for kind in ("dragover", "drop"):
            assert page.evaluate(probe, [sel, kind]), (sel, kind)   # else the browser would leave the page
    assert not page.evaluate(probe, ["#q", "drop"])   # text dropped into the box is wanted
    assert watched == []


def test_a_paper_that_is_still_being_read_opens_in_the_viewer_with_the_chat_off(page, viewer_like, watched):
    srv, pid = viewer_like
    real = [e for e in json.loads(page.request.get(srv.base + "/api/papers").text())]
    parsing = [{**e, "state": "parsing", "progress": {"done": 1, "total": 9}} for e in real]
    script_list(page, parsing)
    page.goto(srv.base)
    expect(row(page, "Being read")).to_have_attribute("data-state", "parsing")
    expect(page.locator("#chat-reason")).to_contain_text("Open a paper")   # nothing is opened by itself until a paper is ready
    row(page, "Being read").locator(".open").click()
    expect(page.locator("#v-pages")).to_have_text("/ 6")
    expect(page.locator('.page[data-page-number="1"] canvas')).to_be_visible()
    expect(page.locator("#q")).to_be_disabled()
    expect(page.locator("#send")).to_be_disabled()
    expect(page.locator("#chat-reason")).to_contain_text("still being read")
    expect(page.locator("#q")).to_have_attribute("placeholder", re.compile("still being read"))
    assert watched == []


@pytest.fixture
def viewer_like(start_tutor, tmp_path):
    make_package(tmp_path / "library", "reading", None, title="Being read", pdf=make_doc_pdf(6))
    return start_tutor(data=tmp_path), "reading"


def test_deleting_asks_first_and_removes_the_paper(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", "keep-me", None, title="Keep me", pdf=make_doc_pdf(2))
    make_package(tmp_path / "library", "doomed", None, title="Doomed", pdf=make_doc_pdf(2))
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator(".paper")).to_have_count(2)
    row(page, "Doomed").locator(".del").click()
    expect(row(page, "Doomed").locator(".confirm")).to_contain_text("Delete this paper")
    assert srv.get("/api/papers/doomed/pdf")[0] == 200   # nothing deleted by merely asking
    row(page, "Doomed").locator(".confirm button", has_text="Cancel").click()
    expect(row(page, "Doomed").locator(".confirm")).to_have_count(0)
    expect(page.locator(".paper")).to_have_count(2)
    row(page, "Doomed").locator(".del").click()
    row(page, "Doomed").locator(".confirm .danger").click()
    expect(page.locator(".paper")).to_have_count(1)
    expect(row(page, "Keep me")).to_be_visible()
    assert srv.get("/api/papers/doomed/pdf")[0] == 404
    assert not (tmp_path / "library" / "doomed").exists()
    assert watched == []


def test_deleting_the_open_paper_empties_the_viewer_and_its_chat(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", "only", None, title="Only paper", pdf=make_doc_pdf(2))
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#v-pages")).to_have_text("/ 2")
    row(page, "Only paper").locator(".del").click()
    row(page, "Only paper").locator(".confirm .danger").click()
    expect(page.locator(".paper")).to_have_count(0)
    expect(page.locator("#vempty")).to_be_visible()
    expect(page.locator("#v-next")).to_be_disabled()
    expect(page.locator("#chat-reason")).to_contain_text("Open a paper")
    expect(page.locator("#libnote")).to_contain_text("No papers yet")
    assert watched == []


def test_the_paper_read_last_reopens_after_a_reload(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", "aaa", None, title="Aaa", pdf=make_doc_pdf(2))
    make_package(tmp_path / "library", "bbb", None, title="Bbb", pdf=make_doc_pdf(3))
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator("#v-next")).to_be_enabled()
    row(page, "Bbb").locator(".open").click()
    expect(page.locator("#v-pages")).to_have_text("/ 3")
    page.reload()
    expect(page.locator(".paper[aria-current] .ptitle")).to_have_text("Bbb")
    expect(page.locator("#v-pages")).to_have_text("/ 3")
    row(page, "Aaa").locator(".open").click()
    expect(page.locator("#v-pages")).to_have_text("/ 2")
    expect(page.locator('.page[data-page-number="1"] canvas')).to_be_visible()   # not mid-download when the page reloads
    page.reload()
    expect(page.locator(".paper[aria-current] .ptitle")).to_have_text("Aaa")
    assert watched == []


# ---- adding ------------------------------------------------------------------------
def test_ten_pdfs_dropped_at_once_all_become_ready_and_are_sent_a_few_at_a_time(page, empty_server, watched):
    page.goto(empty_server.base)
    expect(page.locator("#libnote")).to_contain_text("No papers yet")
    in_flight, peak = [0], [0]

    def started(r):
        if r.method == "POST" and "/api/papers?" in r.url:
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])

    def finished(r):
        if r.method == "POST" and "/api/papers?" in r.url:
            in_flight[0] -= 1
    page.on("request", started)
    page.on("requestfinished", finished)
    page.on("requestfailed", finished)
    files = [(f"note-{i}.pdf", make_pdf([f"Invented tide table number {i}"])) for i in range(10)]
    drop_files(page, files)
    expect(page.locator("#results li.ok")).to_have_count(10)
    expect(page.locator("#results li", has_text="note-3.pdf: added")).to_have_count(1)
    expect(page.locator('.paper[data-state="ready"]')).to_have_count(10, timeout=60000)
    assert 1 <= peak[0] <= 3, peak
    assert watched == []


def test_a_batch_with_a_broken_file_and_a_duplicate_reports_each_and_continues(page, empty_server, watched):
    one = make_pdf(["First invented sheet"])
    page.goto(empty_server.base)
    drop_files(page, [("first.pdf", one)])
    expect(page.locator("#results li", has_text="first.pdf: added")).to_have_count(1)
    page.click("#clear-results")
    expect(page.locator("#results li")).to_have_count(0)
    drop_files(page, [("again.pdf", one), ("broken.pdf", b"this is certainly not a pdf"), ("second.pdf", make_pdf(["Second invented sheet"]))])
    res = page.locator("#results")
    expect(res.locator("li", has_text="again.pdf")).to_have_text("again.pdf: already in the library")
    expect(res.locator("li", has_text="broken.pdf")).to_have_text("broken.pdf: this is not a PDF file (it does not start with %PDF-)")
    expect(res.locator("li", has_text="second.pdf")).to_have_text("second.pdf: added")
    expect(res.locator("li.err")).to_have_count(1)
    expect(page.locator(".paper")).to_have_count(2)   # the duplicate and the broken file added nothing
    # the browser itself logs the one refused upload (HTTP 400); that is its only console entry
    assert len(watched) == 1 and "status of 400" in watched[0], watched


def test_the_file_picker_adds_several_pdfs(page, empty_server, watched):
    page.goto(empty_server.base)
    page.set_input_files("#file", [
        {"name": "p1.pdf", "mimeType": "application/pdf", "buffer": make_pdf(["Picked one"])},
        {"name": "p2.pdf", "mimeType": "application/pdf", "buffer": make_pdf(["Picked two"])}])
    expect(page.locator("#results li.ok")).to_have_count(2)
    expect(page.locator(".paper")).to_have_count(2)
    assert watched == []


def test_arxiv_ids_are_cleaned_sent_together_and_each_gets_its_own_line(page, empty_server, watched):
    sent = []

    def arxiv(route):
        body = json.loads(route.request.post_data)
        sent.append(body["ids"])
        route.fulfill(json={"results": [
            {"id": "2401.00001v2", "added": entry("2401.00001v2", "Good one")},
            {"id": "2402.00002", "error": "arxiv.org has no paper 2402.00002"},
            {"id": "2403.00003", "added": {**entry("2403.00003", "Had it"), "duplicate": True}}]})
    page.route("**/api/papers/arxiv", arxiv)
    page.goto(empty_server.base)
    page.fill("#arxiv-ids", "arXiv:2401.00001v2, https://arxiv.org/abs/2402.00002\n2403.00003.pdf  2403.00003")
    page.click("#arxiv-add")
    res = page.locator("#results")
    expect(res.locator("li")).to_have_count(3)
    expect(res.locator("li", has_text="2401.00001v2")).to_have_text("2401.00001v2: added")
    expect(res.locator("li", has_text="2402.00002")).to_have_text("2402.00002: arxiv.org has no paper 2402.00002")
    expect(res.locator("li.err")).to_have_count(1)
    expect(res.locator("li", has_text="2403.00003")).to_have_text("2403.00003: already in the library")
    assert sent == [["2401.00001v2", "2402.00002", "2403.00003"]]   # prefixes, links and .pdf stripped; the repeat dropped
    expect(page.locator("#arxiv-ids")).to_have_value("")
    assert watched == []


def test_an_arxiv_request_that_fails_as_a_whole_is_reported_for_every_id(page, empty_server, watched):
    page.route("**/api/papers/arxiv", lambda route: route.fulfill(status=400, json={"error": "expected a list of ids"}))
    page.goto(empty_server.base)
    page.fill("#arxiv-ids", "2401.00001 2402.00002")
    page.click("#arxiv-add")
    expect(page.locator("#results li.err")).to_have_count(2)
    expect(page.locator("#results li").first).to_have_text("2401.00001: expected a list of ids")
    assert len(watched) == 1 and "status of 400" in watched[0], watched   # the browser's own log of the refused request


def test_a_bad_arxiv_id_gets_the_servers_message_without_any_download(page, empty_server, watched):
    page.goto(empty_server.base)
    page.fill("#arxiv-ids", "not-an-id")   # refused by the server before it would touch the network
    page.click("#arxiv-add")
    expect(page.locator("#results li.err")).to_have_text("not-an-id: not an arXiv id: 'not-an-id'")
    assert watched == []


# ---- untrusted text ------------------------------------------------------------------------
def test_titles_file_names_and_messages_are_shown_as_text_and_nothing_runs(page, empty_server, watched):
    evil_name = '<img src=x onerror="window.__pwned=1">'
    requests, dialogs = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    page.goto(empty_server.base)
    drop_files(page, [(evil_name + ".pdf", make_pdf(["Harmless invented text"])), ("<script>window.__pwned=2</script>.pdf", b"nope")])
    expect(page.locator("#results li", has_text="__pwned=1")).to_have_text(evil_name + ".pdf: added")
    expect(page.locator("#results li.err")).to_contain_text("<script>window.__pwned=2</script>.pdf: this is not a PDF")
    expect(page.locator(".ptitle")).to_have_text(evil_name)
    expect(page.locator("#library img, #library script")).to_have_count(0)
    assert page.evaluate("window.__pwned") is None
    # titles, errors and names that come from the server's list are text too
    script_list(page, [entry("x1", "<script>window.__pwned=3</script>Title", "failed", error='<img src=x onerror="window.__pwned=4"> bad'),
                       entry("x2", '"><img src=x onerror=alert(1)>', "ready")])
    page.reload()
    expect(page.locator(".paper")).to_have_count(2)
    expect(page.locator(".ptitle").first).to_have_text("<script>window.__pwned=3</script>Title")
    expect(page.locator(".perr")).to_have_text('<img src=x onerror="window.__pwned=4"> bad')
    expect(page.locator("#library img, #library script, #chat-title img")).to_have_count(0)
    page.locator(".paper").nth(1).locator(".open").click()
    expect(page.locator("#chat-title")).to_have_text('"><img src=x onerror=alert(1)>')
    page.locator(".paper").nth(1).locator(".del").click()
    expect(page.locator(".confirm")).to_have_count(1)
    assert page.evaluate("window.__pwned") is None
    assert dialogs == []
    assert not [u for u in requests if u.rstrip("/").endswith("/x")], requests
