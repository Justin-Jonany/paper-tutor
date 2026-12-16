"""Selecting text or a region of the PDF and sending it to the chat: the exact text, the page and the right block."""
import json
import struct
import threading
import time

import pytest
from playwright.sync_api import expect

from conftest import FIX, make_package
from fake_engine import Turn, say

pytestmark = pytest.mark.e2e

SEL_ID = "kiln-notes"
# Text placed by hand so that the blocks' boxes below match what is on the page. The last line is hostile on purpose.
LINES = {
    1: [("Alpha line one about the kiln schedule.", 100), ("Beta line two about glaze tests.", 124),
        ("Gamma line three on cooling curves.", 190)],
    2: [("Delta opening of the next page.", 100), ("Cone | Hours", 160), ("Cone six | 11", 180), ("Cone nine | 14", 200),
        ("<b>bold</b> <img src=x onerror=window.__pwned=5> & more", 260)],
}


def make_selection_package(root):
    """A two-page PDF and a blocks.json whose boxes are measured from it: two paragraphs on page 1, a paragraph, a
    three-row table and a hostile line on page 2."""
    import pymupdf
    doc = pymupdf.open()
    boxes = {}
    for pn, lines in LINES.items():
        page = doc.new_page()
        for text, y in lines:
            page.insert_text((72, y), text, fontsize=12)
        boxes[pn] = [pymupdf.Rect(page.search_for(t)[0]) for t, _ in lines]
    pdf = doc.tobytes()
    doc.close()

    def union(pn, idx):
        r = boxes[pn][idx[0]]
        for i in idx[1:]:
            r = r | boxes[pn][i]
        return [round(v, 2) for v in (r.x0, r.y0, r.x1, r.y1)]

    def block(bid, typ, pn, idx):
        return {"id": bid, "type": typ, "zone": "body", "section": "s0", "page": pn, "bbox": union(pn, idx),
                "text": "\n".join(LINES[pn][i][0] for i in idx), "label": None, "caption": None, "crop": None, "flags": []}

    data = json.loads((FIX / "synth" / "blocks.json").read_text())
    data.update({"paper_id": SEL_ID, "title": "Kiln notes", "pages": [{"page": 1, "width": 595.0, "height": 842.0}, {"page": 2, "width": 595.0, "height": 842.0}],
                 "sections": [{"id": "s0", "title": "Notes", "level": 1, "zone": "body", "page": 1, "parent": None}],
                 "blocks": [block("b1", "paragraph", 1, [0, 1]), block("b2", "paragraph", 1, [2]), block("b3", "paragraph", 2, [0]),
                            block("b4", "table", 2, [1, 2, 3]), block("b5", "paragraph", 2, [4])]})
    make_package(root / "library", SEL_ID, data, title="Kiln notes", pdf=pdf, pages=2)


@pytest.fixture
def sel_srv(start_tutor, tmp_path):
    make_selection_package(tmp_path)
    return start_tutor(data=tmp_path)


SELECT = """([a, b]) => {
  const find = (page, text) => {
    const layer = document.querySelector(`#viewer .page[data-page-number="${page}"] .textLayer`);
    const w = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) { const i = n.nodeValue.indexOf(text); if (i >= 0) return [n, i]; }
    throw new Error("text not found: " + text);
  };
  const [n1, i1] = find(a[0], a[1]), [n2, i2] = find(b[0], b[1]);
  const r = document.createRange(); r.setStart(n1, i1); r.setEnd(n2, i2 + b[1].length);
  const s = getSelection(); s.removeAllRanges(); s.addRange(r);
}"""


def open_pdf(page, srv, zoom="0.5"):
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(srv.base)
    expect(page.locator("#v-pages")).to_have_text("/ 2")
    expect(page.locator("#v-next")).to_be_enabled()
    page.select_option("#v-zoom", zoom)
    for n in (1, 2):
        expect(page.locator(f'.page[data-page-number="{n}"] .textLayer span').first).to_be_attached()
    expect(page.locator("#engine")).to_contain_text("ok, context")


def select(page, start, end=None):
    """Select from the start of `start` = (page, text) to the end of `end` (default: the same text)."""
    page.evaluate(SELECT, [list(start), list(end or start)])
    expect(page.locator("#selmenu")).to_be_visible()


def chips(page):
    return page.locator("#q-chips .qchip.quote")


def chat_of(srv):
    cid = json.loads(srv.get("/api/chats")[1])["chats"][0]["id"]
    return json.loads(srv.get(f"/api/chats/{cid}")[1])


def test_selecting_text_shows_a_menu_that_puts_the_exact_text_in_the_box_as_a_quote(page, sel_srv, engine, watched):
    engine.script(say("The glaze is fired twice."))
    open_pdf(page, sel_srv)
    select(page, (1, "glaze tests"))
    expect(page.locator("#selmenu button")).to_have_text(["Ask", "Explain", "Add to chat", "Highlight"])
    page.click("#selmenu >> text=Ask")
    expect(page.locator("#selmenu")).to_be_hidden()
    expect(chips(page)).to_have_count(1)
    expect(chips(page)).to_contain_text("glaze tests")
    expect(chips(page)).to_contain_text("p. 1 · b1")   # the page and the block the text lies in
    assert page.evaluate("document.activeElement.id") == "q"   # Ask: the reader types the question
    page.fill("#q", "What are these?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("The glaze is fired twice.")
    expect(page.locator(".atts .qt")).to_contain_text("Page 1 · block b1")
    expect(page.locator(".atts .qt")).to_contain_text("glaze tests")   # shown with the question, as text
    expect(chips(page)).to_have_count(0)                              # and gone from the box
    stored = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    assert stored == [{"type": "quote", "text": "glaze tests", "block_id": "b1", "page": 1}]
    sent = engine.chat_requests()[-1]["body"]["messages"][-1]["content"]
    assert "glaze tests" in sent and "What are these?" in sent
    assert watched == []


def test_a_real_double_click_selects_a_word_and_add_to_chat_only_adds_the_chip(page, sel_srv, engine, watched):
    open_pdf(page, sel_srv)
    # The spans exist before the page is drawn and then sit at 0,0; a reader can only click once the word has a place.
    at = page.wait_for_function("""() => {
      const layer = document.querySelector('#viewer .page[data-page-number="1"] .textLayer');
      const w = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
      for (let n = w.nextNode(); n; n = w.nextNode()) {
        const i = n.nodeValue.indexOf('kiln');
        if (i >= 0) { const r = document.createRange(); r.setStart(n, i + 1); r.setEnd(n, i + 3); const b = r.getBoundingClientRect(); return b.width > 0 && !layer.closest('.page').classList.contains('loading') ? [b.x + b.width / 2, b.y + b.height / 2] : null; }
      }
    }""").json_value()
    page.mouse.dblclick(*at)
    expect(page.locator("#selmenu")).to_be_visible()
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(1)
    assert page.locator("#q-chips .qchip.quote").get_attribute("title").strip() == "kiln"
    assert page.evaluate("document.activeElement.id") != "q"   # Add to chat does not take the focus
    assert page.input_value("#q") == ""
    assert engine.chat_requests() == []                         # and nothing was sent
    page.locator("#q-chips .qx").click()                        # a chip can be removed
    expect(chips(page)).to_have_count(0)
    assert watched == []


def test_explain_sends_at_once_with_the_quote(page, sel_srv, engine, watched):
    engine.script(say("It describes the schedule."))
    open_pdf(page, sel_srv)
    select(page, (1, "Alpha line one"))
    page.click("#selmenu >> text=Explain")
    expect(page.locator(".msg.user")).to_have_text("Explain this passage.")
    expect(page.locator(".msg.bot")).to_have_text("It describes the schedule.")
    msg = chat_of(sel_srv)["messages"][0]
    assert msg["content"] == "Explain this passage."
    assert msg["meta"]["attachments"] == [{"type": "quote", "text": "Alpha line one", "block_id": "b1", "page": 1}]
    assert "Alpha line one" in engine.chat_requests()[-1]["body"]["messages"][-1]["content"]


def test_explain_sends_only_its_own_quote_and_leaves_what_was_queued_in_the_box(page, sel_srv, engine, watched):
    engine.script(say("It describes the schedule."))
    open_pdf(page, sel_srv)
    select(page, (1, "glaze tests"))
    page.click("#selmenu >> text=Add to chat")   # queued for a question the reader has not finished
    expect(chips(page)).to_have_count(1)
    page.fill("#q", "my half-written thought")
    select(page, (1, "Alpha line one"))
    page.click("#selmenu >> text=Explain")
    expect(page.locator(".msg.bot")).to_have_text("It describes the schedule.")
    msg = chat_of(sel_srv)["messages"][0]
    assert msg["content"] == "Explain this passage."
    assert msg["meta"]["attachments"] == [{"type": "quote", "text": "Alpha line one", "block_id": "b1", "page": 1}]
    sent = engine.chat_requests()[-1]["body"]["messages"][-1]["content"]
    assert "Alpha line one" in sent and "glaze tests" not in sent
    expect(page.locator("#q")).to_have_value("my half-written thought")
    expect(chips(page)).to_have_count(1)   # the queued quote is still waiting
    expect(chips(page)).to_contain_text("glaze tests")
    assert watched == []


def test_explain_refused_because_another_answer_is_running_gives_the_typed_draft_back(page, sel_srv, engine, watched):
    c, r = sel_srv.request("POST", "/api/chats", {"paper_id": SEL_ID})
    cid = json.loads(r.read())["chat"]["id"]
    c.close()
    gate = threading.Event()
    engine.script(Turn(text="a b c d", chunk_words=1, pause_after=1, gate=gate))
    t = threading.Thread(target=lambda: sel_srv.chat({"chat_id": cid, "parent_id": None, "message": "from elsewhere"}))
    t.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not json.loads(sel_srv.get(f"/api/chats/{cid}")[1])["messages"]:
            time.sleep(0.1)
        open_pdf(page, sel_srv)
        expect(page.locator(".mrow.bot .badge")).to_contain_text("Still being written")
        select(page, (1, "glaze tests"))
        page.click("#selmenu >> text=Add to chat")
        page.fill("#q", "my half-written thought")
        select(page, (1, "Alpha line one"))
        page.click("#selmenu >> text=Explain")
        expect(page.locator("#chat-flash")).to_contain_text("still being written")
        expect(page.locator("#q")).to_have_value("my half-written thought")
        expect(chips(page)).to_have_count(2)   # the quote is kept for the next try, and so is the one queued before
        expect(chips(page).first).to_contain_text("glaze tests")
    finally:
        gate.set()
        t.join(timeout=20)
    assert [w for w in watched if "409" not in w] == []   # the refusal itself is logged by the browser


def test_a_quote_added_while_the_paper_is_still_being_read_is_still_there_when_it_becomes_ready(page, sel_srv, watched):
    real = json.loads(sel_srv.get("/api/papers")[1])
    state = {"ready": False}

    def handle(route):
        if route.request.method != "GET":
            return route.continue_()
        route.fulfill(json=real if state["ready"] else [{**e, "state": "parsing", "progress": {"done": 1, "total": 2}} for e in real])
    page.route("**/api/papers", handle)
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(sel_srv.base)
    expect(page.locator(".paper")).to_have_attribute("data-state", "parsing")
    page.locator(".paper .open").click()
    expect(page.locator("#v-pages")).to_have_text("/ 2")
    expect(page.locator('.page[data-page-number="1"] .textLayer span').first).to_be_attached()
    expect(page.locator("#q")).to_be_disabled()
    select(page, (1, "glaze tests"))
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(1)
    state["ready"] = True   # the next poll of the library finds it ready
    expect(page.locator("#q")).to_be_enabled()
    expect(chips(page)).to_have_count(1)
    assert watched == []


def test_a_region_cut_just_as_the_reader_opens_another_paper_is_not_filed_under_it(page, start_tutor, tmp_path, watched):
    make_selection_package(tmp_path)
    make_package(tmp_path / "library", "second-paper", json.loads((FIX / "synth" / "blocks.json").read_text()), title="Second paper")
    srv = start_tutor(data=tmp_path)
    posts = []
    page.on("request", lambda r: posts.append(r.url) if r.method == "POST" and "/api/chats" in r.url else None)
    open_pdf(page, srv)
    # Hold the picture's encoding, as a slow machine would, so the paper can change while the region waits for it.
    page.evaluate("""() => {
      const orig = HTMLCanvasElement.prototype.toBlob;
      window.__held = [];
      HTMLCanvasElement.prototype.toBlob = function (cb, type, q) { window.__held.push([this, cb, type, q]); };
      window.__release = () => Promise.all(window.__held.splice(0).map(([c, cb, type, q]) =>
        new Promise((done) => orig.call(c, (b) => { cb(b); setTimeout(done, 0); }, type, q))));
    }""")
    page.click("#v-region")
    drag_region(page, 1, 60, 85, 360, 135)
    expect(page.locator("#v-region")).to_have_attribute("aria-pressed", "true")
    page.wait_for_function("() => window.__held.length === 1")   # the page has drawn the crop and is waiting to encode it
    page.locator(".paper", has_text="Second paper").locator(".open").click()
    expect(page.locator("#chat-title")).to_have_text("Second paper")
    page.evaluate("window.__release()")   # resolves once the page has handled the finished picture
    expect(page.locator("#q-chips .qchip.region")).to_have_count(0)
    assert posts == []   # no chat was made and nothing uploaded for the paper that is open now
    assert json.loads(srv.get("/api/chats")[1])["chats"] == []
    assert watched == []


def test_escape_closes_the_menu(page, sel_srv, watched):
    open_pdf(page, sel_srv)
    select(page, (1, "Gamma"))
    page.keyboard.press("Escape")
    expect(page.locator("#selmenu")).to_be_hidden()
    assert watched == []


def test_a_selection_across_two_blocks_becomes_one_quote_per_block(page, sel_srv, engine, watched):
    engine.script(say("ok"))
    open_pdf(page, sel_srv)
    select(page, (1, "Beta line two"), (1, "Gamma line three"))   # the end of block b1 and the start of block b2
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(2)
    page.fill("#q", "compare")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("ok")
    stored = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    assert [(a["block_id"], a["page"], a["text"]) for a in stored] == [("b1", 1, "Beta line two about glaze tests."), ("b2", 1, "Gamma line three")]
    assert page.locator(".atts .qt").count() == 2
    sent = engine.chat_requests()[-1]["body"]["messages"][-1]["content"]   # what the model was given
    assert "Beta line two about glaze tests." in sent and "Gamma line three" in sent
    assert "block b1" in sent and "block b2" in sent


def test_new_chat_in_the_chats_tab_while_the_chat_is_new_keeps_the_typed_text_and_the_quote(page, sel_srv, watched):
    open_pdf(page, sel_srv)
    select(page, (1, "glaze tests"))
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(1)
    page.fill("#q", "a draft in progress")
    page.click("#stab-chats")
    expect(page.locator("#cl-new")).to_be_enabled()
    page.click("#cl-new")
    expect(page.locator("#q")).to_be_focused()
    assert page.input_value("#q") == "a draft in progress"
    expect(chips(page)).to_have_count(1)
    assert watched == []


def test_a_selection_across_a_page_break_becomes_one_quote_per_page(page, sel_srv, engine, watched):
    engine.script(say("ok"))
    open_pdf(page, sel_srv)
    select(page, (1, "cooling curves"), (2, "Delta opening"))
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(2)
    page.fill("#q", "across")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("ok")
    stored = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    assert [(a["page"], a["block_id"], a["text"]) for a in stored] == [(1, "b2", "cooling curves."), (2, "b3", "Delta opening")]


def test_a_selection_inside_a_table_uses_the_table_block(page, sel_srv, engine, watched):
    engine.script(say("ok"))
    open_pdf(page, sel_srv)
    select(page, (2, "Cone six"), (2, "Cone nine | 14"))
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(1)
    page.fill("#q", "table?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("ok")
    (a,) = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    assert (a["page"], a["block_id"]) == (2, "b4") and "Cone six | 11" in a["text"] and "Cone nine | 14" in a["text"]


def test_hostile_paper_text_stays_text_in_the_chip_the_conversation_and_the_prompt(page, sel_srv, engine, watched):
    requests, dialogs = [], []
    page.on("request", lambda r: requests.append(r.url))
    page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
    engine.script(say("fine"))
    open_pdf(page, sel_srv)
    page.evaluate("document.querySelector('#viewer .page[data-page-number=\"2\"]').scrollIntoView()")
    select(page, (2, "<b>bold</b>"), (2, "& more"))
    page.click("#selmenu >> text=Explain")
    expect(page.locator(".atts .qt .qbody")).to_have_text("<b>bold</b> <img src=x onerror=window.__pwned=5> & more")
    expect(page.locator(".atts img, .atts b, #q-chips img")).to_have_count(0)
    expect(page.locator(".msg.bot")).to_have_text("fine")
    assert page.evaluate("window.__pwned") is None and dialogs == []
    assert not [u for u in requests if u.endswith("/x")]


# ---- rotated pages ----------------------------------------------------------------------------------
ROT_ID = "rotated-notes"
ROT_LINES = [("Alpha line about the kiln schedule.", 100), ("Gamma line on cooling curves.", 190)]


def make_rotated_package(root):
    """A four-page PDF whose pages carry /Rotate 0, 90, 180 and 270, parsed by the real parser: the blocks' boxes are
    whatever the parser makes of them, so the page code is checked against that and not against an assumption."""
    import tempfile
    from pathlib import Path

    import pdfparse
    import pymupdf
    doc = pymupdf.open()
    for rot in (0, 90, 180, 270):
        page = doc.new_page()
        for text, y in ROT_LINES:
            page.insert_text((72, y), text, fontsize=12)
        page.set_rotation(rot)
    pdf = doc.tobytes()
    doc.close()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "in.pdf").write_bytes(pdf)
        data = pdfparse.parse_pdf(Path(tmp) / "in.pdf", Path(tmp) / "out", ROT_ID)
    make_package(root / "library", ROT_ID, data, title="Rotated notes", pdf=pdf, pages=4)
    return data["blocks"]


@pytest.fixture
def rot_srv(start_tutor, tmp_path):
    blocks = make_rotated_package(tmp_path)
    return start_tutor(data=tmp_path), blocks


ON_TEXT = """([n, needle]) => {
  const layer = document.querySelector(`#viewer .page[data-page-number="${n}"] .textLayer`);
  const w = document.createTreeWalker(layer, NodeFilter.SHOW_TEXT);
  let r = null;
  for (let t = w.nextNode(); t && !r; t = w.nextNode()) { const i = t.nodeValue.indexOf(needle); if (i >= 0) { r = document.createRange(); r.setStart(t, i); r.setEnd(t, i + needle.length); } }
  const t = r.getBoundingClientRect(), m = document.querySelector(`#viewer .page[data-page-number="${n}"] .hl`).getBoundingClientRect();
  const w2 = Math.min(t.right, m.right) - Math.max(t.left, m.left), h2 = Math.min(t.bottom, m.bottom) - Math.max(t.top, m.top);
  return Math.max(0, w2) * Math.max(0, h2) / (t.width * t.height);
}"""


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_on_a_rotated_page_a_quote_names_its_block_and_a_highlight_lies_on_the_words(page, rot_srv, n, watched):
    srv, blocks = rot_srv
    want = {b["page"]: b["id"] for b in blocks if "Gamma line" in b["text"]}[n]
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(srv.base)
    expect(page.locator("#v-pages")).to_have_text("/ 4")
    expect(page.locator("#v-next")).to_be_enabled()
    page.select_option("#v-zoom", "0.5")
    page.evaluate(f"document.querySelector('#viewer .page[data-page-number=\"{n}\"]').scrollIntoView()")
    expect(page.locator(f'.page[data-page-number="{n}"] .textLayer span').first).to_be_attached()
    select(page, (n, "Gamma line on cooling"))
    page.click("#selmenu >> text=Add to chat")
    expect(chips(page)).to_have_count(1)
    expect(chips(page)).to_contain_text(f"p. {n} · {want}")
    select(page, (n, "Gamma line on cooling"))
    page.click("#selmenu >> text=Highlight")
    expect(page.locator(f'.page[data-page-number="{n}"] .hl')).to_have_count(1)
    assert page.evaluate(ON_TEXT, [n, "Gamma line on cooling"]) > 0.6
    assert watched == []


# ---- regions --------------------------------------------------------------------------------------
def drag_region(page, pn, x0, y0, x1, y1):
    """Drag a rectangle given in PDF points of page `pn` (from its top-left corner)."""
    el = page.locator(f'.page[data-page-number="{pn}"]')
    el.scroll_into_view_if_needed()
    box = el.bounding_box()
    k = box["width"] / 595.0
    page.mouse.move(box["x"] + x0 * k, box["y"] + y0 * k)
    page.mouse.down()
    page.mouse.move(box["x"] + (x0 + x1) / 2 * k, box["y"] + (y0 + y1) / 2 * k, steps=4)
    page.mouse.move(box["x"] + x1 * k, box["y"] + y1 * k, steps=4)
    page.mouse.up()
    return k


def png_info(data):
    import pymupdf
    pix = pymupdf.Pixmap(data)
    dark = sum(1 for v in pix.samples[::pix.n] if v < 128)
    return pix.width, pix.height, dark


@pytest.mark.parametrize("n", [2, 3, 4])
def test_a_region_dragged_on_a_rotated_page_takes_its_text_from_the_blocks_under_it(page, rot_srv, engine, n, watched):
    engine.script(say("ok"))
    srv, blocks = rot_srv
    (b,) = [b for b in blocks if b["page"] == n and "Gamma line" in b["text"]]
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.goto(srv.base)
    expect(page.locator("#v-pages")).to_have_text("/ 4")
    expect(page.locator("#v-next")).to_be_enabled()
    page.select_option("#v-zoom", "0.5")
    page.evaluate(f"document.querySelector('#viewer .page[data-page-number=\"{n}\"]').scrollIntoView()")
    expect(page.locator(f'.page[data-page-number="{n}"] canvas')).to_be_attached()
    expect(page.locator("#engine")).to_contain_text("ok, context")
    page.click("#v-region")
    el = page.locator(f'.page[data-page-number="{n}"]')
    el.scroll_into_view_if_needed()
    box = el.bounding_box()
    k = box["width"] / (842.0 if n in (2, 4) else 595.0)   # a quarter-turned page is 842 points wide as shown, a half-turned one 595
    x0, y0, x1, y1 = b["bbox"]
    page.mouse.move(box["x"] + (x0 - 6) * k, box["y"] + (y0 - 6) * k)
    page.mouse.down()
    page.mouse.move(box["x"] + (x1 + 6) * k, box["y"] + (y1 + 6) * k, steps=5)
    page.mouse.up()
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)
    page.fill("#q", "what is this?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("ok")
    (a,) = chat_of(srv)["messages"][0]["meta"]["attachments"]
    assert a["page"] == n and abs(a["box"][0] - (x0 - 6)) < 4 and abs(a["box"][3] - (y1 + 6)) < 4   # block units are the displayed frame
    assert f"[{b['id']}]" in a["text"] and "Gamma line" in a["text"]
    cid = json.loads(srv.get("/api/chats")[1])["chats"][0]["id"]
    status, png = srv.get(f"/api/chats/{cid}/images/{a['image']}")
    assert status == 200 and png_info(png)[2] > 20   # the picture was cut from the turned page and holds the text
    assert watched == []


def test_a_dragged_region_arrives_as_an_image_of_that_part_of_the_page(page, sel_srv, engine, watched):
    engine.script(say("A pair of lines."), say("Nothing there."))
    open_pdf(page, sel_srv)
    expect(page.locator("#v-region")).to_be_enabled()
    page.click("#v-region")
    expect(page.locator("#v-region")).to_have_attribute("aria-pressed", "true")
    k = drag_region(page, 1, 60, 85, 360, 135)   # over the first two lines
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)
    expect(page.locator("#q-chips .qthumb")).to_be_visible()
    cid = json.loads(sel_srv.get("/api/chats")[1])["chats"][0]["id"]   # the chat was created for the upload
    page.fill("#q", "what is in this picture?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("A pair of lines.")
    expect(page.locator(".atts .rg img")).to_be_visible()
    assert page.evaluate("document.querySelector('.atts .rg img').naturalWidth") > 50
    (a,) = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    assert a["type"] == "region" and a["page"] == 1
    x0, y0, x1, y1 = a["box"]
    assert abs(x0 - 60) < 4 and abs(y0 - 85) < 4 and abs(x1 - 360) < 4 and abs(y1 - 135) < 4   # block units
    assert "[b1]" in a["text"]   # the text under the box is what the model gets
    status, png = sel_srv.get(f"/api/chats/{cid}/images/{a['image']}")
    assert status == 200 and png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, dark = png_info(png)
    # drawn at about twice the size it has on screen (k is the page's pixels per point, the box was 300 x 50 points)
    assert abs(w - 2 * 300 * k) < 8 and abs(h - 2 * 50 * k) < 8 and abs(w / h - 6) < 0.4
    assert dark > 20   # there is text in it
    # a second region over an empty part of the page: the image is blank and no block lies under it
    drag_region(page, 1, 60, 400, 300, 460)
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)
    page.press("#q", "Escape")
    page.fill("#q", "and here?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text(["A pair of lines.", "Nothing there."])
    (b,) = chat_of(sel_srv)["messages"][2]["meta"]["attachments"]
    assert b["text"] == "" and b["page"] == 1
    status, blank = sel_srv.get(f"/api/chats/{cid}/images/{b['image']}")
    assert status == 200 and png_info(blank)[2] == 0
    assert watched == []


def test_a_region_cut_at_high_zoom_is_sharp_not_a_stretched_copy_of_the_low_resolution_canvas(page, sel_srv, watched):
    open_pdf(page, sel_srv, zoom="3")
    page.wait_for_function("() => document.querySelector('#viewer .page').getBoundingClientRect().width > 2000")
    expect(page.locator("#v-region")).to_be_enabled()
    page.click("#v-region")
    k = drag_region(page, 1, 60, 85, 160, 135)   # 100 x 50 points: 400 x 200 pixels on screen at 300 %
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)
    cid = json.loads(sel_srv.get("/api/chats")[1])["chats"][0]["id"]
    page.fill("#q", "look")
    page.press("#q", "Enter")
    expect(page.locator(".atts .rg img")).to_be_visible()
    (a,) = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    status, png = sel_srv.get(f"/api/chats/{cid}/images/{a['image']}")
    assert status == 200 and png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])   # the IHDR chunk
    on_screen = 100 * k
    assert width >= on_screen and height >= 50 * k, (width, height, on_screen)   # the page's own resolution, not the canvas's
    assert png_info(png)[2] > 20   # and there is text in it
    assert watched == []


def test_escape_leaves_region_mode_and_a_stray_click_adds_nothing(page, sel_srv, watched):
    open_pdf(page, sel_srv)
    page.click("#v-region")
    box = page.locator('.page[data-page-number="1"]').bounding_box()
    page.mouse.click(box["x"] + 50, box["y"] + 50)   # a click is not a rectangle
    expect(page.locator("#q-chips .qchip")).to_have_count(0)
    assert json.loads(sel_srv.get("/api/chats")[1])["chats"] == []
    page.keyboard.press("Escape")
    expect(page.locator("#v-region")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#region-cap")).to_be_hidden()
    assert watched == []


def test_a_region_keeps_the_dragged_area_when_the_page_is_scrolled_while_the_crop_is_drawn(page, sel_srv, engine, watched):
    engine.script(say("Seen."))
    open_pdf(page, sel_srv)
    expect(page.locator("#v-region")).to_be_enabled()
    page.evaluate("""() => {
      const orig = HTMLCanvasElement.prototype.toBlob;
      window.__held = [];
      HTMLCanvasElement.prototype.toBlob = function (cb, type, q) { window.__held.push([this, cb, type, q]); };
      window.__release = () => Promise.all(window.__held.splice(0).map(([c, cb, type, q]) =>
        new Promise((done) => orig.call(c, (b) => { cb(b); setTimeout(done, 0); }, type, q))));
    }""")
    page.click("#v-region")
    drag_region(page, 1, 60, 85, 360, 135)
    page.wait_for_function("() => window.__held.length === 1")   # the crop is drawn; the page is waiting to encode it
    before = page.evaluate("document.getElementById('vcontainer').scrollTop")
    page.evaluate("document.getElementById('vcontainer').scrollTop += 60")
    assert page.evaluate("document.getElementById('vcontainer').scrollTop") != before   # the page really moved
    page.evaluate("window.__release()")
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)
    page.fill("#q", "what is here?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_have_text("Seen.")
    (a,) = chat_of(sel_srv)["messages"][0]["meta"]["attachments"]
    x0, y0, x1, y1 = a["box"]
    assert abs(x0 - 60) < 4 and abs(y0 - 85) < 4 and abs(x1 - 360) < 4 and abs(y1 - 135) < 4   # block units
    assert watched == []
