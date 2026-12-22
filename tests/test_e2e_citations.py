"""Citations in the real page: chips, the jump with its mark on the PDF, warnings, stored and old chats."""
import pytest
from playwright.sync_api import expect

import chats
from conftest import make_doc_pdf, make_package
from fake_engine import say

pytestmark = pytest.mark.e2e

PID = "glaze-log"
ANSWER = ('It matured after 8 hours [b2 "the glaze matured after 8 hours"]. It took 99 hours [b2 "no such words"].\n\n'
          'There were 41 pots. See [b999]. Hostile [b1 "<img src=x onerror=window.pwned=1>"]. A table says 3 hours [b4].')


def blocks():
    def block(i, typ, page, text, **kw):
        return {"id": f"b{i}", "type": typ, "zone": "body", "page": page, "bbox": [70, 115, 540, 260], "text": text, **kw}
    lines = lambda n: "\n".join(f"Firing {n}.{i}: the glaze matured after {n * 3 + i} hours at cone six." for i in range(6))   # noqa: E731
    return {"schema": 1, "title": "Glaze log", "blocks": [
        block(1, "paragraph", 1, lines(1)), block(2, "paragraph", 2, lines(2)), block(3, "paragraph", 3, lines(3)),
        block(4, "table", 3, "- Kiln = A; Hours = 3", label="Table 2")]}


@pytest.fixture
def srv(start_tutor, tmp_path):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=make_doc_pdf(3))
    return start_tutor(data=tmp_path)


def ask(page, text="How long?"):
    page.fill("#q", text)
    page.press("#q", "Enter")


def overlaps(a, b):
    return a["x"] < b["x"] + b["width"] and b["x"] < a["x"] + a["width"] and a["y"] < b["y"] + b["height"] and b["y"] < a["y"] + a["height"]


def test_chips_jump_highlight_warn_and_survive_a_reload(page, srv, engine, watched):
    page.goto(srv.base)
    expect(page.locator("#v-next")).to_be_enabled()
    engine.script(say(ANSWER))
    ask(page)
    bot = page.locator(".msg.bot")
    chips = bot.locator("button.cite")
    expect(chips).to_have_count(4)   # b999 is no button
    expect(chips.nth(0)).to_have_text("p. 2")
    expect(chips.nth(3)).to_have_text("Table 2, p. 3")
    expect(bot.locator("button.cite.bad")).to_have_count(2)   # a quote not in its block, twice
    expect(chips.nth(1)).to_have_attribute("aria-label", 'Show the cited passage, page 2: "no such words". Warning: not found in the cited passage')
    expect(bot.locator("span.cite.bad")).to_contain_text("unknown passage")
    expect(bot.locator("u.unv")).to_have_text(["41"])
    expect(bot).not_to_contain_text("b2")
    expect(bot.locator("img")).to_have_count(0)
    assert page.evaluate("window.pwned") is None

    # the keyboard: Enter on the first chip goes to page 2 and marks the quoted words, not the whole block
    chips.nth(0).focus()
    page.keyboard.press("Enter")
    mark = page.locator('.page[data-page-number="2"] .cite-mark')
    expect(mark.first).to_be_visible()
    expect(page.locator("#v-page")).to_have_value("2")
    words = page.locator('.page[data-page-number="2"] .textLayer span', has_text="Firing 2.2").bounding_box()
    other = page.locator('.page[data-page-number="2"] .textLayer span', has_text="Firing 2.0").bounding_box()
    boxes = [mark.nth(i).bounding_box() for i in range(mark.count())]
    assert any(overlaps(b, words) for b in boxes) and not any(overlaps(b, other) for b in boxes)
    expect(page.locator("#cite-live")).to_contain_text("quoted words")

    # a quote that cannot be located marks the whole block
    chips.nth(1).click()
    expect(page.locator("#cite-live")).to_contain_text("cited passage is")
    expect(mark).to_have_count(1)
    assert overlaps(mark.bounding_box(), other)
    expect(mark).to_have_count(0, timeout=15_000)   # temporary

    page.click("#tab-ctx")
    expect(page.locator("#citations-state")).to_contain_text("5, 2 found, 3 with a warning; 1 sentence(s)")
    page.reload()
    expect(page.locator(".msg.bot button.cite")).to_have_count(4)
    expect(page.locator(".msg.bot button.cite.bad")).to_have_count(2)
    expect(page.locator(".msg.bot u.unv")).to_have_text(["41"])


def test_a_chat_stored_without_the_field_still_opens(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=make_doc_pdf(3))
    store = chats.ChatStore(tmp_path)
    chat = store.create_chat(PID, None, None)
    _, answer = store.begin_turn(chat["id"], None, "Old question?", [], False)
    store.finish(answer["id"], "complete", "It took 17 hours [Table 1].",
                 {"warnings": [{"kind": "unverified_numbers", "items": ["17"]}]})
    store.close()
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    expect(page.locator(".msg.bot")).to_contain_text("It took 17 hours [Table 1].")
    expect(page.locator(".msg.bot u.unv")).to_have_text("17")
    expect(page.locator(".msg.bot .cite")).to_have_count(0)


def test_unchecked_computed_reread_and_linked_chips(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=make_doc_pdf(3))
    store = chats.ChatStore(tmp_path)

    def add(chat, content, citations_meta):
        _, answer = store.begin_turn(chat["id"], chat["leaf"], "Question?", [], False)
        store.finish(answer["id"], "complete", content, {"citations": citations_meta} if citations_meta else {})
        chat["leaf"] = answer["id"]

    def item(bid, page_, **kw):
        return {"id": bid, "page": page_, "status": "ok", "quote": None, **kw}

    chat = {**store.create_chat(PID, None, None), "leaf": None}
    add(chat, "No stored result [b2].", None)
    add(chat, "Worked out [b2].", {"items": [item("b2", 2, computed=True)], "uncited": []})
    add(chat, 'A list [b1, b2 "cone six"] and two [b1 "1.0", b2 "2.0"] and [b2 made up].', {"items": [
        item("b1", 1), item("b2", 2, quote="cone six"), item("b1", 1, quote="1.0"), item("b2", 2, quote="2.0"),
        item("b2", 2, quote="made up", status="quote_not_found")], "uncited": []})
    add(chat, "Read again [b1].", {"items": [item("b1", 3)], "uncited": [], "blocks": "0" * 16})
    add(chat, "[see [b3] here](https://example.invalid/x)", {"items": [item("b3", 3)], "uncited": []})
    store.close()
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    bots = page.locator(".msg.bot")
    expect(bots).to_have_count(5)
    plain = bots.nth(0).locator("button.cite")
    expect(plain).to_have_class("cite unchecked")
    expect(plain).to_have_attribute("aria-label", "Show the cited passage, page 2. Not checked")
    worked = bots.nth(1).locator("button.cite")
    expect(worked).to_have_class("cite computed")
    expect(worked).to_have_attribute("title", "worked out from numbers in this passage, not printed there")
    many = bots.nth(2).locator("button.cite")
    expect(many).to_have_count(5)
    expect(many.nth(1)).to_have_attribute("title", '"cone six"')
    expect(many.nth(3)).to_have_attribute("title", '"2.0"')
    expect(bots.nth(2).locator("button.cite.bad")).to_have_count(1)
    expect(bots.nth(2).locator("button.cite.unchecked")).to_have_count(0)
    old = bots.nth(3).locator("button.cite")
    expect(old).to_have_text("p. 3")   # the stored page, not the block's
    expect(old).to_have_attribute("title", "The paper was read again")
    old.click()
    expect(page.locator("#v-page")).to_have_value("3")
    expect(page.locator(".cite-mark")).to_have_count(0)
    tabs = len(page.context.pages)
    bots.nth(4).locator("a button.cite").click()
    expect(page.locator('.page[data-page-number="3"] .cite-mark').first).to_be_visible()
    assert len(page.context.pages) == tabs


def test_joined_ids_and_the_readers_numbers(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=make_doc_pdf(3))
    store = chats.ChatStore(tmp_path)
    chat = store.create_chat(PID, None, None)
    _, answer = store.begin_turn(chat["id"], None, "Is it 99 or 3?", [], False)
    store.finish(answer["id"], "complete", "Both [b1 and b2, p. 2]. It is 99 pots and 3 kilns, or 41.", {"citations": {
        "items": [{"id": "b1", "page": 1, "status": "ok", "quote": None}, {"id": "b2", "page": 2, "status": "ok", "quote": None}],
        "uncited": [{"numbers": ["41"], "text": "It is 99 pots and 3 kilns, or 41."},
                    {"numbers": ["99"], "text": "It is 99 pots and 3 kilns, or 41.", "asked": "not_in_paper"},
                    {"numbers": ["3"], "text": "It is 99 pots and 3 kilns, or 41.", "asked": "in_paper"}]}})
    store.close()
    srv = start_tutor(data=tmp_path)
    page.goto(srv.base)
    bot = page.locator(".msg.bot")
    expect(bot.locator("button.cite")).to_have_count(2)
    expect(bot).not_to_contain_text("and b2")
    expect(bot.locator("u.unv")).to_have_text(["99", "3", "41"])
    expect(bot.locator("u.unv.asked")).to_have_text(["99", "3"])
    expect(bot.locator("u.unv.asked").nth(0)).to_have_attribute("title", "From your question, not found in the paper")
    expect(bot).to_contain_text("Underlined numbers have no citation: 41")
    expect(bot).to_contain_text("From your question, not found in the paper: 99")


def test_a_chip_clicked_while_the_pdf_loads_still_jumps(page, start_tutor, tmp_path, watched):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=make_doc_pdf(3))
    store = chats.ChatStore(tmp_path)
    chat = store.create_chat(PID, None, None)
    _, answer = store.begin_turn(chat["id"], None, "Where?", [], False)
    store.finish(answer["id"], "complete", "Read again [b1].",
                 {"citations": {"items": [{"id": "b1", "page": 3, "status": "ok", "quote": None}], "uncited": [], "blocks": "0" * 16}})
    store.close()
    srv = start_tutor(data=tmp_path)
    held, released = [], []
    page.route("**/pdf", lambda route: route.continue_() if released else held.append(route))
    page.goto(srv.base)
    chip = page.locator(".msg.bot button.cite")
    chip.click()
    expect(page.locator("#v-next")).to_be_disabled()
    released.append(True)
    for route in held:
        route.continue_()
    expect(page.locator("#v-page")).to_have_value("3")
