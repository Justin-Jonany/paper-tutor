"""Citations in the real page: chips when the answer ends, the jump with its mark on the PDF, the underline on a number
no passage holds, stored and old chats."""
import json

import pymupdf
import pytest
from playwright.sync_api import expect

import chats
from conftest import make_doc_pdf, make_package
from fake_engine import say

pytestmark = pytest.mark.e2e

PID = "glaze-log"
ROWS = ["North kiln      9      4", "South kiln     14     11", "East kiln      12     7"]
ANSWER = ("In firing 2.2 the glaze matured after 8 hours. The South kiln ran 14 hours and cracked 11 pots. "
          "There were 41 pots in all. See [b999].")


def blocks():
    def block(i, typ, page, text, bbox=(70, 115, 540, 260), **kw):
        return {"id": f"b{i}", "type": typ, "zone": "body", "page": page, "bbox": list(bbox), "text": text, **kw}
    lines = lambda n: "\n".join(f"Firing {n}.{i}: the glaze matured after {n * 3 + i} hours at cone six." for i in range(6))   # noqa: E731
    table = "\n".join(f"- Kiln = {r.split()[0]}; Hours ran = {r.split()[2]}; Cracked pots = {r.split()[3]}" for r in ROWS)
    return {"schema": 1, "title": "Glaze log", "blocks": [
        block(1, "paragraph", 1, lines(1)), block(2, "paragraph", 2, lines(2)), block(3, "paragraph", 3, lines(3)),
        block(4, "table", 3, table, (70, 330, 540, 420), label="Table 2")]}


def pdf():
    doc = pymupdf.open(stream=make_doc_pdf(3), filetype="pdf")
    for i, row in enumerate(ROWS):
        doc[2].insert_text((72, 350 + 22 * i), row, fontsize=11)
    return doc.tobytes()


def package(tmp_path):
    make_package(tmp_path / "library", PID, blocks(), title="Glaze log", pages=3, pdf=pdf())


@pytest.fixture
def srv(start_tutor, tmp_path):
    package(tmp_path)
    return start_tutor(data=tmp_path)


def overlaps(a, b):
    return a["x"] < b["x"] + b["width"] and b["x"] < a["x"] + a["width"] and a["y"] < b["y"] + b["height"] and b["y"] < a["y"] + a["height"]


def line(page, n, text):
    return page.locator(f'.page[data-page-number="{n}"] .textLayer span', has_text=text).first.bounding_box()


def test_chips_jump_mark_underline_and_survive_a_reload(page, srv, engine, watched):
    page.goto(srv.base)
    expect(page.locator("#v-next")).to_be_enabled()
    engine.script(say(ANSWER))
    page.fill("#q", "How long?")
    page.press("#q", "Enter")
    bot = page.locator(".msg.bot")
    chips = bot.locator("button.cite")
    expect(chips).to_have_text(["p. 2", "Table 2, p. 3", "Table 2, p. 3"])   # the third fits by its words
    expect(chips.nth(0)).to_have_attribute("aria-label", "Show the passage that fits this sentence best, page 2")
    expect(bot.locator("u.unv")).to_have_text(["41"])
    expect(bot).to_contain_text("Underlined numbers were not found in the paper: 41")
    expect(bot).to_contain_text("See [b999].")   # what the model writes by itself is only text

    # the keyboard: Enter on the first chip goes to page 2 and marks the sentence's own line, not the whole block
    chips.nth(0).focus()
    page.keyboard.press("Enter")
    mark = page.locator('.page[data-page-number="2"] .cite-mark')
    expect(mark.first).to_be_visible()
    expect(page.locator("#v-page")).to_have_value("2")
    boxes = [mark.nth(i).bounding_box() for i in range(mark.count())]
    assert any(overlaps(b, line(page, 2, "Firing 2.2")) for b in boxes)
    assert not any(overlaps(b, line(page, 2, "Firing 2.0")) for b in boxes)
    expect(page.locator("#cite-live")).to_contain_text("a sentence is highlighted")

    # a table sentence marks the printed row
    chips.nth(1).click()
    expect(page.locator("#cite-live")).to_contain_text("a table row is highlighted")
    mark = page.locator('.page[data-page-number="3"] .cite-mark')
    expect(mark).to_have_count(1)
    assert overlaps(mark.bounding_box(), line(page, 3, "South kiln"))
    assert not overlaps(mark.bounding_box(), line(page, 3, "North kiln"))
    expect(mark).to_have_count(0, timeout=15_000)   # temporary

    page.click("#tab-ctx")
    expect(page.locator("#citations-state")).to_contain_text("3 sentence(s) matched to a passage; 1 sentence(s)")
    page.reload()
    expect(page.locator(".msg.bot button.cite")).to_have_count(3)
    expect(page.locator(".msg.bot u.unv")).to_have_text(["41"])


def stored(tmp_path, *answers):
    """A chat with the given (text, meta) answers, one question each."""
    package(tmp_path)
    store = chats.ChatStore(tmp_path)
    chat = store.create_chat(PID, None, None)
    leaf = None
    for content, meta in answers:
        _, answer = store.begin_turn(chat["id"], leaf, "Question?", [], False)
        store.finish(answer["id"], "complete", content, meta)
        leaf = answer["id"]
    store.close()


def cited(*items, **kw):
    return {"citations": {"items": list(items), "uncited": [], **kw}}


def item(bid, page, at, **kw):
    return {"id": bid, "page": page, "at": at, "quote": None, **kw}


def test_a_chat_stored_without_the_field_still_opens(page, start_tutor, tmp_path, watched):
    stored(tmp_path, ("It took 17 hours [Table 1].", {"warnings": [{"kind": "unverified_numbers", "items": ["17"]}]}))
    page.goto(start_tutor(data=tmp_path).base)
    expect(page.locator(".msg.bot")).to_contain_text("It took 17 hours [Table 1].")
    expect(page.locator(".msg.bot u.unv")).to_have_text("17")
    expect(page.locator(".msg.bot .cite")).to_have_count(0)


def test_where_chips_go_and_how_stored_ones_look(page, start_tutor, tmp_path, watched):
    table = "| Kiln | Hours |\n|---|---|\n| South | 14 |"
    math = "It grows as $x^2$"
    reader = {"citations": {"items": [], "uncited": [
        {"numbers": ["99"], "text": "It is 99 pots and 3 kilns.", "asked": "not_in_paper"},
        {"numbers": ["3"], "text": "It is 99 pots and 3 kilns.", "asked": "in_paper"}]}}
    stored(tmp_path,
           (table, cited(item("b4", 3, len(table)))),
           (math, cited(item("b2", 2, len(math), computed=True))),
           ("Read again.", cited(item("b1", 3, 11), blocks="0" * 16)),
           ("[see it here](https://example.invalid/x)", cited(item("b3", 3, 7))),
           ("It is 99 pots and 3 kilns.", reader))
    page.goto(start_tutor(data=tmp_path).base)
    bots = page.locator(".msg.bot")
    expect(bots).to_have_count(5)
    expect(bots.nth(0).locator("table td")).to_have_count(2)
    expect(bots.nth(0).locator("button.cite")).to_have_text("Table 2, p. 3")
    worked = bots.nth(1).locator("button.cite.computed")
    expect(worked).to_have_attribute("title", "The passage that fits this sentence best\n"
                                     "a number in this sentence is worked out from others, not printed in the paper")
    expect(bots.nth(1).locator(".katex")).to_have_count(1)
    old = bots.nth(2).locator("button.cite")
    expect(old).to_have_text("p. 3")   # the stored page, not the block's
    expect(old).to_have_attribute("title", "The paper was read again")
    old.click()
    expect(page.locator("#v-page")).to_have_value("3")
    expect(page.locator(".cite-mark")).to_have_count(0)
    tabs = len(page.context.pages)
    bots.nth(3).locator("a button.cite").click()
    expect(page.locator('.page[data-page-number="3"] .cite-mark').first).to_be_visible()
    assert len(page.context.pages) == tabs
    expect(bots.nth(4).locator("u.unv.asked")).to_have_text(["99", "3"])
    expect(bots.nth(4).locator("u.unv.asked").nth(0)).to_have_attribute("title", "From your question, not found in the paper")
    expect(bots.nth(4)).to_contain_text("From your question, not found in the paper: 99")


def test_a_chip_clicked_while_the_pdf_loads_still_jumps(page, start_tutor, tmp_path, watched):
    stored(tmp_path, ("Read again.", cited(item("b1", 3, 11), blocks="0" * 16)))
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


def test_an_answer_cannot_spell_a_chips_placeholder(page, start_tutor, tmp_path, watched):
    text = "Spelled &#57344;0&#57345; and &#xE000;0&#xE001; here. Read."
    stored(tmp_path, (text, cited(item("b1", 1, len(text)))))
    page.goto(start_tutor(data=tmp_path).base)
    expect(page.locator(".msg.bot button.cite")).to_have_count(1)


def test_an_answer_after_the_paper_was_read_again_gets_the_new_blocks(page, srv, engine, tmp_path, watched):
    page.goto(srv.base)
    expect(page.locator("#v-next")).to_be_enabled()
    engine.script(say("In firing 2.2 the glaze matured after 8 hours."))
    page.fill("#q", "How long?")
    page.press("#q", "Enter")
    chips = page.locator(".msg.bot button.cite")
    expect(chips).to_have_text(["p. 2"])
    path = tmp_path / "library" / PID / "blocks.json"
    doc = json.loads(path.read_text())
    doc["blocks"][1]["page"] = 1   # the new parse puts the same id elsewhere
    path.write_text(json.dumps(doc))
    engine.script(say("In firing 2.2 the glaze matured after 8 hours."))
    page.fill("#q", "Again?")
    page.press("#q", "Enter")
    expect(chips).to_have_text(["p. 2", "p. 1"])
    chips.nth(1).click()
    expect(page.locator('.page[data-page-number="1"] .cite-mark').first).to_be_visible()
