"""The Prepare buttons in the real page: progress and cancel, the result, and reading a pack with its page jumps."""
import json

import pytest
from playwright.sync_api import expect

from conftest import PAPER_ID, make_doc_pdf, make_package
from test_prepare import App, BLOCKS, blocks_of

pytestmark = pytest.mark.e2e


def test_prepare_cancel_and_read(page, start_tutor, tmp_path, watched):
    a = App(start_tutor, tmp_path)
    a.mode("hang")
    page.goto(a.t.base)
    card = page.locator(".paper")
    button = card.get_by_role("button", name="Prepare with Claude")
    assert "sends this paper's PDF and text to Claude" in button.get_attribute("title")
    expect(card.get_by_role("button", name="Prepare offline")).to_be_visible()
    assert a.calls() == []   # opening a paper sends nothing
    button.click()
    expect(card.locator(".pstatus")).to_contain_text("Preparing with Claude: reading the paper")
    card.get_by_role("button", name="Cancel").click()
    expect(card.locator(".pstatus")).to_have_count(0)

    a.mode("ok")
    notes = [{"block": b["id"], "quote": " ".join(b["text"].split()[:5]), "text": "<img src=x onerror=alert(x)>"}
             for b in BLOCKS["blocks"] if b["type"] == "paragraph" and b["zone"] == "body" and b["page"] == 2][:1]
    assert notes
    a.answer("text", {"summary": "What it is about.", "sections": [], "notes": notes, "terms": [], "questions": [], "figures": []})
    card.get_by_role("button", name="Prepare with Claude").click()
    expect(card.locator(".pstatus")).to_contain_text("Prepared with Claude, 1 note")
    expect(card.locator(".prepare button")).to_have_text(["Read", "Prepare again with Claude", "Prepare again offline"])
    card.get_by_role("button", name="Read", exact=True).click()
    view = page.locator("#packview")
    expect(view).to_contain_text("What it is about.")
    expect(view).to_contain_text("<img src=x onerror=alert(x)>")   # shown as text
    expect(view.locator("img")).to_have_count(0)
    expect(page.locator("#papers")).to_be_hidden()
    view.get_by_text("Notes (1)").click()
    view.get_by_role("button", name="p. 2").click()
    expect(page.locator("#v-page")).to_have_value("2")
    view.get_by_role("button", name="Back to the library").click()
    expect(card).to_be_visible()
    path = a.data / "library" / PAPER_ID / "blocks.json"
    data = json.loads(path.read_text())
    data["blocks"][0]["text"] += " Read again."   # what a new parse does to the file
    path.write_text(json.dumps(data))
    page.reload()
    expect(card.locator(".pstatus")).to_contain_text("Out of date")
    expect(card.locator(".prepare button")).to_have_text(["Read", "Prepare again with Claude", "Prepare again offline"])
    assert not watched, watched


def test_a_page_jump_that_is_still_waiting_does_not_pull_the_reader_back(page, start_tutor, tmp_path):
    lib = tmp_path / "data" / "library"
    make_package(lib, PAPER_ID, BLOCKS, pdf=make_doc_pdf(4))
    make_package(lib, "other", {**BLOCKS, "title": "Other paper"}, pdf=make_doc_pdf(3), added="2026-01-02T00:00:00+00:00")
    a = App(start_tutor, tmp_path)
    a.press(pid="other")
    a.until("ready", pid="other")
    page.route("**/api/papers/other/pdf", lambda route: route.abort())   # its pages never appear, so the jump keeps waiting
    asked = []
    page.on("request", lambda r: asked.append(r.url.split("/api/papers/")[1]) if r.url.endswith("/pdf") else None)
    page.goto(a.t.base)
    other = page.locator(".paper", has_text="Other paper")
    other.get_by_role("button", name="Read", exact=True).click()
    view = page.locator("#packview")
    view.locator("summary", has_text="Notes").click()
    view.locator(".pjump:visible").first.click()
    view.get_by_role("button", name="Back to the library").click()
    page.locator(".paper", has_not_text="Other paper").locator(".open").click()
    before = asked.count("other/pdf")
    page.wait_for_timeout(1500)
    assert asked[-1] == f"{PAPER_ID}/pdf" and asked.count("other/pdf") == before, asked


def test_an_offline_pack_has_no_notes_and_nothing_says_that_as_a_failure(page, start_tutor, engine, tmp_path, watched):
    data = blocks_of("The first part says much. " * 50)
    data["sections"].append({"id": "s2", "title": "2 More"})
    data["blocks"].append(dict(data["blocks"][0], id="b2", section="s2", text="The second part says more. " * 50))
    engine.default_text = json.dumps({"text": "What this part covers.", "summary": "What the paper is about."})
    a = App(start_tutor, tmp_path, data)
    page.goto(a.t.base)
    card = page.locator(".paper")
    card.get_by_role("button", name="Prepare offline").click()
    expect(card.locator(".pstatus")).to_have_text("Prepared offline")
    card.get_by_role("button", name="Read", exact=True).click()
    view = page.locator("#packview")
    expect(view).to_contain_text("What the paper is about.")
    expect(view.locator("summary")).to_have_text(["Summary", "Sections (2)"])
    assert not watched, watched
