"""The Prepare buttons in the real page: progress and cancel, the result, and reading a pack with its page jumps."""
import json

import pytest
from playwright.sync_api import expect

from conftest import PAPER_ID, make_doc_pdf, make_package
from test_prepare import App, BLOCKS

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
    expect(card.locator(".pstatus")).to_contain_text("Prepared with Claude, 1 note, 0 dropped")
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
    assert not watched, watched
