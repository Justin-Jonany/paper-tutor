"""The context panel's line about the saved paper state, in the real page, on a managed app whose llama-server is the
stand-in (tests/stand_in_llama.py): what the model was spared, or why not."""
import shutil
import re

import pytest
from playwright.sync_api import expect

from test_e2e_models import item, menu, open_managed
from test_models import app_proc, rig  # noqa: F401  (fixtures)

pytestmark = pytest.mark.e2e


def ask_and_wait(page, text, answers):
    page.fill("#q", text)
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(answers)
    expect(page.locator("#send")).to_be_enabled()   # the question lock is free again: a switch is allowed


def switch_to(page, mid, label):
    menu(page)
    item(page, mid).click()
    expect(page.locator("#model-btn")).to_have_text(re.compile(f"Model: {label}"))


def panel_line(page):
    page.click("#tab-ctx")
    line = page.locator("#paper-state")
    expect(line).to_be_visible()
    text = line.inner_text()
    page.click("#tab-chat")
    return text


def test_the_panel_says_what_the_saved_paper_state_did_for_each_answer(page, app_proc, watched):
    t, _ = app_proc()
    open_managed(page, t)
    ask_and_wait(page, "first question", 1)
    first = panel_line(page)
    assert "no saved state for this model and paper yet" in first and "saved after this answer" in first, first
    switch_to(page, "27b", "Slower, better \\(27B\\)")
    ask_and_wait(page, "second question", 2)
    assert "no saved state" in panel_line(page)   # the 27B has its own, and nothing yet
    switch_to(page, "9b", "Fast \\(9B\\)")
    ask_and_wait(page, "third question", 3)
    back = panel_line(page)
    assert re.fullmatch(r"Paper state restored from disk \(\d[\d,]* tokens, [\d.]+ s\)", back), back
    ask_and_wait(page, "fourth question", 4)
    assert "already holds this paper" in panel_line(page)
    assert [w for w in watched if "/pdf" not in w] == []


def test_with_an_engine_the_app_did_not_start_the_panel_says_the_saved_state_is_off(page, start_tutor, watched, data_dir, tmp_path):
    shutil.copytree(data_dir / "library", tmp_path / "library")   # not the chats earlier tests left: the answers are counted
    t = start_tutor(data=tmp_path)   # --engine with the fake engine: not managed
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    page.fill("#q", "a question")
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(1)
    assert "off: the engine was started outside the app" in panel_line(page)
    assert [w for w in watched if "/pdf" not in w] == []
