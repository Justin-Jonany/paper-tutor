"""The warm-up status line in the real page, on a managed app whose llama-server is the stand-in (tests/stand_in_llama.py):
"Reading the paper into the model..." while the paper is read, a brief "Ready", nothing else, and the paper read again
into a model that was just switched to."""
import json
import re

import pytest
from playwright.sync_api import expect

from conftest import FIX, PAPER_ID, make_package
from test_e2e_models import item, menu, open_managed
from test_models import F9, F27, app_proc, rig  # noqa: F401  (fixtures)
from standin import wait_for

pytestmark = pytest.mark.e2e

READING = "Reading the paper into the model…"


def actions(rig, model_file):
    log = rig.ctl / f"{model_file}.slots.log"
    return [json.loads(l)["action"] for l in log.read_text().splitlines()] if log.exists() else []


def test_the_page_says_when_the_paper_is_being_read_and_when_it_is_ready(page, app_proc, rig, watched):
    t, _ = app_proc("9b", "--warm-up", "on", env={"STAND_IN_ANSWER_HOLD": "1"})   # the stand-in holds the one-token read
    open_managed(page, t)
    note = page.locator("#warm-note")
    expect(note).to_have_text(READING)
    rig.release(F9)
    expect(note).to_have_text("Ready")
    expect(note).to_be_hidden()   # brief
    assert actions(rig, F9) == ["save"]
    page.fill("#q", "a first question")
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(1)
    page.click("#tab-ctx")
    expect(page.locator("#paper-state")).to_contain_text("already holds this paper")
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_question_cuts_the_reading_and_the_line_goes_quiet(page, app_proc, rig, watched):
    t, _ = app_proc("9b", "--warm-up", "on", "--table-idle", "3600", env={"STAND_IN_ANSWER_HOLD": "1"})
    open_managed(page, t)
    expect(page.locator("#warm-note")).to_have_text(READING)
    page.fill("#q", "a question while the paper is being read")
    page.press("#q", "Enter")
    expect(page.locator("#warm-note")).to_be_hidden()
    rig.release(F9)
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(1)
    expect(page.locator("#warm-note")).to_be_hidden()   # armed again for when the app is quiet, which is much later here
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_model_switched_to_reads_the_open_paper_before_any_question(page, app_proc, rig, watched):
    t, _ = app_proc("9b", "--warm-up", "on")
    open_managed(page, t)
    assert wait_for(lambda: actions(rig, F9) == ["save"], 30)
    menu(page)
    item(page, "27b").click()
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Slower, better \\(27B\\)"))
    assert wait_for(lambda: actions(rig, F27) == ["save"], 30)   # no question was asked
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_tab_does_not_show_another_tabs_paper_being_read(page, app_proc, rig, tmp_path, watched):
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(tmp_path / "appdata" / "library", "second-paper", {**blocks, "title": "A second paper"})
    t, _ = app_proc("9b", "--warm-up", "on", "--table-idle", "3600", env={"STAND_IN_ANSWER_HOLD": "1"})
    open_managed(page, t)
    note = page.locator("#warm-note")
    expect(note).to_have_text(READING)
    mine = page.locator(".paper[aria-current]").get_attribute("data-id")
    other = "second-paper" if mine != "second-paper" else PAPER_ID
    c, r = t.request("POST", "/api/warm", {"paper": other})   # what a second tab does when it opens the other paper
    try:
        assert r.status == 200 and json.loads(r.read())["paper"] == other
    finally:
        c.close()
    expect(note).to_be_hidden()   # the server now reads the other paper: this tab says nothing about it
    assert [w for w in watched if "/pdf" not in w] == []
