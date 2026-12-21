"""A dragged region in the real page, on a managed app whose llama-server is the stand-in (tests/stand_in_llama.py): the
9B (with its vision file) is sent the picture and the page says so; the 27B (without one) is sent the text and the page
says that too."""
import json
import re
import shutil

import pytest
from playwright.sync_api import expect

import regionpic
from conftest import PAPER_ID
from test_e2e_selection import SEL_ID, drag_region, make_selection_package, open_pdf
from test_models import F9, F27, app_proc, rig  # noqa: F401  (fixtures)

pytestmark = pytest.mark.e2e


@pytest.fixture
def start(app_proc, tmp_path):
    """Starts the managed app on the selection paper (and no other) with the given model loaded."""
    data = tmp_path / "appdata"
    shutil.rmtree(data / "library" / PAPER_ID)
    make_selection_package(data)

    def go(model):
        t, _ = app_proc(model)
        return t
    return go


def sent_to_engine(rig, model_file):
    f = rig.ctl / f"{model_file}.chats.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


def drag_region_chip(page):
    expect(page.locator("#v-region")).to_be_enabled()
    page.click("#v-region")
    drag_region(page, 1, 60, 85, 360, 135)   # over the first two lines
    expect(page.locator("#q-chips .qchip.region")).to_have_count(1)


def test_the_9b_is_sent_the_picture_and_the_chip_the_message_and_the_panel_say_so(page, start, rig, watched):
    t = start("9b")
    open_pdf(page, t)
    expect(page.locator("#model-btn")).to_have_text(re.compile("Fast \\(9B\\)"))
    drag_region_chip(page)
    expect(page.locator("#q-chips .qmark")).to_have_text("picture sent")
    page.fill("#q", "what is in this picture?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_contain_text("Answer from")
    expect(page.locator(".atts .rg figcaption")).to_have_text("Region of page 1 · picture sent")
    (req,) = sent_to_engine(rig, F9)
    (img,) = req["images"]
    assert img[0] == len(req["roles"]) - 1 and req["roles"][0] == "system"   # in the question's own message, after the paper
    s = regionpic.scale_for(300, 50)
    assert abs(img[1] - 300 * s) <= 3 and abs(img[2] - 50 * s) <= 3
    assert "its picture is image 1 of this message" in req["last"] and "Alpha line one" in req["last"]   # and the text stays
    expect(page.locator("#pictures-state")).to_have_text(re.compile("^Pictures: 1 of 1 region sent to the model as a picture \\(at most [\\d,]+ tokens\\)$"))
    assert watched == []


def test_the_27b_is_sent_the_text_only_and_the_page_says_it_reads_only_the_text(page, start, rig, watched):
    t = start("27b")
    open_pdf(page, t)
    expect(page.locator("#model-btn")).to_have_text(re.compile("Slower, better \\(27B\\)"))
    drag_region_chip(page)
    expect(page.locator("#q-chips .qmark")).to_have_text("text only: pictures are not sent to this model")
    page.fill("#q", "what is in this picture?")
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_contain_text("Answer from")
    expect(page.locator(".atts .rg figcaption")).to_have_text("Region of page 1 · text only: pictures are not sent to this model")
    note = "Pictures are not sent to this model: it reads only the text under a region."
    expect(page.locator(".mstate .note", has_text="Pictures are not sent")).to_have_text(note)
    expect(page.locator("#pictures-state")).to_have_text(note)
    (req,) = sent_to_engine(rig, F27)
    assert req["images"] == [] and "no picture of it is available to you" in req["last"] and "Alpha line one" in req["last"]
    assert watched == []
