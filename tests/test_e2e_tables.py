"""Table reading in the real page: the library card follows the queue (reading i of n, then done), says why it waits,
and the context panel has a line on the open paper's tables. Papers are synthetic (tests/tablepaper.py); the
engine is the fake one (or the stand-in llama-server for the model-dependent text)."""
import json
import threading

import pytest
from playwright.sync_api import expect

from fake_engine import TableReply
from tablepaper import make_table_paper, markdown, rows_of
from test_models import app_proc, rig  # noqa: F401  (fixtures)

pytestmark = pytest.mark.e2e

TP = "tp-1"


def start_with_tables(start_tutor, tmp_path, n, *extra, twins=(), **kw):
    make_table_paper(tmp_path / "library", TP, n, tmp_path / "work", twins=twins)
    return start_tutor("--table-reader", "on", "--table-idle", "0.1", *extra, data=tmp_path, **kw)



def test_the_card_counts_the_tables_as_they_are_read_and_goes_quiet_when_all_are(page, start_tutor, tmp_path, engine, watched):
    gates = [threading.Event() for _ in range(3)]
    engine.tables = [TableReply(text=markdown(rows_of(k)), gate=gates[k]) for k in range(3)]
    t = start_with_tables(start_tutor, tmp_path, 3)
    page.goto(t.base)
    note = page.locator(".paper .ptables")
    expect(note).to_have_text("reading tables 0 of 3")
    gates[0].set()
    expect(note).to_have_text("reading tables 1 of 3")   # no reload: the card polled
    gates[1].set()
    expect(note).to_have_text("reading tables 2 of 3")
    gates[2].set()
    expect(note).to_have_count(0)
    expect(page.locator(".paper .open")).to_have_attribute("title", "3 tables read")
    expect(page.locator(".paper .pnote")).to_have_count(0)   # every reading was right: nothing to confirm
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_table_the_check_could_not_confirm_is_a_small_note_on_the_card(page, start_tutor, tmp_path, engine, watched):
    wrong = rows_of(0)
    wrong[1][1] = wrong[1][1].replace(".5", ".6")   # a number that is not in the PDF
    engine.tables = [TableReply(text=markdown(wrong))]
    t = start_with_tables(start_tutor, tmp_path, 1)
    page.goto(t.base)
    expect(page.locator(".paper .pnote")).to_have_text("1 table could not be confirmed")
    assert [w for w in watched if "/pdf" not in w] == []


def test_the_card_says_what_the_tables_wait_for(page, app_proc, rig, tmp_path, watched):  # noqa: F811
    make_table_paper(tmp_path / "appdata" / "library", TP, 2, tmp_path / "work")
    t, _ = app_proc("27b", "--table-reader", "on", "--table-idle", "0.1")
    page.goto(t.base)
    expect(page.locator(".paper .ptables")).to_have_text("tables: 0 of 2 read, waiting for the Fast (9B) model to be loaded")
    assert [w for w in watched if "/pdf" not in w] == []


def ask(page, text):
    page.fill("#q", text)
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(1)


def test_the_panel_says_how_many_tables_are_read_while_some_are_not(page, start_tutor, tmp_path, engine, watched):
    engine.tables = [TableReply(text=markdown(rows_of(0)), gate=threading.Event())]   # held: the question cuts it off
    t = start_with_tables(start_tutor, tmp_path, 2, "--table-idle", "3600")
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator(".paper .ptables")).to_have_text("reading tables 0 of 2")
    ask(page, "What is in the tables?")
    page.click("#tab-ctx")
    expect(page.locator("#tables-state")).to_have_text(
        "Tables: 0 of 2 read from pictures so far. Until all are read the model sees the parser's text version of every table.")
    assert [w for w in watched if "/pdf" not in w] == []


def test_the_panel_says_what_was_done_to_the_tables_once_all_are_read(page, start_tutor, tmp_path, engine, watched):
    fixed = rows_of(0)
    fixed[0][0] = "Item Q"   # a correction the number check allows
    engine.tables = [TableReply(text=markdown(fixed)), TableReply(text=markdown(rows_of(1)))]
    t = start_with_tables(start_tutor, tmp_path, 2)
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator(".paper .open")).to_have_attribute("title", "2 tables read")
    ask(page, "What is in the tables?")
    page.click("#tab-ctx")
    expect(page.locator("#tables-state")).to_have_text("Tables: 2 read from pictures (1 corrected, 1 already right)")
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_table_that_shares_a_picture_is_counted_and_never_called_unconfirmed(page, start_tutor, tmp_path, engine, watched):
    fixed = rows_of(0)
    fixed[0][0] = "Item Q"
    engine.tables = [TableReply(text=markdown(fixed)), TableReply(text=markdown(rows_of(1)))]   # two pictures for three blocks
    t = start_with_tables(start_tutor, tmp_path, 2, twins=(0,))
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator(".paper .open")).to_have_attribute("title", "3 tables read")
    expect(page.locator(".paper .pnote")).to_have_count(0)
    ask(page, "What is in the tables?")
    page.click("#tab-ctx")
    expect(page.locator("#tables-state")).to_have_text("Tables: 3 read from pictures (1 corrected, 1 already right, 1 shown with the table above)")
    assert [w for w in watched if "/pdf" not in w] == []
