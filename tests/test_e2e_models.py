"""The model picker in the real page, on a managed app whose llama-server is the stand-in (tests/stand_in_llama.py)."""
import os
import re
import signal

import pytest
from playwright.sync_api import expect

from conftest import open_ready
from standin import wait_for as wait_until
from test_models import F9, F27, app_proc, rig  # noqa: F401  (fixtures)

pytestmark = pytest.mark.e2e


def open_managed(page, t, loaded="Model: Fast \\(9B\\)"):
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#model-btn")).to_have_text(re.compile(loaded))


def menu(page):
    page.click("#model-btn")
    expect(page.locator("#model-menu")).to_be_visible()
    return page.locator("#model-menu")


def item(page, mid):
    return page.locator(f'#model-menu .mo[data-id="{mid}"]')


def test_the_header_shows_the_loaded_model_and_the_menu_lists_every_model(page, app_proc, watched):
    t, _ = app_proc()
    open_managed(page, t)
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "loaded")
    expect(page.locator("#model-note")).to_be_hidden()
    expect(page.locator("#send")).to_be_enabled()
    m = menu(page)
    expect(m.locator(".mo")).to_have_count(2)
    expect(item(page, "9b")).to_contain_text("Fast (9B)")
    expect(item(page, "9b")).to_contain_text("loaded")
    expect(item(page, "9b")).to_contain_text("draft model off, pictures on")
    expect(item(page, "9b")).to_be_disabled()   # already the loaded one
    expect(item(page, "27b")).to_contain_text("Slower, better (27B)")
    expect(item(page, "27b")).to_contain_text("Takes longer to load")
    expect(item(page, "27b")).to_contain_text("draft model on, pictures off")
    expect(item(page, "27b")).to_be_enabled()
    page.keyboard.press("Escape")
    expect(m).to_be_hidden()
    assert watched == []


def test_switching_shows_loading_with_elapsed_time_keeps_typing_and_holds_sending_until_loaded(page, app_proc, rig, watched):
    rig.mode(F27, "gate")
    t, _ = app_proc()
    open_managed(page, t)
    menu(page)
    item(page, "27b").click()
    expect(page.locator("#model-btn")).to_have_text(re.compile("loading Slower, better"))
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "loading")
    expect(page.locator("#model-note")).to_contain_text("Loading Slower, better (27B)")
    expect(page.locator("#model-note")).to_contain_text(re.compile(r"[1-9]\d* s"))   # the clock moves with the polls
    expect(page.locator("#send")).to_be_disabled()
    expect(page.locator("#chat-reason")).to_contain_text("Sending is off until the model has loaded")
    expect(page.locator("#q")).to_be_enabled()
    page.fill("#q", "a question typed while it loads")
    page.press("#q", "Enter")   # Enter must not send either
    expect(page.locator("#q")).to_have_value("a question typed while it loads")
    expect(page.locator(".mrow")).to_have_count(0)
    page.click("#model-btn")
    expect(item(page, "27b")).to_contain_text("loading,")
    expect(item(page, "9b")).to_be_disabled()   # one switch at a time
    page.keyboard.press("Escape")

    rig.go(F27)
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Slower, better \\(27B\\)"))
    expect(page.locator("#model-note")).to_be_hidden()
    expect(page.locator("#send")).to_be_enabled()
    expect(page.locator("#q")).to_have_value("a question typed while it loads")   # nothing was lost
    page.press("#q", "Enter")
    expect(page.locator(".msg.bot")).to_contain_text("Answer from Qwen3.8-27B")
    expect(page.locator(".mrow.bot .mmodel")).to_have_text("Slower, better (27B)")
    assert watched == []


def test_a_chat_keeps_the_model_that_wrote_each_answer_and_opening_it_does_not_switch(page, app_proc, rig, watched):
    t, _ = app_proc()
    open_managed(page, t)
    page.fill("#q", "first question")
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot .mmodel")).to_have_text("Fast (9B)")
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(1)
    menu(page)
    item(page, "27b").click()
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Slower, better \\(27B\\)"))
    page.fill("#q", "second question")
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot .mmodel")).to_have_text(["Fast (9B)", "Slower, better (27B)"])
    expect(page.locator(".mrow.bot[data-status='complete']")).to_have_count(2)
    page.wait_for_load_state("networkidle")
    page.reload()   # saved answers carry their model back
    expect(page.locator(".mrow.bot .mmodel")).to_have_text(["Fast (9B)", "Slower, better (27B)"])
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Slower, better \\(27B\\)"))   # the chat did not choose
    assert [w for w in watched if "/pdf" not in w] == []


def test_a_failed_load_shows_the_reason_and_the_previous_model_is_back(page, app_proc, rig, watched):
    rig.mode(F27, "exit")
    t, _ = app_proc()
    open_managed(page, t)
    menu(page)
    item(page, "27b").click()
    note = page.locator("#model-note")
    expect(note).to_contain_text("Slower, better (27B) could not be loaded")
    expect(note).to_contain_text("exit code 3")
    expect(note).to_contain_text("Fast (9B) is loaded again")
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Fast \\(9B\\)"))
    expect(page.locator("#send")).to_be_enabled()
    page.click("#model-btn")
    expect(item(page, "27b")).to_have_attribute("data-state", "failed")
    expect(item(page, "27b")).to_contain_text("failed to load")
    expect(item(page, "27b").locator(".mo-log")).to_contain_text("failed to load model")   # the program's own last lines
    expect(item(page, "27b")).to_be_enabled()   # it can be tried again
    assert watched == []


def test_with_no_model_loaded_sending_is_off_and_the_menu_is_the_way_out(page, app_proc, rig, watched):
    rig.mode(F9, "exit")
    t, _ = app_proc()
    page.goto(t.base)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#model-btn")).to_have_text(re.compile("none loaded"))
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "none")
    expect(page.locator("#model-note")).to_contain_text("No model is loaded")
    expect(page.locator("#chat-reason")).to_contain_text("Choose one in the model menu")
    expect(page.locator("#send")).to_be_disabled()
    menu(page)
    expect(item(page, "9b")).to_have_attribute("data-state", "failed")
    expect(item(page, "9b").locator(".mo-bad")).to_contain_text("exit code 3")
    rig.mode(F9, "")
    item(page, "9b").click()
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Fast \\(9B\\)"))
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []


def test_a_model_whose_file_is_missing_is_listed_disabled_with_the_reason(page, app_proc, rig, watched):
    (rig.models / F27).unlink()
    t, _ = app_proc()
    open_managed(page, t)
    posts = []
    page.on("request", lambda r: posts.append(r.url) if r.method == "POST" and "/api/models" in r.url else None)
    menu(page)
    expect(item(page, "27b")).to_have_attribute("data-state", "unavailable")
    expect(item(page, "27b")).to_be_disabled()
    expect(item(page, "27b")).to_contain_text("not available")
    expect(item(page, "27b")).to_contain_text(f"missing: {rig.models / F27}")
    item(page, "27b").click(force=True)
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Fast \\(9B\\)"))
    assert posts == [] and watched == []


def test_a_low_memory_warning_and_a_model_too_big_for_the_machine_are_shown(page, app_proc, watched):
    t, _ = app_proc()
    tight = "Fast (9B) needs about 3.0 GB; this machine has 8.0 GB. It fits, but only just."
    big = "Slower, better (27B) needs about 17.0 GB; this machine has 8.0 GB. It would not fit, so it is not loaded."

    def patched(route):   # the real answer, with the memory figures a small machine would give
        d = route.fetch().json()
        d["models"][0].update(warning=tight, memory={"status": "tight", "need": 3, "available": 4, "message": tight})
        d["models"][1].update(memory={"status": "too_big", "need": 17, "available": 4, "message": big})
        route.fulfill(json=d)
    page.route("**/api/models", patched)
    open_managed(page, t)
    expect(page.locator("#model-note")).to_contain_text("It fits, but only just")
    expect(page.locator("#model-note .warn")).to_have_count(1)
    expect(page.locator("#send")).to_be_enabled()   # a warning does not stop the reader
    menu(page)
    expect(item(page, "27b")).to_contain_text("too big for this machine")
    expect(item(page, "27b")).to_contain_text("would not fit")
    expect(item(page, "27b")).to_be_disabled()
    assert watched == []


def test_a_refused_switch_says_why_and_changes_nothing(page, app_proc, watched):
    t, _ = app_proc()
    open_managed(page, t)
    page.route("**/api/models/select", lambda route: route.fulfill(
        status=409, json={"error": "An answer is being written. Wait for it to end, or press Stop, then switch models.", "code": "busy"}))
    menu(page)
    item(page, "27b").click()
    expect(page.locator("#model-note .bad")).to_contain_text("An answer is being written")
    expect(page.locator("#model-btn")).to_have_text(re.compile("Model: Fast \\(9B\\)"))
    expect(page.locator("#send")).to_be_enabled()
    assert [w for w in watched if "409" not in w] == []   # the refused request is logged by the browser as a failed load


def test_a_model_that_dies_while_answering_shows_as_not_loaded_without_waiting_for_the_next_send(page, app_proc, rig, watched):
    t, _ = app_proc(env={"STAND_IN_ANSWER_DELAY": "0.2"})   # a slow answer, so there is time to kill the program
    open_managed(page, t)
    page.fill("#q", "a long answer please")
    page.press("#q", "Enter")
    expect(page.locator(".mrow.bot")).to_contain_text("Answer from")
    os.kill(rig.pid(F9), signal.SIGKILL)
    expect(page.locator(".mrow.bot[data-status='partial'], .mrow.bot[data-status='error']")).to_have_count(1, timeout=20000)
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "none")
    expect(page.locator("#model-note")).to_contain_text("stopped")
    expect(page.locator("#send")).to_be_disabled()


def test_polling_runs_only_while_a_switch_is_in_progress(page, app_proc, rig, watched):
    rig.mode(F27, "gate")
    t, _ = app_proc()
    open_managed(page, t)
    page.wait_for_load_state("networkidle")
    lists = []
    page.on("request", lambda r: lists.append(1) if r.method == "GET" and r.url.endswith("/api/models") else None)
    page.clock.install()   # timers are the test's now: nothing runs until it says how much time has passed
    menu(page)
    item(page, "27b").click()
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "loading")
    n = len(lists)
    for k in range(1, 4):   # each second that passes brings one more poll
        for _ in range(50):
            if len(lists) >= n + k:
                break
            page.clock.run_for(1000)
            wait_until(lambda: len(lists) >= n + k, 0.3)   # the next poll is set once the last answer has arrived
        assert len(lists) >= n + k, (k, n, len(lists))
    rig.go(F27)
    for _ in range(60):   # a poll is due each second; the switch ends within a few
        page.clock.run_for(1000)
        if wait_until(lambda: page.locator("#model-btn").get_attribute("data-state") == "loaded", 0.3):
            break
    expect(page.locator("#model-btn")).to_have_attribute("data-state", "loaded")
    done = len(lists)
    page.clock.run_for(30_000)
    page.wait_for_load_state("networkidle")
    assert len(lists) == done, "the page kept polling after the switch ended"
    assert watched == []


def test_the_engine_name_is_shown_as_text_when_the_app_uses_an_engine_it_did_not_start(page, tutor_server, engine, watched):
    engine.model = "<img src=x onerror=alert(1)> fake"   # whatever the engine calls itself is untrusted
    open_ready(page, tutor_server)
    expect(page.locator("#model-btn")).to_have_text("Model: <img src=x onerror=alert(1)> fake ▾")
    m = menu(page)
    expect(m.locator(".mo")).to_have_count(1)
    expect(m.locator(".mo")).to_contain_text("loaded")
    expect(m.locator(".mo")).to_be_disabled()
    expect(m).to_contain_text("cannot be changed here")
    assert m.locator("img").count() == 0
    expect(page.locator("#send")).to_be_enabled()
    assert watched == []

