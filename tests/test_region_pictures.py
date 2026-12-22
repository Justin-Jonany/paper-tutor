"""A selected region's picture goes to a model that can read pictures (regionpic.py, tutor.py's chat paths), on the fake
engine with synthetic PDFs. Nothing here needs a model; whether the loaded model has a vision file is set by the test."""
import base64
import json
import struct
import threading
import time

import pymupdf
import pytest

import chats
import regionpic
from conftest import FIX, make_doc_pdf, make_package
from fake_engine import image_parts, image_tokens, say
from test_chats_api import ask_saved, new_chat, of, ok, req, srv  # noqa: F401  (fixture)

PID = "regions-1"
BOX = [60.0, 100.0, 360.0, 160.0]      # over the first lines of page 1 of make_region_paper
TEXT_UNDER = "Alpha reading of 12.5 and 3.75 units."


def make_region_paper(root, pid=PID, pages=3, rotate=0):
    """A real `pages`-page PDF with one known block on page 1, and a blocks.json that says how big each page is. With
    `rotate` the pages are turned, so their displayed frame is landscape."""
    doc = pymupdf.open(stream=make_doc_pdf(pages), filetype="pdf")
    if rotate:
        for pg in doc:
            pg.set_rotation(rotate)
    sizes = [{"page": i + 1, "width": round(pg.rect.width, 1), "height": round(pg.rect.height, 1)} for i, pg in enumerate(doc)]
    pdf = doc.tobytes()
    doc.close()
    data = json.loads((FIX / "synth" / "blocks.json").read_text())
    block = {**data["blocks"][1], "id": "b900", "page": 1, "bbox": [60.0, 100.0, 360.0, 130.0], "text": TEXT_UNDER}
    others = [{**b, "page": 2} for b in data["blocks"][:2]]   # the paper's other text lies away from the region
    data.update({"paper_id": pid, "pages": sizes, "blocks": [*others, block]})
    make_package(root / "library", pid, data, pdf=pdf, pages=pages)
    return sizes


@pytest.fixture
def rsrv(srv, monkeypatch):
    """The in-process app with the region paper added; the loaded model has no vision file until `vision(True)`."""
    make_region_paper(srv.dir)
    state = {"on": False}
    monkeypatch.setattr(srv.app.MODELS, "loaded_has_vision", lambda: state["on"])
    srv.vision = lambda on: state.update(on=on)
    srv.renders = []
    real = regionpic.render_in_child

    def counted(pdf, page, box):
        srv.renders.append((page, tuple(box), srv.app.busy.locked()))
        return real(pdf, page, box)
    monkeypatch.setattr(regionpic, "render_in_child", counted)
    return srv


def region(box=BOX, page=1):
    return {"type": "region", "page": page, "box": box}


def ask_region(t, text="What does this show?", regions=(None,), parent=None, chat=None, **extra):
    chat = chat or new_chat(t, paper=PID)
    atts = [region(*([] if r is None else [r])) for r in regions]
    return chat, ask_saved(t, chat, text, parent=parent, attachments=atts, **extra)


def last_body(engine):
    return engine.chat_requests()[-1]["body"]


# ---- the picture is sent to a model with a vision file ----------------------------------------------------
def test_a_model_with_a_vision_file_gets_the_picture_of_the_region_and_the_text_under_it(rsrv, engine):
    rsrv.vision(True)
    engine.script(say("A reading."))
    chat, events = ask_region(rsrv)
    body = last_body(engine)
    (img,) = image_parts(body)
    i, role, w, h, png = img
    assert (i, role) == (len(body["messages"]) - 1, "user") and body["messages"][0]["role"] == "system"
    content = body["messages"][-1]["content"]
    assert [p["type"] for p in content] == ["image_url", "text"]   # the picture first, as the table reader sends it
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    s = regionpic.scale_for(BOX[2] - BOX[0], BOX[3] - BOX[1])
    assert abs(w - (BOX[2] - BOX[0]) * s) <= 2 and abs(h - (BOX[3] - BOX[1]) * s) <= 2
    text = content[1]["text"]
    assert "its picture is image 1 of this message" in text and "no picture" not in text
    assert f"[b900] {TEXT_UNDER}" in text and text.endswith("\n\nWhat does this show?")   # the exact numbers stay as text
    assert (b := pymupdf.Pixmap(png)).width == w and sum(1 for v in b.samples[::b.n] if v < 128) > 20   # there is writing in it
    ctx = of(events, "context")[0]["pictures"]
    assert ctx == {"vision": True, "regions": 1, "sent": 1, "tokens": regionpic.image_tokens(png), "problems": []}
    stored = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"]
    assert stored[0]["meta"]["attachments"][0]["picture"] == "sent"
    assert stored[1]["meta"]["context"]["pictures"] == ctx


def test_a_model_without_a_vision_file_gets_the_text_only_and_the_answer_says_so(rsrv, engine):
    engine.script(say("From the text."))
    chat, events = ask_region(rsrv)
    body = last_body(engine)
    assert image_parts(body) == [] and isinstance(body["messages"][-1]["content"], str)
    assert "no picture of it is available to you" in body["messages"][-1]["content"]
    assert f"[b900] {TEXT_UNDER}" in body["messages"][-1]["content"]
    assert of(events, "context")[0]["pictures"] == {"vision": False, "regions": 1, "sent": 0, "tokens": 0, "problems": []}
    assert ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"][0]["picture"] == "text_only"
    assert rsrv.renders == []   # nothing was rendered for a model that cannot use it


def test_a_question_without_a_region_has_no_pictures_entry(rsrv, engine):
    rsrv.vision(True)
    events = ask_saved(rsrv, new_chat(rsrv, paper=PID), "Plain?", parent=None)
    assert "pictures" not in of(events, "context")[0] and image_parts(last_body(engine)) == []


def test_up_to_the_limit_of_regions_are_sent_and_more_are_refused_with_a_clear_error(rsrv, engine):
    rsrv.vision(True)
    boxes = [[60.0, 100.0 + 50 * k, 360.0, 140.0 + 50 * k] for k in range(chats.MAX_REGIONS)]
    chat, events = ask_region(rsrv, regions=boxes)
    assert len(image_parts(last_body(engine))) == chats.MAX_REGIONS and of(events, "context")[0]["pictures"]["sent"] == 3
    over = new_chat(rsrv, paper=PID)
    body = {"chat_id": over["id"], "parent_id": None, "message": "q", "attachments": [region(b) for b in boxes + [BOX]]}
    status, err = rsrv.chat(body)
    assert status == 400 and f"at most {chats.MAX_REGIONS} regions" in err["error"]
    assert ok(rsrv, "GET", f"/api/chats/{over['id']}")["messages"] == []


# ---- what the server checks about a box ------------------------------------------------------------------
@pytest.mark.parametrize("page, box, why", [
    (1, [-50.0, 100.0, 200.0, 160.0], "outside page 1"),
    (1, [60.0, 100.0, 700.0, 160.0], "outside page 1"),
    (1, [60.0, 100.0, 360.0, 900.0], "outside page 1"),
    (4, BOX, "page 4 is not a page"),
    (1, [60.0, 100.0, 61.0, 160.0], "too small"),
    (1, [60.0, 100.0, 60.0, 160.0], "x0 < x1"),          # zero area
    (1, [60.0, 100.0, float("nan"), 160.0], "x0 < x1"),
    (1, [60.0, 100.0, float("inf"), 160.0], "x0 < x1"),
    (1, [60.0, 100.0, 360.0], "x0 < x1"),
])
def test_a_box_that_does_not_fit_the_page_is_refused_before_anything_is_saved(rsrv, engine, page, box, why):
    rsrv.vision(True)
    chat = new_chat(rsrv, paper=PID)
    status, err = rsrv.chat({"chat_id": chat["id"], "parent_id": None, "message": "q", "attachments": [region(box, page)]})
    assert status == 400 and why in err["error"], err
    assert ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"] == [] and engine.chat_requests() == [] and rsrv.renders == []


def test_a_box_just_over_the_edge_is_cut_to_the_page(rsrv, engine):
    rsrv.vision(True)
    chat, _ = ask_region(rsrv, regions=[[500.0, 700.0, 595.8, 842.6]])
    box = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"][0]["box"]
    assert box == [500.0, 700.0, 595.0, 842.0]


def test_check_region_limits():
    pages = [{"page": 1, "width": 612.0, "height": 792.0}]
    assert regionpic.check_region(pages, 1, [0.0, 0.0, 612.0, 792.0]) == [0.0, 0.0, 612.0, 792.0]
    for page, box in [(2, [0, 0, 50, 50]), (1, [0, 0, 2, 50]), (1, [0, 0, 50, 2]), (1, [-2, 0, 50, 50]), (1, [0, 0, 614, 50])]:
        with pytest.raises(chats.ChatsError):
            regionpic.check_region(pages, page, [float(v) for v in box])
    with pytest.raises(chats.ChatsError, match="too large"):
        regionpic.check_region([{"page": 1, "width": 9000.0, "height": 9000.0}], 1, [0.0, 0.0, 6000.0, 100.0])
    for bad in ([], [None], [{"page": 1}], [{"page": 1, "width": "x", "height": 5}]):
        with pytest.raises(chats.ChatsError):
            regionpic.check_region(bad, 1, [0.0, 0.0, 50.0, 50.0])


# ---- the pixel limit and the token bound ------------------------------------------------------------------
@pytest.mark.parametrize("box", [[0.0, 0.0, 595.0, 842.0], [0.0, 0.0, 595.0, 20.0], [10.0, 10.0, 60.0, 60.0], [0.0, 0.0, 5.0, 842.0],
                                 [0.0, 0.0, 300.0, 300.0], [3.3, 7.7, 593.9, 830.1], [100.0, 100.0, 103.0, 103.0]])
def test_a_picture_stays_within_the_pixel_limit_and_its_token_bound_holds(tmp_path, box):
    make_region_paper(tmp_path)
    png = regionpic.render_in_child(tmp_path / "library" / PID / "paper.pdf", 1, box)
    w, h = regionpic.png_size(png)
    assert w * h <= regionpic.MAX_PIXELS and max(w, h) <= regionpic.MAX_SIDE_PX
    assert min(w, h) >= regionpic.MIN_SIDE_PX      # never a sliver
    bw, bh = box[2] - box[0], box[3] - box[1]
    full = bw * bh * (regionpic.MAX_DPI / 72) ** 2 <= regionpic.MAX_PIXELS and max(bw, bh) * regionpic.MAX_DPI / 72 < regionpic.MAX_SIDE_PX \
        and regionpic.ASPECT_MAX * min(bw, bh) >= max(bw, bh) and min(bw, bh) * regionpic.MAX_DPI / 72 >= regionpic.MIN_SIDE_PX
    if full:
        assert abs(w - bw * regionpic.MAX_DPI / 72) <= 2   # a small region keeps the full resolution
    bound = regionpic.image_tokens(png)
    assert bound >= image_tokens(png) and bound <= 1024 + (w + h) // regionpic.TOKEN_SIDE + 1 + regionpic.TOKEN_EXTRA


def test_a_small_region_is_drawn_at_the_highest_resolution_and_a_big_one_at_the_pixel_limit(tmp_path):
    make_region_paper(tmp_path)
    pdf = tmp_path / "library" / PID / "paper.pdf"
    w, h = regionpic.png_size(regionpic.render_in_child(pdf, 1, [100.0, 100.0, 340.0, 230.0]))
    assert abs(w - 240 * regionpic.MAX_DPI / 72) <= 2 and abs(h - 130 * regionpic.MAX_DPI / 72) <= 2 and w * h < regionpic.MAX_PIXELS
    assert regionpic.MAX_DPI == 150


def fake_png(w, h):
    """The header of a PNG of this size: all `image_tokens` reads."""
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", w, h)


def test_the_token_bound_is_at_least_what_the_engine_was_measured_to_count_over_every_size():
    sizes = [1, 2, 3, 8, 27, 28, 29, 31, 32, 33, 55, 56, 57, 64, 100, 255, 256, 257, 500, 1000, 1343, 1344]
    for w in sizes:
        for h in sizes + [2000, 5000]:
            assert regionpic.image_tokens(fake_png(w, h)) >= image_tokens(fake_png(w, h)), (w, h)
    assert regionpic.image_tokens(fake_png(1, 1)) >= 16 and regionpic.image_tokens(b"not a png") == 0
    assert image_tokens(fake_png(28, 28)) == 11 and image_tokens(fake_png(64, 64)) == 11 and image_tokens(fake_png(1344, 576)) == 42 * 18 + 2


def test_a_thin_or_tiny_box_gets_the_page_around_it_so_the_picture_has_a_sane_shape(tmp_path):
    doc = pymupdf.open()
    doc.new_page(width=600, height=5000).insert_text((10, 100), "x" * 50)
    doc.save(tmp_path / "tall.pdf")
    for box in ([10.0, 0.0, 13.0, 5000.0], [0.0, 100.0, 600.0, 103.0], [10.0, 10.0, 13.0, 13.0], [0.0, 4990.0, 3.0, 4993.0]):
        png = regionpic.render_in_child(tmp_path / "tall.pdf", 1, box)
        w, h = regionpic.png_size(png)
        assert min(w, h) >= regionpic.MIN_SIDE_PX and max(w, h) <= regionpic.MAX_SIDE_PX and w * h <= regionpic.MAX_PIXELS, (box, w, h)
        assert max(w, h) <= regionpic.ASPECT_MAX * min(w, h) * 1.05, (box, w, h)


def test_padding_keeps_the_box_inside_the_page_and_in_the_picture():
    page = (0.0, 0.0, 600.0, 800.0)
    x0, y0, x1, y1 = regionpic.padded((300.0, 100.0, 303.0, 700.0), page)   # thin and tall: widened about its middle
    assert x0 < 300 and x1 > 303 and abs((x0 + x1) / 2 - 301.5) < 1e-6 and (y0, y1) == (100.0, 700.0) and (x1 - x0) * regionpic.ASPECT_MAX >= 600
    x0, y0, x1, y1 = regionpic.padded((0.0, 0.0, 3.0, 700.0), page)           # at the page's edge: moved in, not cut
    assert x0 == 0.0 and x1 - x0 >= 700 / regionpic.ASPECT_MAX - 1e-9
    assert regionpic.padded((100.0, 100.0, 300.0, 200.0), page) == (100.0, 100.0, 300.0, 200.0)   # a sane box is left alone
    x0, y0, x1, y1 = regionpic.padded((10.0, 10.0, 13.0, 13.0), page)
    assert x0 <= 10 and x1 >= 13 and y0 <= 10 and y1 >= 13 and min(x1 - x0, y1 - y0) * regionpic.MAX_ZOOM >= regionpic.MIN_SIDE_PX


def test_a_whole_page_is_the_largest_picture_and_it_is_what_the_budget_counts(tmp_path):
    make_region_paper(tmp_path)
    png = regionpic.render_in_child(tmp_path / "library" / PID / "paper.pdf", 1, [0.0, 0.0, 595.0, 842.0])
    w, h = regionpic.png_size(png)
    assert w * h > 0.9 * regionpic.MAX_PIXELS     # lowered to the limit, not to something far below it
    assert regionpic.image_tokens(png) < 1200     # one region cannot take more of the window than this


def test_the_picture_of_a_turned_page_is_cut_from_the_page_as_the_reader_sees_it(tmp_path):
    sizes = make_region_paper(tmp_path, rotate=90)
    assert sizes[0]["width"] > sizes[0]["height"]
    box = [0.0, 0.0, sizes[0]["width"], 100.0]
    png = regionpic.render_in_child(tmp_path / "library" / PID / "paper.pdf", 1, box)
    w, h = regionpic.png_size(png)
    assert w > 5 * h   # a wide strip of the landscape frame, not a tall one


# ---- the renderer is bounded and tells nothing about the server ------------------------------------------------
def fake_child(tmp_path, monkeypatch, source):
    """Make regionpic start `source` (a Python file) instead of itself as the child."""
    script = tmp_path / "child.py"
    script.write_text(source)
    monkeypatch.setattr(regionpic, "__file__", str(script))


def test_a_child_that_never_ends_is_stopped_and_the_error_is_a_fixed_phrase(tmp_path, monkeypatch):
    fake_child(tmp_path, monkeypatch, "import threading\nthreading.Event().wait()\n")
    monkeypatch.setattr(regionpic, "RENDER_LIMIT", 1)
    began = time.monotonic()
    with pytest.raises(regionpic.PictureError) as e:
        regionpic.render_in_child(tmp_path / "x.pdf", 1, BOX)
    assert str(e.value) == "the PDF reader took too long to make the picture" and str(tmp_path) not in str(e.value)
    assert time.monotonic() - began < 30
    assert regionpic._slots.acquire(blocking=False)   # the slot came back
    regionpic._slots.release()


def test_a_crashing_child_is_reported_without_its_own_words_or_paths(tmp_path, monkeypatch, capsys):
    secret = "/Users/someone/private/paper.pdf"
    fake_child(tmp_path, monkeypatch, f"import sys\nprint('Traceback: cannot open {secret}', file=sys.stderr)\nsys.exit(1)\n")
    with pytest.raises(regionpic.PictureError) as e:
        regionpic.render_in_child(tmp_path / "x.pdf", 1, BOX)
    assert str(e.value) == "the PDF reader could not make the picture" and secret not in str(e.value)
    assert secret in capsys.readouterr().err   # the server's own log has it


def test_a_pdf_that_is_not_one_makes_no_picture_and_the_question_is_still_answered_as_text(rsrv, engine):
    rsrv.vision(True)
    (rsrv.dir / "library" / PID / "paper.pdf").write_bytes(b"%PDF-1.4 this is not a pdf at all")
    engine.script(say("From the text."))
    chat, events = ask_region(rsrv)
    assert image_parts(last_body(engine)) == []
    assert of(events, "context")[0]["pictures"] == {"vision": True, "regions": 1, "sent": 0, "tokens": 0,
                                                    "problems": ["the PDF reader could not make the picture"]}
    assert ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"][0]["picture"] == "failed"
    assert str(rsrv.dir) not in json.dumps(ok(rsrv, "GET", f"/api/chats/{chat['id']}"))


def test_the_picture_is_made_before_the_question_lock_is_taken(rsrv, engine):
    rsrv.vision(True)
    chat = new_chat(rsrv, paper=PID)
    rsrv.app.busy.acquire()   # another question is "running": this one cannot start until it is let go
    held = True
    out = {}
    t = threading.Thread(target=lambda: out.update(r=rsrv.chat({"chat_id": chat["id"], "parent_id": None, "message": "q",
                                                               "attachments": [region()]})))
    t.start()
    try:
        deadline = time.monotonic() + 30
        while not rsrv.renders and time.monotonic() < deadline:
            time.sleep(0.01)
        assert rsrv.renders and rsrv.renders[0][2] is True   # the lock was still held by someone else when it was made
        assert "r" not in out
    finally:
        rsrv.app.busy.release()
        held = False
    t.join(30)
    assert not held and out["r"][0] == 200 and len(image_parts(last_body(engine))) == 1


def test_a_picture_that_is_slow_to_make_does_not_hold_up_another_question(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    gate, entered = threading.Event(), threading.Event()

    def stuck(pdf, page, box):
        entered.set()
        gate.wait(60)
        raise regionpic.PictureError("the PDF reader took too long to make the picture")
    monkeypatch.setattr(regionpic, "render_in_child", stuck)
    slow = new_chat(rsrv, paper=PID)
    out = {}
    t = threading.Thread(target=lambda: out.update(r=rsrv.chat({"chat_id": slow["id"], "parent_id": None, "message": "q",
                                                               "attachments": [region()]})))
    t.start()
    assert entered.wait(30)
    other = ask_saved(rsrv, new_chat(rsrv, paper=PID), "A plain question.", parent=None)   # answered while the picture is stuck
    assert of(other, "done") and "r" not in out
    gate.set()
    t.join(30)
    assert out["r"][0] == 200 and of(out["r"][1], "context")[0]["pictures"]["sent"] == 0


# ---- the prefix and the history ---------------------------------------------------------------------------
def test_the_prompt_prefix_is_the_same_with_and_without_a_region(rsrv, engine):
    rsrv.vision(True)
    ask_saved(rsrv, new_chat(rsrv, paper=PID), "A plain question.", parent=None)
    ask_region(rsrv)
    plain, with_region = [r["body"] for r in engine.chat_requests()[-2:]]
    assert len(image_parts(plain)) == 0 and len(image_parts(with_region)) == 1
    first = lambda b: json.dumps([b.get("tools"), b["messages"][0]], sort_keys=True).encode()   # noqa: E731
    assert first(plain) == first(with_region)   # the tools and the paper, byte for byte
    assert plain["messages"][0]["content"] == with_region["messages"][0]["content"]
    assert plain["messages"][0]["content"] == tutor_fixed(rsrv)


def tutor_fixed(t):
    return t.app.build_fixed(PID)[0]


def test_a_follow_up_in_the_same_chat_replays_the_picture_without_making_it_again(rsrv, engine):
    rsrv.vision(True)
    engine.script(say("A curve."), say("The second one rises."))
    chat, _ = ask_region(rsrv)
    (_, _, _, _, first_png) = image_parts(last_body(engine))[0]
    ask_saved(rsrv, chat, "And what about the second curve?")
    body = last_body(engine)
    (img,) = image_parts(body)
    assert img[0] == 1 and img[4] == first_png                       # the first question's message, the same bytes
    assert isinstance(body["messages"][-1]["content"], str)         # the follow-up itself has no picture
    assert "its picture is image 1" in body["messages"][1]["content"][-1]["text"]
    assert len(rsrv.renders) == 1                                    # made once; the second turn took it from memory
    stored = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"]
    assert "pictures" in stored[3]["meta"]["context"] and stored[3]["meta"]["context"]["pictures"]["sent"] == 1
    assert "picture" not in json.dumps([m["meta"].get("attachments") for m in stored[2:3]])


def test_a_follow_up_with_a_model_without_vision_replays_the_text_only(rsrv, engine):
    rsrv.vision(True)
    chat, _ = ask_region(rsrv)
    rsrv.vision(False)   # the reader switched to the other model between the two questions
    events = ask_saved(rsrv, chat, "And now?")
    assert image_parts(last_body(engine)) == []
    assert "no picture of it is available" in last_body(engine)["messages"][1]["content"]
    assert of(events, "context")[0]["pictures"]["vision"] is False


def test_a_turn_dropped_from_the_history_takes_its_picture_with_it(rsrv, engine):
    rsrv.vision(True)
    rsrv.app.CFG["context"] = "whole"   # this window is too small for "auto" to keep the whole paper
    chat, _ = ask_region(rsrv)
    fixed_tokens = rsrv.app.build_fixed(PID)[3]
    # a window so small that the history has no room beside the fixed prompt and the room kept for one tool result
    rsrv.app.CFG["ctx"] = fixed_tokens + rsrv.app.CFG["max_gen"] + rsrv.app.RESERVE_TOOL + rsrv.app.MARGIN + 150
    events = ask_saved(rsrv, chat, "Short?")
    assert of(events, "context")[0]["dropped_turns"] and image_parts(last_body(engine)) == []


def test_the_pictures_count_in_the_budget_and_a_question_they_do_not_fit_is_refused_plainly(rsrv, engine):
    rsrv.vision(True)
    rsrv.app.CFG["context"] = "whole"   # this window is too small for "auto" to keep the whole paper
    pic = regionpic.image_tokens(regionpic.render_in_child(rsrv.dir / "library" / PID / "paper.pdf", 1, BOX))
    text = chats.prompt_text("q", [{"type": "region", "page": 1, "box": BOX, "text": f"[b900] {TEXT_UNDER}"}], {0: 1})
    room = rsrv.app.count_tokens(text) + 8 + pic // 2   # the text fits; the text with its picture does not
    rsrv.app.CFG["ctx"] = rsrv.app.build_fixed(PID)[3] + rsrv.app.CFG["max_gen"] + rsrv.app.RESERVE_TOOL + rsrv.app.MARGIN + room
    chat = new_chat(rsrv, paper=PID)
    status, events = rsrv.chat({"chat_id": chat["id"], "parent_id": None, "message": "q", "attachments": [region()]})
    assert status == 200 and of(events, "error") and "of them for its pictures" in of(events, "error")[0]["message"]
    assert engine.chat_requests() == []   # nothing was sent that the window could not hold


def test_the_context_counts_the_tokens_of_the_picture_beside_the_text(rsrv, engine):
    rsrv.vision(True)
    _, events = ask_region(rsrv)
    ctx = of(events, "context")[0]
    (_, _, _, _, png) = image_parts(last_body(engine))[0]
    chat_text = chats.prompt_text("What does this show?", [{"type": "region", "page": 1, "box": BOX, "text": f"[b900] {TEXT_UNDER}"}], {0: 1})
    assert ctx["history_tokens"] == rsrv.app.count_tokens(chat_text) + 8 + regionpic.image_tokens(png)
    assert ctx["pictures"]["tokens"] == regionpic.image_tokens(png) > 0


def test_a_model_that_has_pictures_only_by_the_time_the_lock_is_taken_gets_text_and_no_child_is_started_under_the_lock(rsrv, engine, monkeypatch):
    seen = iter([False])   # the check before the lock: no pictures; every later one: pictures (a switch in between)
    monkeypatch.setattr(rsrv.app.MODELS, "loaded_has_vision", lambda: next(seen, True))
    chat, events = ask_region(rsrv)
    assert rsrv.renders == [] and image_parts(last_body(engine)) == []
    assert of(events, "context")[0]["pictures"] == {"vision": True, "regions": 1, "sent": 0, "tokens": 0, "problems": [regionpic.NOT_MADE]}
    (a,) = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"]
    assert a["picture"] == "failed" and a["picture_why"] == regionpic.NOT_MADE
    assert "no picture of it is available" in last_body(engine)["messages"][-1]["content"]


def test_the_stateless_form_starts_no_child_under_the_lock_either(rsrv, engine, monkeypatch):
    seen = iter([False])
    monkeypatch.setattr(rsrv.app.MODELS, "loaded_has_vision", lambda: next(seen, True))
    status, events = stateless(rsrv, [{"role": "user", "content": "q", "attachments": [region()]}])
    assert status == 200 and rsrv.renders == [] and image_parts(last_body(engine)) == []
    assert of(events, "context")[0]["pictures"]["problems"] == [regionpic.NOT_MADE]


def test_a_picture_made_for_an_earlier_question_is_still_used_when_the_switch_lands_late(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    chat, _ = ask_region(rsrv)
    assert len(rsrv.renders) == 1
    seen = iter([False])
    monkeypatch.setattr(rsrv.app.MODELS, "loaded_has_vision", lambda: next(seen, True))
    ask_saved(rsrv, chat, "And again?")
    assert len(rsrv.renders) == 1 and len(image_parts(last_body(engine))) == 1   # from the memory, no child


# ---- a region that fails is not tried again and again ---------------------------------------------------
COLUMN = [[60.0, 100.0 + 50 * k, 360.0, 140.0 + 50 * k] for k in range(3)]


def failing_renders(monkeypatch, why="the PDF reader took too long to make the picture", lasting=True):
    calls = []

    def failing(pdf, page, box):
        calls.append((page, tuple(box)))
        raise regionpic.PictureError(why, lasting=lasting)   # each of these stands for up to 25 s
    monkeypatch.setattr(regionpic, "render_in_child", failing)
    return calls


def test_a_region_that_failed_is_not_rendered_again_by_the_later_questions_of_the_chat(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    calls = failing_renders(monkeypatch)
    chat = new_chat(rsrv, paper=PID)
    for n in range(4):
        ask_saved(rsrv, chat, f"q{n}", attachments=[region([b[0] + n, b[1], b[2] + n, b[3]]) for b in COLUMN])
    assert len(calls) == 12 == len(set(calls))   # twelve different regions, each tried once
    ask_saved(rsrv, chat, "a plain follow-up")
    ask_saved(rsrv, chat, "and another")
    assert len(calls) == 12


def test_the_failures_of_a_chat_are_remembered_for_every_chat_until_the_file_changes(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    calls = failing_renders(monkeypatch)
    ask_region(rsrv)
    ask_region(rsrv)
    assert len(calls) == 1
    pdf = rsrv.dir / "library" / PID / "paper.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\n%changed")
    ask_region(rsrv)
    assert len(calls) == 2   # another file: the region is tried again


def test_a_trouble_of_the_moment_is_not_remembered_against_the_region(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    calls = failing_renders(monkeypatch, why="too many pictures are being made at once", lasting=False)
    ask_region(rsrv)
    ask_region(rsrv)
    assert len(calls) == 2


def test_the_tries_of_one_request_are_limited_even_when_every_one_fails(rsrv, engine, monkeypatch):
    rsrv.vision(True)
    calls = failing_renders(monkeypatch)
    messages = []
    for k in range(4):
        messages += [{"role": "user", "content": f"q{k}", "attachments": [region([b[0] + k, b[1], b[2] + k, b[3]]) for b in COLUMN]},
                     {"role": "assistant", "content": f"a{k}"}]
    assert stateless(rsrv, [*messages, {"role": "user", "content": "last"}])[0] == 200
    assert len(calls) == regionpic.MAX_PER_REQUEST   # the limit counts tries, not successes


def test_the_memory_of_failures_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(regionpic.Pictures, "_failed", regionpic.OrderedDict())
    monkeypatch.setattr(regionpic, "FAILED_SIZE", 4)
    make_region_paper(tmp_path)
    calls = failing_renders(monkeypatch)
    pics = regionpic.Pictures(tmp_path / "library" / PID / "paper.pdf")
    for k in range(10):
        assert pics.get(1, [60.0, 100.0 + k, 360.0, 160.0 + k]) is None
    assert len(calls) == 10 and len(regionpic.Pictures._failed) == 4
    assert regionpic.Pictures(pics.pdf).get(1, [60.0, 109.0, 360.0, 169.0]) is None and len(calls) == 10   # the newest is still known


def test_with_make_false_no_child_is_started_and_the_region_goes_as_text(tmp_path, monkeypatch):
    make_region_paper(tmp_path)
    calls = failing_renders(monkeypatch)
    pics = regionpic.Pictures(tmp_path / "library" / PID / "paper.pdf")
    assert pics.get(1, BOX, make=False) is None and calls == [] and pics.why_not(1, BOX) == regionpic.NOT_MADE


# ---- the child's slot and the OS ---------------------------------------------------------------------------
def test_the_slot_comes_back_when_the_temp_file_cannot_be_made(tmp_path, monkeypatch):
    def broken(**kw):
        raise OSError(24, "Too many open files")
    monkeypatch.setattr(regionpic.tempfile, "mkstemp", broken)
    with pytest.raises(regionpic.PictureError) as e:
        regionpic.render_in_child(tmp_path / "x.pdf", 1, BOX)
    assert str(e.value) == "the picture could not be made on this machine" and e.value.lasting is False
    assert regionpic._slots.acquire(blocking=False)
    regionpic._slots.release()


def test_a_process_that_cannot_be_started_is_a_picture_error_not_a_crash_and_leaves_no_file(tmp_path, monkeypatch):
    def broken(*a, **kw):
        raise OSError(35, "Resource temporarily unavailable")
    monkeypatch.setattr(regionpic.subprocess, "Popen", broken)
    monkeypatch.setattr(regionpic.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(regionpic.PictureError) as e:
        regionpic.render_in_child(tmp_path / "x.pdf", 1, BOX)
    assert str(e.value) == "the picture could not be made on this machine" and str(tmp_path) not in str(e.value)
    assert list(tmp_path.glob("region-*")) == []
    assert regionpic._slots.acquire(blocking=False)
    regionpic._slots.release()


# ---- what the stored question says -----------------------------------------------------------------------------
def test_a_regenerated_answer_on_a_model_without_pictures_updates_the_mark_of_the_question(rsrv, engine):
    rsrv.vision(True)
    chat, events = ask_region(rsrv)
    question = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]
    assert question["meta"]["attachments"][0]["picture"] == "sent"
    rsrv.vision(False)   # the reader switched to the other model, then asked for another answer
    ask_saved(rsrv, chat, parent=question["id"], regenerate=True)
    assert image_parts(last_body(engine)) == []
    (a,) = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"]
    assert a["picture"] == "text_only" and "picture_why" not in a and a["box"] == BOX and "text" in a


# ---- the stateless form --------------------------------------------------------------------------------------
def stateless(t, messages, **extra):
    return t.chat({"paper": PID, "messages": messages, **extra})


def test_the_stateless_form_sends_the_picture_too_and_replays_it_from_the_history_the_client_sends(rsrv, engine):
    rsrv.vision(True)
    engine.script(say("A curve."), say("The second."))
    status, events = stateless(rsrv, [{"role": "user", "content": "What is this?", "attachments": [region()]}])
    assert status == 200 and of(events, "done")
    (_, _, w, h, png) = image_parts(last_body(engine))[0]
    assert of(events, "context")[0]["pictures"]["sent"] == 1 and f"[b900] {TEXT_UNDER}" in last_body(engine)["messages"][-1]["content"][-1]["text"]
    status, events = stateless(rsrv, [{"role": "user", "content": "What is this?", "attachments": [region()]},
                                      {"role": "assistant", "content": "A curve."}, {"role": "user", "content": "And the second?"}])
    assert status == 200
    (img,) = image_parts(last_body(engine))
    assert img[0] == 1 and img[4] == png and len(rsrv.renders) == 1


def test_the_stateless_form_without_vision_is_text_only_and_a_plain_request_is_unchanged(rsrv, engine):
    status, events = stateless(rsrv, [{"role": "user", "content": "q", "attachments": [region()]}])
    assert status == 200 and image_parts(last_body(engine)) == []
    assert "no picture of it is available" in last_body(engine)["messages"][-1]["content"]
    assert of(events, "context")[0]["pictures"]["vision"] is False
    stateless(rsrv, [{"role": "user", "content": "just text"}])
    assert last_body(engine)["messages"][-1]["content"] == "just text"


@pytest.mark.parametrize("messages, code, why", [
    ([{"role": "user", "content": "q", "attachments": [region(BOX, 9)]}], 400, "page 9"),
    ([{"role": "user", "content": "q", "attachments": [region([0.0, 0.0, 900.0, 50.0])]}], 400, "outside page 1"),
    ([{"role": "user", "content": "q", "attachments": [region()] * 4}], 400, "at most 3 regions"),
    ([{"role": "assistant", "content": "a", "attachments": [region()]}, {"role": "user", "content": "q"}], 400, "only a question"),
    ([{"role": "user", "content": "q", "attachments": [{**region(), "image": "0123456789abcdef.png"}]}], 400, "unknown image"),
    ([{"role": "user", "content": "q", "attachments": "region"}], 400, "attachments must be a list"),
])
def test_the_stateless_form_refuses_bad_attachments_before_the_lock(rsrv, engine, messages, code, why):
    rsrv.vision(True)
    status, err = stateless(rsrv, messages)
    assert status == code and why in err["error"] and engine.chat_requests() == [] and rsrv.renders == []


def test_the_stateless_form_refuses_a_region_of_an_unknown_paper(rsrv, engine):
    status, err = rsrv.chat({"paper": "no-such-paper", "messages": [{"role": "user", "content": "q", "attachments": [region()]}]})
    assert status == 404 and "unknown paper" in err["error"] and engine.chat_requests() == []


def test_nothing_from_the_browser_can_carry_picture_bytes_or_a_path_to_the_engine(rsrv, engine):
    rsrv.vision(True)
    evil = base64.b64encode(b"\x89PNG\r\n\x1a\nNOT A REAL PICTURE").decode()
    msg = {"role": "user", "content": "q", "images": [evil], "image": evil, "png": evil, "path": "/etc/passwd",
           "attachments": [{**region(), "image_b64": evil, "path": "/etc/passwd", "url": "file:///etc/passwd", "png": evil}]}
    status, events = stateless(rsrv, [msg])
    assert status == 200
    sent = image_parts(last_body(engine))
    assert len(sent) == 1 and sent[0][4][:8] == b"\x89PNG\r\n\x1a\n" and regionpic.png_size(sent[0][4]) is not None
    assert evil not in json.dumps(last_body(engine)) and "/etc/passwd" not in json.dumps(last_body(engine))
    # a message whose content is a list of parts (an image part) is refused as it always was
    engine.reset()
    status, events = stateless(rsrv, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + evil}}]}])
    assert of(events, "error") and engine.chat_requests() == []
    # and a saved question's attachments are rebuilt by the server from what it accepts: no extra key is stored
    chat = new_chat(rsrv, paper=PID)
    ask_saved(rsrv, chat, "q", parent=None, attachments=[{**region(), "image_b64": evil, "path": "/etc/passwd", "text": "FORGED"}])
    (a,) = ok(rsrv, "GET", f"/api/chats/{chat['id']}")["messages"][0]["meta"]["attachments"]
    assert set(a) == {"type", "page", "box", "image", "text", "picture"} and "FORGED" not in a["text"]


def test_the_pictures_of_a_request_are_limited_and_the_newest_come_first(rsrv, engine):
    rsrv.vision(True)
    n = regionpic.MAX_PER_REQUEST
    messages = []
    for k in range(n // chats.MAX_REGIONS + 2):
        messages += [{"role": "user", "content": f"q{k}", "attachments": [region([60.0, 100.0 + k, 360.0, 160.0 + k])] * chats.MAX_REGIONS},
                     {"role": "assistant", "content": f"a{k}"}]
    messages.append({"role": "user", "content": "last"})
    assert stateless(rsrv, messages)[0] == 200
    sent = image_parts(last_body(engine))
    assert len(sent) <= n
    assert [i for i, *_ in sent] == sorted(i for i, *_ in sent)
    assert sent and sent[-1][0] == max(i for i, *_ in sent)
    assert "no picture of it is available" in last_body(engine)["messages"][1]["content"]   # the oldest went without
