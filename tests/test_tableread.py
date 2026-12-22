"""tableread.py on PDFs built inside the tests (made-up items and numbers, no real papers, no model, no network)."""
import json
import os
import sqlite3
import stat

import pymupdf
import pytest

import library
import tableread as T
from pdfparse import parse_pdf, table_text

W, H = 612, 792
PROSE = ("Entries were sorted into sets before any measurement was taken and the sorting was repeated "
         "by a second person so that the two lists could be compared line by line afterwards.")
HEAD = ["Item", "Group 1", "Group 2"]
ROWS = [["Item A", "12.5", "1,234"], ["Item B", "7.25", "88%"], ["Item C", "-3.1", "40.0"]]
XS = [72, 200, 300]


def make_pdf(path, rotate=0, caption="Table 1: Items per group.", table=True, spin=0, below=PROSE):
    """A page with a paragraph, a caption, a table of words laid out at known places, a paragraph below.
    spin 90/270 draws all of it turned on an unrotated page; rotate sets the page's /Rotate."""
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    kw = {"rotate": spin} if spin else {}

    def put(x, y, s, size=9):
        if spin:   # the landscape-style layout (x right, y down) turned onto the portrait page
            p = pymupdf.Point(y, H - x) if spin == 90 else pymupdf.Point(W - y, x)
        else:
            p = pymupdf.Point(x, y)
        page.insert_text(p, s, fontsize=size, fontname="helv", **kw)

    put(72, 80, PROSE)
    if caption:
        put(72, 118, caption)
    if table:
        for r, row in enumerate([HEAD] + ROWS):
            for x, cell in zip(XS, row):
                put(x, 140 + 16 * r, cell)
    if below:
        put(72, 240, below)
    if rotate:
        page.set_rotation(rotate)
    doc.save(path)
    doc.close()
    return path


def displayed_box(pdf, texts, pad=1.0):
    """Union box, in the displayed frame, of the words whose text is in `texts`."""
    with pymupdf.open(pdf) as doc:
        ws = [w for w in T.page_words(doc[0]) if w[4] in texts]
    return [min(w[0] for w in ws) - pad, min(w[1] for w in ws) - pad, max(w[2] for w in ws) + pad, max(w[3] for w in ws) + pad]


TABLE_WORDS = set(HEAD[0:1] + ["Group", "1", "2", "Item", "A", "B", "C", "12.5", "1,234", "7.25", "88%", "-3.1", "40.0"])


def block(i, typ, bbox, text="", page=1, label=None, caption=None):
    return {"id": f"b{i}", "type": typ, "page": page, "bbox": bbox, "text": text, "label": label, "caption": caption, "zone": "body"}


def paper_blocks(pdf, table_bbox=None, text="- Item = Item A; Group 1 = 12.5"):
    cap = block(2, "caption", displayed_box(pdf, {"Table", "1:", "Items", "per", "group."}, 0), "Table 1: Items per group.", label="Table 1")
    cap["bbox"][2] = 540                                   # a caption block spans its column
    tb = block(3, "table", table_bbox or displayed_box(pdf, TABLE_WORDS, 0), text, label="Table 1", caption="b2")
    para = block(1, "paragraph", [72, 70, 540, 84], PROSE)
    below = block(4, "paragraph", [72, 230, 540, 244], PROSE)
    return [para, cap, tb, below]


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "t.pdf")


def job_for(pdf, blocks, which="b3"):
    return next(j for j in T.table_jobs(pdf, blocks) if j["block"] == which)


# ---- boxes -------------------------------------------------------------------
def test_box_is_the_parser_box_plus_margin_and_holds_the_table_words(pdf):
    blocks = paper_blocks(pdf)
    job = job_for(pdf, blocks)
    tb = blocks[2]["bbox"]
    assert job["box"][0] <= tb[0] - T.MARGIN + 1e-6 and job["box"][2] >= tb[2] + T.MARGIN - 1e-6
    assert sorted(job["words"]) == sorted(w for r in [HEAD] + ROWS for c in r for w in c.split())
    assert not job["fallback"] and job["page"] == 1 and job["text"].startswith("- Item")


def test_a_word_the_box_cuts_is_taken_whole(pdf):
    with pymupdf.open(pdf) as doc:
        words = T.page_words(doc[0])
    w = next(w for w in words if w[4] == "1,234")
    box = displayed_box(pdf, TABLE_WORDS, 0)
    box[2] = w[0] + 0.6 * (w[2] - w[0]) - T.MARGIN        # the margin box ends 60% into the word
    blocks = paper_blocks(pdf, table_bbox=box)
    assert "1,234" in T.cut_words(words, T._table_box(blocks[2], blocks[1]))   # the plain rule cuts it
    job = job_for(pdf, blocks)
    assert T.cut_words(words, job["box"]) == [] and "1,234" in job["words"]


def test_a_word_touching_the_edge_on_a_line_inside_is_taken(pdf):
    with pymupdf.open(pdf) as doc:
        words = T.page_words(doc[0])
    w = next(w for w in words if w[4] == "40.0")
    box = displayed_box(pdf, TABLE_WORDS, 0)
    box[2] = w[0] + 0.3 * (w[2] - w[0]) - T.MARGIN         # only 30% of the word is inside
    blocks = paper_blocks(pdf, table_bbox=box)
    assert T._snap(words, T._table_box(blocks[2], blocks[1])) != T._table_box(blocks[2], blocks[1])
    job = job_for(pdf, blocks)
    assert "40.0" in job["words"] and T.cut_words(words, job["box"]) == []


def test_the_edge_rule_alone_matters(pdf):
    # the half-inside rule leaves a 30% word cut; only the edge rule takes it
    with pymupdf.open(pdf) as doc:
        words = T.page_words(doc[0])
    w = next(w for w in words if w[4] == "40.0")
    box = displayed_box(pdf, TABLE_WORDS, 0)
    box[2] = w[0] + 0.3 * (w[2] - w[0])
    near = [w2 for w2 in words if 0.5 <= T._area(T._inter(w2[:4], box)) / max(T._area(w2[:4]), 1e-9) < 1]
    assert near == []                                       # nothing at least half inside is cut
    assert "40.0" in T.cut_words(words, box)
    assert T.cut_words(words, T._snap(words, box)) == []


def test_the_caption_is_never_in_the_box(pdf):
    blocks = paper_blocks(pdf)
    blocks[2]["bbox"][1] = blocks[1]["bbox"][3] + 1          # the table box starts 1 pt under the caption: the margin would reach into it
    job = job_for(pdf, blocks)
    assert not {"Table", "1:", "Items", "per", "group."} & set(job["words"])
    assert job["box"][1] >= blocks[1]["bbox"][3]


def test_the_box_is_clipped_to_the_page(pdf):
    blocks = paper_blocks(pdf, table_bbox=[-30, 130, W + 40, 190])
    job = job_for(pdf, blocks)
    assert job["box"][0] >= 0 and job["box"][2] <= W and job["box"][1] >= 0 and job["box"][3] <= H


def same_picture(a, b):
    a, b = pymupdf.Pixmap(a), pymupdf.Pixmap(b)
    assert abs(a.width - b.width) <= 8 and abs(a.height - b.height) <= 8 and a.width > a.height
    n = min(len(a.samples), len(b.samples))
    return sum(abs(x - y) for x, y in zip(a.samples[:n], b.samples[:n])) / n


@pytest.mark.parametrize("spin, rotate", [(90, 90), (270, 270)])
def test_a_page_with_rotate_whose_displayed_frame_is_upright_is_cut_as_it_shows(tmp_path, spin, rotate):
    # blocks.json boxes are in the displayed frame; here the /Rotate turns the sideways drawing upright
    up = make_pdf(tmp_path / "up.pdf")
    pdf = make_pdf(tmp_path / "r.pdf", spin=spin, rotate=rotate)
    job = job_for(pdf, paper_blocks(pdf))
    assert sorted(job["words"]) == sorted(w for r in [HEAD] + ROWS for c in r for w in c.split())
    with pymupdf.open(pdf) as doc:
        assert T._text_dir(doc[0], job["box"]) == (1, 0)     # shows upright: no turn needed
    assert same_picture(T.render(up, job_for(up, paper_blocks(up))), T.render(pdf, job)) < 12


@pytest.mark.parametrize("rotate", [90, 270])
def test_a_page_with_rotate_that_shows_text_sideways_is_turned_upright(tmp_path, rotate):
    up = make_pdf(tmp_path / "up.pdf")
    pdf = make_pdf(tmp_path / "r.pdf", rotate=rotate)
    job = job_for(pdf, paper_blocks(pdf))
    assert sorted(job["words"]) == sorted(w for r in [HEAD] + ROWS for c in r for w in c.split())
    with pymupdf.open(pdf) as doc:
        assert T._text_dir(doc[0], job["box"]) != (1, 0)
    assert same_picture(T.render(up, job_for(up, paper_blocks(up))), T.render(pdf, job)) < 12


@pytest.mark.parametrize("spin", [90, 270])
def test_sideways_text_is_turned_upright(tmp_path, spin):
    up = make_pdf(tmp_path / "up.pdf")
    side = make_pdf(tmp_path / "side.pdf", spin=spin)
    jb = job_for(up, paper_blocks(up))
    sb = job_for(side, paper_blocks(side))
    a, b = pymupdf.Pixmap(T.render(up, jb)), pymupdf.Pixmap(T.render(side, sb))
    assert a.width > a.height                                # a wide table, upright
    assert b.width > b.height and abs(a.width - b.width) <= 8 and abs(a.height - b.height) <= 8
    n = min(len(a.samples), len(b.samples))
    diff = sum(abs(x - y) for x, y in zip(a.samples[:n], b.samples[:n])) / n
    assert diff < 12                                         # the same picture; a wrong turn would be near 60+
    assert sb["words"] and set(sb["words"]) >= {"Item", "12.5"}


def test_two_table_blocks_over_one_picture_share_it(pdf):
    blocks = paper_blocks(pdf)
    whole = blocks[2]["bbox"]
    low = [whole[0], whole[1] + 0.5 * (whole[3] - whole[1]), whole[2], whole[3]]   # the lower half: all of it inside the whole
    blocks.insert(3, block(5, "table", low, "- Item = Item C; Group 1 = -3.1"))
    jobs = {j["block"]: j for j in T.table_jobs(pdf, blocks)}
    assert jobs["b3"]["shares"] is None and jobs["b5"]["shares"] == "b3"
    assert set(jobs["b3"]["words"]) >= {"Group", "12.5", "40.0"}            # the first one's picture holds the whole table


def test_the_picture_of_the_first_covers_both_crops(pdf):
    blocks = paper_blocks(pdf)
    whole = blocks[2]["bbox"]
    # the second box reaches 10 points further down: it overlaps the first by 85% of the smaller one
    blocks.insert(3, block(5, "table", [whole[0], whole[1] + 4, whole[2], whole[3] + 10], "- x"))
    jobs = {j["block"]: j for j in T.table_jobs(pdf, blocks)}
    assert jobs["b5"]["shares"] == "b3"
    assert jobs["b3"]["box"][3] >= whole[3] + 10 + T.MARGIN - 1e-6 or jobs["b3"]["box"][3] >= jobs["b5"]["box"][3] - 1e-6


def test_crops_that_overlap_less_than_the_threshold_or_lie_on_other_pages_are_two_pictures(pdf):
    blocks = paper_blocks(pdf)
    whole = blocks[2]["bbox"]
    h = whole[3] - whole[1]
    top = [whole[0], whole[1], whole[2], whole[1] + 0.55 * h]
    bottom = [whole[0], whole[1] + 0.45 * h, whole[2], whole[3]]     # the two halves overlap by 10% of the table
    jobs = T.table_jobs(pdf, [blocks[0], blocks[1], dict(blocks[2], bbox=top, id="b3"), block(5, "table", bottom, "- x"), blocks[3]])
    assert [j["shares"] for j in jobs] == [None, None]
    other_page = block(5, "table", whole, "- x", page=2)
    with pymupdf.open() as doc:
        doc.insert_pdf(pymupdf.open(pdf))
        doc.insert_pdf(pymupdf.open(pdf))
        two = pdf.with_name("two.pdf")
        doc.save(two)
    assert [j["shares"] for j in T.table_jobs(two, blocks + [other_page])] == [None, None]


def test_a_chain_of_overlapping_crops_is_one_picture_and_the_first_reads_the_union(pdf):
    blocks = paper_blocks(pdf)
    whole = blocks[2]["bbox"]
    # each crop is shifted down from the last by a few points: the third overlaps the first by less than the threshold
    # (15 of 60 points are out) but overlaps the union of the two before it by more
    for n, dy in ((5, 8), (6, 16)):
        blocks.insert(3 + n - 5, block(n, "table", [whole[0], whole[1] + dy, whole[2], whole[3] + dy], f"- x{n}"))
    jobs = {j["block"]: j for j in T.table_jobs(pdf, blocks)}
    assert jobs["b3"]["shares"] is None and jobs["b5"]["shares"] == "b3" and jobs["b6"]["shares"] == "b3"
    assert jobs["b3"]["box"][3] >= whole[3] + 16 and jobs["b3"]["box"][3] >= jobs["b6"]["box"][3] - 1e-6


@pytest.mark.parametrize("boxes, expected", [
    ([[0, 0, 100, 100], [0, 15, 100, 115], [0, 30, 100, 130]], {1: 0, 2: 0}),                  # a chain of 85% overlaps
    ([[0, 0, 100, 100], [0, 15, 100, 115], [0, 30, 100, 130], [0, 45, 100, 145]], {1: 0, 2: 0, 3: 0}),
    ([[0, 0, 100, 100]] * 3, {1: 0, 2: 0}),
    ([[0, 0, 100, 200], [0, 0, 100, 90], [0, 100, 100, 200]], {1: 0, 2: 0}),                  # two pieces inside the whole
    ([[0, 0, 100, 100], [0, 98, 100, 200]], {}),                                                # two tables touching at the margins
    ([[0, 0, 100, 100], [50, 50, 50, 50]], {}),                                                 # no area
    ([[0, 0, 100, 100], [0, 15, 100, 115], [0, 30, 100, 130], [0, 45, 100, 145], [0, 60, 100, 160]],
     {1: 0, 2: 0, 3: 0}),                                                                       # the union is bounded: a fifth stacked table is another
])
def test_shared_groups_chain_while_the_union_stays_one_table(boxes, expected):
    assert T._shared([(1, b) for b in boxes]) == expected


def test_crops_on_other_pages_never_share_whatever_their_areas():
    assert T._shared([(1, [0, 0, 100, 100]), (2, [0, 0, 100, 100]), (2, [0, 0, 0, 0])]) == {}
    assert T._shared([(1, [0, 0, 100, 100]), (2, [0, 0, 100, 100]), (1, [0, 5, 100, 105])]) == {2: 0}


def test_a_change_of_the_link_changes_the_hash_of_both_blocks_that_were_linked(pdf):
    def hashes(second_box):
        blocks = paper_blocks(pdf)
        whole = blocks[2]["bbox"]
        blocks.insert(3, block(5, "table", second_box(whole), "- x"))
        return {j["block"]: j for j in T.table_jobs(pdf, blocks)}
    linked = hashes(lambda w: [w[0], w[1] + 4, w[2], w[3] + 10])
    assert linked["b5"]["shares"] == "b3"
    # only the second block's box changes, so that it no longer overlaps the first: its own hash would say so alone, but
    # the first block's reading holds both blocks' rows and must be read again too
    apart = hashes(lambda w: [w[0], w[3] + 30, w[2], w[3] + 60])
    assert apart["b5"]["shares"] is None and apart["b3"]["shares"] is None
    assert apart["b3"]["hash"] != linked["b3"]["hash"] and apart["b5"]["hash"] != linked["b5"]["hash"]
    # the same link again: the same hashes; both start with the block's own hash
    again = hashes(lambda w: [w[0], w[1] + 4, w[2], w[3] + 10])
    assert [again[k]["hash"] for k in ("b3", "b5")] == [linked[k]["hash"] for k in ("b3", "b5")]
    assert linked["b3"]["hash"].startswith(T.block_hash(paper_blocks(pdf)[2]) + ":") and ":" not in apart["b3"]["hash"]
    # a third block joining the group changes the first's hash too
    blocks = paper_blocks(pdf)
    whole = blocks[2]["bbox"]
    blocks.insert(3, block(5, "table", [whole[0], whole[1] + 4, whole[2], whole[3] + 10], "- x"))
    blocks.insert(4, block(6, "table", [whole[0], whole[1] + 6, whole[2], whole[3] + 12], "- y"))
    three = {j["block"]: j for j in T.table_jobs(pdf, blocks)}
    assert three["b6"]["shares"] == "b3" and three["b3"]["hash"] != linked["b3"]["hash"]


def test_a_stored_reading_made_with_a_link_is_stale_when_the_link_is_gone_and_the_library_still_accepts_it(store):
    v = T.reader_version("m")
    block_hash = "0123456789ab"
    store.put(PID, v, record("b3", jobhash=block_hash + ":aaaaaaaa"))
    linked, alone = {"b3": block_hash + ":aaaaaaaa"}, {"b3": block_hash}
    assert store.pending(PID, ["b3"], v, linked) == [] and set(store.get(PID, v, linked)) == {"b3"}
    assert store.pending(PID, ["b3"], v, alone) == ["b3"] and store.get(PID, v, alone) == {}      # the queue sees the change
    assert store.pending(PID, ["b3"], v, {"b3": block_hash + ":bbbbbbbb"}) == ["b3"]
    assert set(store.get(PID, v, alone, plain=True)) == {"b3"}                       # the library has only the block
    assert store.get(PID, v, {"b3": "ffffffffffff"}, plain=True) == {}               # but not a reading made for another block


def test_a_shared_table_records_follow_the_reading_of_the_first():
    job = {"block": "b5", "text": "- parser", "fallback": False}
    for status in ("replaced", "same", "unchecked"):
        rec = T.shared_record(job, {"status": status, "reason": None, "text": "x"})
        assert (rec["status"], rec["text"], rec["reason"]) == ("merged", T.SHARED_ROWS, "shared_picture")
    rec = T.shared_record(job, {"status": "kept", "reason": "lost_numbers", "text": "- other"})
    assert (rec["status"], rec["text"], rec["reason"]) == ("kept", "- parser", "lost_numbers")
    assert "merged" in T.STATUSES


def test_a_caption_with_no_table_block_gets_a_fallback_job(tmp_path):
    pdf = make_pdf(tmp_path / "f.pdf")
    blocks = [b for b in paper_blocks(pdf) if b["type"] != "table"]
    jobs = T.table_jobs(pdf, blocks)
    assert [j["block"] for j in jobs] == ["b2"] and jobs[0]["fallback"] and jobs[0]["text"] == ""
    assert set(jobs[0]["words"]) >= {"12.5", "1,234", "Group", "40.0"}
    assert not {"Table", "Items"} & set(jobs[0]["words"]) and not set(PROSE.split()) & set(jobs[0]["words"])
    # a caption that has its table block gets no second job; a figure caption none at all
    assert [j["fallback"] for j in T.table_jobs(pdf, paper_blocks(pdf))] == [False]
    figs = [dict(b, label="Figure 1") if b["type"] == "caption" else b for b in blocks]
    assert T.table_jobs(pdf, figs) == []


def test_a_caption_below_its_table_is_found_by_the_convention_of_the_paper(tmp_path):
    pdf = tmp_path / "b.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_text((72, 80), PROSE, fontsize=9, fontname="helv")
    for r, row in enumerate([HEAD] + ROWS):
        for x, cell in zip(XS, row):
            page.insert_text((x, 140 + 16 * r), cell, fontsize=9, fontname="helv")
    page.insert_text((72, 230), "Table 1: Items per group.", fontsize=9, fontname="helv")
    page.insert_text((72, 300), PROSE, fontsize=9, fontname="helv")
    doc.save(pdf)
    cap_box = displayed_box(pdf, {"Table", "1:", "Items", "per", "group."}, 0)
    cap_box[2] = 540
    # one captioned table (caption below) elsewhere sets the convention
    first = block(1, "table", [72, 400, 400, 440], "- a = 1", label="Table 0", caption="b2")
    cap0 = block(2, "caption", [72, 445, 300, 455], "Table 0: x", label="Table 0")
    cap = block(3, "caption", cap_box, "Table 1: Items per group.", label="Table 1")
    other = block(4, "paragraph", [72, 292, 540, 304], PROSE)
    top = block(5, "paragraph", [72, 70, 540, 84], PROSE)
    jobs = [j for j in T.table_jobs(pdf, [top, first, cap0, cap, other]) if j["fallback"]]
    assert len(jobs) == 1 and jobs[0]["block"] == "b3" and jobs[0]["box"][3] <= cap_box[1]
    assert {"12.5", "40.0"} <= set(jobs[0]["words"])


# ---- the picture ---------------------------------------------------------------
def test_render_gives_a_png_of_the_box_within_the_cap(pdf):
    job = job_for(pdf, paper_blocks(pdf))
    data = T.render(pdf, job)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    px = pymupdf.Pixmap(data)
    assert abs(px.width - (job["box"][2] - job["box"][0]) * 300 / 72) < 3
    big = dict(job, box=[0, 0, W, H])                        # a whole page at 300 dpi would be 8.4 Mpx
    px = pymupdf.Pixmap(T.render(pdf, big))
    assert px.width * px.height <= T.MAX_PIXELS and px.width * px.height > 0.9 * T.MAX_PIXELS and max(px.width, px.height) <= T.MAX_SIDE


# ---- the reading -------------------------------------------------------------
def reply(text, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": text}}]}


GOOD = "| Item | Group 1 | Group 2 |\n|---|---|---|\n| **Item A** | 12.5 | 1,234 |\n| Item B | 7.25 | 88% |\n| Item C | -3.1 | 40.0 |"


def test_the_estimate_counts_a_token_per_digit_and_symbol_and_one_and_a_half_per_run_of_letters():
    assert T.estimate_tokens([]) == T.TOKEN_OVERHEAD == 300
    cell = T.CELL_TOKENS
    assert T.estimate_tokens(["table"]) == 300 + cell + 1.5
    assert T.estimate_tokens(["12.5"]) == 300 + cell + 4
    assert T.estimate_tokens(["1,234%"]) == 300 + cell + 6
    assert T.estimate_tokens(["a-b"]) == 300 + cell + 1 + 2 * 1.5   # two runs of letters and the hyphen
    assert T.estimate_tokens(["nDCG@10"]) == 300 + cell + 3 + 1.5   # one run of letters, '@' and two digits
    assert T.estimate_tokens(["τ", "x"]) == 300 + 2 * (cell + 1.5)   # letters of any script


def test_a_table_fits_by_its_estimated_tokens_not_by_its_words():
    assert T.MAX_TOKENS == 4096
    text = ["alpha", "beta", "gamma", "delta"]
    mostly_text = [text[i % 4] for i in range(600)] + ["12.5"] * 100   # 700 words, 2650 tokens
    mostly_numbers = ["12.34"] * 650   # 650 words, 4850 tokens
    assert len(mostly_text) == 700 and T.fits(mostly_text)
    assert len(mostly_numbers) == 650 and not T.fits(mostly_numbers)
    assert T.fits([]) and T.fits(["12.34"] * 500) and not T.fits(["12.34"] * 543)
    # the line itself: a two-digit word costs 4, so 949 words (3796) plus 300 is exactly the ceiling
    assert T.fits(["12"] * 949) and not T.fits(["12"] * 950)
    assert T.fits(["alpha"] * 1000) and not T.fits(["alpha"] * 1100)   # a word of letters costs 3.5


def test_the_requests_cap_is_twice_the_estimate_and_never_over_the_ceiling():
    words = ["12.5"] * 10 + ["alpha"] * 10
    body = T.request_body(b"\x89PNGxyz", words=words)
    parts = body["messages"][0]["content"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,") and parts[1]["text"] == T.PROMPT
    assert body["temperature"] == 0 and body["max_tokens"] == round(2 * T.estimate_tokens(words)) == 2 * (300 + 10 * 6 + 10 * 3.5)
    assert T.request_body(b"x", words=["12.34"] * 600)["max_tokens"] == T.MAX_TOKENS and T.request_body(b"x")["max_tokens"] == T.MAX_TOKENS
    json.dumps(body)


ROW = "| Item A | 1.5 | 2.5 |\n"
EMPTY = "|  |  |  |\n"


@pytest.mark.parametrize("text", [
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW + EMPTY * 8,                    # empty rows at the end
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW + "| | | |\n|  | |\n" * 4,    # ... of different widths
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW * 12,                           # one row over and over
])
def test_a_reading_that_ends_in_empty_or_repeated_rows_is_degenerate(text):
    assert T.degenerate(text)


@pytest.mark.parametrize("text", [
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW + EMPTY * 7,                    # one short of the limit
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW * 11,
    "| Item | A | B |\n| --- | --- | --- |\n" + EMPTY * 8 + ROW,                    # a gap in the middle, then data
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW + EMPTY * 7 + "|  |  |",       # the last row is still being written
    "| Item | A | B |\n| --- | --- | --- |\n" + ROW * 11 + "| Item A | 1.5 | 2.5 |",
    "| Item | A | B |\n",
    "",
])
def test_a_reading_in_progress_is_not_degenerate(text):
    assert not T.degenerate(text)


def test_a_reply_cut_as_degenerate_is_a_rejection_with_its_own_reason():
    assert T.parse_reading(reply(GOOD, finish="degenerate")) == (None, "degenerate")
    rec = T.read_one(JOB, b"png", lambda b: reply(GOOD, finish="degenerate"))
    assert rec["status"] == "kept" and rec["reason"] == "degenerate" and rec["text"] == "- old"


def test_the_request_is_streamed():
    assert T.request_body(b"x")["stream"] is True


def test_a_good_reading_becomes_rows():
    rows, why = T.parse_reading(reply("```\n" + GOOD + "\n```"))
    assert why is None and rows[0] == ["Item", "Group 1", "Group 2"] and rows[1] == ["Item A", "12.5", "1,234"] and len(rows) == 4


@pytest.mark.parametrize("rep, reason", [
    (reply(GOOD, finish="length"), "length"),
    (reply("   \n"), "empty"),
    ({"choices": []}, "empty"),
    ({}, "empty"),
    (reply("The table lists three items with their values."), "not_a_table"),
    (reply("| only | one row |"), "not_a_table"),
    (reply("| a | b | c |\n|--|--|--|\n| 1 | 2 | 3 | 4 | 5 |\n| 1 | 2 | 3 |"), "ragged"),
    (reply("| a | b | c |\n|--|--|--|\n| 1 | 2 |\n| 1 | 2 | 3 |"), "ragged"),   # one row in three short: too many
])
def test_each_rejection_reason(rep, reason):
    assert T.parse_reading(rep) == (None, reason)


def test_one_short_row_in_ten_is_padded_not_rejected():
    rows = "\n".join(f"| r{i} | {i} | {i}.5 |" for i in range(9)) + "\n| r9 | 9 |"
    got, why = T.parse_reading(reply("| a | b | c |\n|---|---|---|\n" + rows))
    assert why is None and all(len(r) == 3 for r in got) and got[-1] == ["r9", "9", ""]


# ---- the number check ----------------------------------------------------------
LAYER = "Item Group 1 Group 2 Item A 12.5 1,234 Item B 7.25 88% Item C -3.1 40.0".split()


def test_a_right_reading_passes_the_check(pdf):
    rows, _ = T.parse_reading(reply(GOOD))
    c = T.check_numbers(rows, LAYER)
    assert c["checked"] and c["unverified"] == [] and c["missing"] == []


def test_a_wrong_digit_is_caught():
    rows, _ = T.parse_reading(reply(GOOD.replace("7.25", "7.26")))
    c = T.check_numbers(rows, LAYER)
    assert c["unverified"] == ["7.26"] and c["missing"] == ["7.25"]


def test_a_number_from_elsewhere_on_the_page_is_not_in_the_crop(tmp_path):
    pdf = make_pdf(tmp_path / "e.pdf", below="The second count was 99.9 in total.")
    job = job_for(pdf, paper_blocks(pdf))
    assert "99.9" not in job["words"]                       # printed on the page, outside the crop
    rows, _ = T.parse_reading(reply(GOOD.replace("40.0", "99.9")))
    assert T.check_numbers(rows, job["words"])["unverified"] == ["99.9"]


def test_separators_signs_and_percent_signs_are_tolerated():
    layer = ["Item", "1234", "−5", "12", "88%", "(3.5)", "10.1-14.8"]
    rows = [["Item", "1,234", "-5", "12%", "88", "3.5", "10.1–14.8"]]
    c = T.check_numbers(rows, layer)
    assert c["unverified"] == [] and c["missing"] == []
    assert T.numbers("1,234.5 −0.3 7%") == ["1234.5", "-0.3", "7"]
    assert T.numbers("1,5") == ["1,5"]                     # a decimal comma is not a separator


def test_numbers_missing_from_the_reading_are_counted_with_multiplicity():
    c = T.check_numbers([["a", "5"]], ["a", "5", "5", "6"])
    assert c["missing"] == ["5", "6"] and c["layer"] == 3


def test_a_table_that_is_a_picture_is_unchecked():
    c = T.check_numbers([["a", "5"]], [])
    assert c == {"checked": False, "unverified": [], "missing": [], "layer": 0}


def decided(table, layer):
    rows, _ = T.parse_reading(reply(table))
    return T.decide({"text": "old"}, rows, T.check_numbers(rows, layer))


DOTS = "| Model | A | B |\n|---|---|---|\n| m1 | .52 | -.07 |\n| m2 | .61 | .48 |\n| m3 | .33 | .90 |"
DOT_LAYER = "Model A B m1 .52 -.07 m2 .61 .48 m3 .33 .90".split()


def test_a_reading_that_copies_a_value_from_another_cell_is_not_trusted():
    layer = "Model A B m1 12.5 7.25 m2 3.5 9.75 m3 4.5 6.25".split()
    table = "| Model | A | B |\n|---|---|---|\n| m1 | 12.5 | 7.25 |\n| m2 | 12.5 | 9.75 |\n| m3 | 4.5 | 6.25 |"
    d = decided(table, layer)    # 12.5 is printed once and read twice
    assert d["status"] == "kept" and d["reason"] == "unverified_numbers" and d["unverified"] == ["12.5"]


def test_leading_dot_numbers_are_checked_and_written_either_way():
    assert T.numbers(".5 -.5 0.5") == ["0.5", "-0.5", "0.5"]
    assert decided(DOTS, DOT_LAYER)["status"] == "replaced"
    assert decided(DOTS.replace(".48", ".49"), DOT_LAYER)["reason"] == "unverified_numbers"
    assert decided(DOTS.replace("-.07", ".07"), DOT_LAYER)["reason"] == "unverified_numbers"
    assert decided(DOTS.replace("| .52 |", "| 0.52 |"), DOT_LAYER)["status"] == "replaced"   # a zero in front is not a new number


def test_scientific_notation_is_checked():
    layer = "Run lr a 3.5e-4 b 1e-3".split()
    table = "| Run | lr |\n|---|---|\n| a | 3.5e-4 |\n| b | 1e-3 |"
    assert decided(table, layer)["status"] == "replaced"
    assert decided(table.replace("e-4", "e-5"), layer)["reason"] == "unverified_numbers"
    assert T.numbers("3.5×10 3.5·10") == ["3.5", "10", "3.5", "10"]


def test_underlined_and_emphasised_cells_keep_their_numbers():
    table = "| Item | v |\n|---|---|\n| a | <u>12.5</u> |\n| b | <b>7.25</b> <i>x</i>|\n| c | <sup>2</sup>9 |"
    rows, _ = T.parse_reading(reply(table))
    assert rows == [["Item", "v"], ["a", "12.5"], ["b", "7.25 x"], ["c", "29"]]
    assert T.RULES_VERSION == 10


# ---- the same number in another written form -------------------------------------------
def leftovers(cells, layer):
    """(unverified, missing) of a reading made of `cells` against a text layer of `layer` words."""
    c = T.check_numbers([cells], layer)
    return c["unverified"], c["missing"]


def same_numbers(cells, layer):
    return leftovers(cells, layer) == ([], [])


# each: the layer's words, the reading's cells; every number is the same on both sides, only the writing differs
SAME_NUMBER = {
    "relation glued to the number": ([">.99", "≥2", "∼13", "t=27", "p=5", "2+18"],
                                     ["$> .99$", "$\\geq 2$", "$\\sim 13$", "t = 27", "p = 5", "2 + 18"]),
    "unicode super- and subscripts": (["10⁻¹⁴", "10¹⁴", "¹⁴X", "0.52¹", "x²", "A₂B"],
                                      ["$10^{-14}$", "$10^{14}$", "$^{14}$X", "0.52$^{1}$", "$x^{2}$", "A$_{2}$B"]),
    "letter glued to a digit": (["D1", "ε1", "2Jx", "ℓ2"], ["$D_1$", "$\\epsilon_1$", "$2J_x$", "$\\ell_2$"]),
    "exponent minus flattened with the minus sign": (["10−13", "2.5×10−4"], ["$10^{-13}$", "$2.5 \\times 10^{-4}$"]),
    "exponent flattened without its sign": (["1022"], ["$10^{22}$"]),
    "comma list without spaces": (["[50,100)", "(3,4)"], ["[50, 100)", "$(3, 4)$"]),
    "thousands spacing in LaTeX": (["1,234", "52,188"], ["$1\\,234$", "52 188"]),
    "prime marks": (["1′′", "3′"], ["$1''$", "$3^{\\prime}$"]),
    "minus split from its number by markup": (["−26.4", "−1/2", "–7", "‐8"], ["$-$26.4", "$-\\frac{1}{2}$", "-7", "$-$8"]),
    "LaTeX around plain numbers": (["3.5×10", "±0.3", "12.5", "88%"], ["$3.5 \\times 10$", "$\\pm 0.3$", "$\\mathrm{12.5}$", "88\\%"]),
    "hyphen inside a name": (["Alpha-5.4", "Beta3-4B"], ["$Alpha\\text{-}5.4$", "Beta3 - 4B"]),
    "minus glued to a letter": (["a−0.5", "b‐3", "c+2"], ["a −0.5", "b-3", "c+2"]),
    "range between two numbers": (["1.2−0.5", "10–13"], ["1.2-0.5", "10 - 13"]),
    "fraction as one word, as LaTeX, with spaces": (["1/2", "−3/4", "5", "6"], ["$\\frac{1}{2}$", "$-\\dfrac{3}{4}$", "5 / 6"]),
    "fraction in words, written as one": (["1", "/", "2"], ["1/2"]),
    "thousands gap in a cell": (["1,234", "52,188"], ["1 234", "52 188"]),
    "markup between digits that shows nothing": (["12", "34"], ["1{}2", "$3$$4$"]),
    "backslash before a number": (["12", "3"], ["12", "\\3"]),
}


@pytest.mark.parametrize("form", SAME_NUMBER)
def test_the_same_number_in_another_written_form_is_the_same_number(form):
    layer, cells = SAME_NUMBER[form]
    assert leftovers(cells, layer) == ([], [])


# each: the layer's words, a reading with one number wrong in the very same written form
WRONG_NUMBER = {
    "digit after a relation": ([">.99"], ["$> .98$"]),
    "digit after an equals sign": (["t=27"], ["t = 28"]),
    "digit after a plus": (["2+18"], ["2 + 19"]),
    "exponent digit, superscript": (["10⁻¹⁴"], ["$10^{-13}$"]),
    "exponent digit dropped, superscript": (["10⁻¹⁴"], ["$10^{-1}$"]),
    "exponent sign dropped, superscript": (["10⁻¹⁴"], ["$10^{14}$"]),
    "exponent sign added, superscript": (["10¹⁴"], ["$10^{-14}$"]),
    "raised number before a letter": (["¹⁴X"], ["$^{15}$X"]),
    "digit after a letter": (["D1"], ["$D_2$"]),
    "digit in a subscript": (["ε1"], ["$\\epsilon_{12}$"]),
    "exponent digit, flattened with its minus": (["10−13"], ["$10^{-12}$"]),
    "exponent sign flipped against a printed superscript minus": (["10⁻¹³"], ["$10^{13}$"]),
    "base digit, flattened with its minus": (["10−13"], ["$11^{-13}$"]),
    "exponent digit, flattened": (["1022"], ["$10^{23}$"]),
    "digit inside a comma list": (["[50,100)"], ["[50, 101)"]),
    "digit inside a pair": (["(3,4)"], ["(3, 5)"]),
    "digit inside a thousands group": (["1,234"], ["$1\\,235$"]),
    "digit after a minus split by markup": (["−26.4"], ["$-$26.5"]),
    "minus dropped": (["−26.4"], ["26.4"]),
    "minus added": (["26.4"], ["$-$26.4"]),
    "plus sign dropped": (["+0.5"], ["0.5"]),
    "digit in a fraction": (["−1/2"], ["$-\\frac{1}{3}$"]),
    "digit in a name": (["Alpha-5.4"], ["$Alpha\\text{-}5.5$"]),
    "digit in a prime": (["1′′"], ["$2''$"]),
    "digit changed": (["12.5"], ["12.6"]),
    "digits swapped": (["0.52"], ["0.25"]),
    "decimal point removed": (["12.5"], ["125"]),
    "decimal point added": (["125"], ["12.5"]),
    "decimal point moved": (["12.5"], ["1.25"]),
    "decimal comma for a point": (["1.5"], ["1,5"]),
    "digit dropped": (["12.5"], ["12."]),
    "digit added": (["12.5"], ["122.5"]),
    "sign flipped": (["-3.1"], ["3.1"]),
    "sign flipped the other way": (["3.1"], ["-3.1"]),
    "zero added to a decimal": (["0.5"], ["0.50"]),
    "number duplicated": (["12.5", "7"], ["12.5", "12.5"]),
    "minus glued to a letter dropped": (["a−0.5"], ["0.5"]),
    "minus glued to a letter dropped, spaced": (["a−0.5"], ["a 0.5"]),
    "minus glued to a letter added": (["a", "0.5"], ["a−0.5"]),
    "minus of a range turned into a sign": (["1.2−0.5"], ["1.2 -0.5"]),
    "fraction swapped": (["1/2"], ["$\\frac{2}{1}$"]),
    "fraction swapped, signed": (["−1/2"], ["$-\\frac{2}{1}$"]),
    "fraction swapped, written plainly": (["1/2"], ["2/1"]),
    "fraction read as one number": (["1/2"], ["12"]),
    "two cells glued with a comma": (["12.2", "32.3"], ["12.2,32.3"]),
    "two cells glued with a comma, integers": (["12", "34"], ["12,34"]),
    "two cells glued into a thousands group": (["1", "234"], ["1,234"]),
    "backslash that hides a digit": (["12"], ["12\\3"]),
    "backslash that hides a decimal": (["1", ".2"], ["1\\5.2"]),
    "two numbers glued by markup that shows nothing": (["1", "2"], ["1{}2"]),
    "two numbers glued by dollar signs": (["1", "2"], ["$1$$2$"]),
}


@pytest.mark.parametrize("form", WRONG_NUMBER)
def test_a_wrong_number_is_refused_in_every_written_form(form):
    layer, cells = WRONG_NUMBER[form]
    assert not same_numbers(cells, layer)
    assert leftovers(cells, layer)[0], "the wrong number is one the layer does not print"


def test_the_normalisation_names_what_it_reads():
    assert T.numbers("$-$26.4") == ["-26.4"] and T.numbers("-\\frac{1}{2}") == ["-1/2"] == T.numbers("−1/2")
    assert T.numbers("10⁻¹⁴ 10^{-14} ¹⁴X 0.52¹") == ["10", "-14", "10", "-14", "14", "0.52", "1"]
    assert T.numbers("D1 ε1 2Jx ℓ2 1′′") == ["1", "1", "2", "2", "1"]
    assert T.numbers(">.99 ≥2 ∼13 t=27 p=5") == ["0.99", "2", "13", "27", "5"]
    assert T.numbers("2+18 10-13 1.2−0.5 Alpha-5.4 a−0.5 Fig.5") == ["2", "18", "10", "13", "1.2", "0.5", "-5.4", "-0.5", "5"]
    assert T.numbers("(-3) x=-3 5,-3 +4") == ["-3", "-3", "5", "-3", "+4"]
    assert T.numbers("−5 ‐5 –5 ‒5 －5 ﹣5") == ["-5"] * 6
    assert T.numbers("1\\,234 1{,}234") == ["1234", "1234"]
    assert T.numbers("a\\\\b 1_2") == ["1", "2"]


def test_the_sign_of_a_number_is_kept_only_where_nothing_precedes_it():
    assert not same_numbers(["-3"], ["3"]) and not same_numbers(["3"], ["-3"]) and not same_numbers(["x=-3"], ["x=3"])
    assert not same_numbers(["+3"], ["3"])
    assert same_numbers(["(-3)"], ["-3"]) and same_numbers(["1-3"], ["1–3"])


def test_a_sign_glued_to_a_letter_is_a_sign_and_a_range_dash_between_numbers_is_not():
    # the rule: '+' or '-' (any minus look-alike) belongs to the number unless a digit, '.', ')' or ']' precedes it
    assert T.numbers("a−0.5 x+2 Alpha-5.4 1.2−0.5 (3)-4 [1]-2 10-13") == ["-0.5", "+2", "-5.4", "1.2", "0.5", "3", "4", "1", "2", "10", "13"]
    assert not same_numbers(["0.5"], ["a−0.5"]) and not same_numbers(["a−0.5"], ["a 0.5"]) and not same_numbers(["a 0.5"], ["a−0.5"])
    assert same_numbers(["a −0.5"], ["a−0.5"]) and same_numbers(["a-0.5"], ["a−0.5"]) and same_numbers(["1.2-0.5"], ["1.2−0.5"])


def test_the_order_inside_a_fraction_is_kept_when_the_layer_prints_it_as_one_word():
    assert T.numbers("1/2 \\frac{1}{2} \\dfrac{ 1 }{ 2 }") == ["1/2"] * 3
    assert leftovers(["$\\frac{2}{1}$"], ["1/2"]) == (["2/1"], ["1/2"])
    assert leftovers(["$\\frac{1}{2}$"], ["1/2"]) == ([], [])
    assert leftovers(["1 / 2"], ["1/2"]) == ([], [])
    assert T.numbers("\\binom{5}{2} 3/4/5") == ["5", "2", "3/4", "5"]               # only a fraction is joined


def test_a_backslash_never_takes_a_digit_with_it_and_markup_between_digits_shows_nothing():
    assert T.numbers("12\\3 1\\5.2 a\\\\b 1_2") == ["12", "3", "1", "5.2", "1", "2"]
    assert T.numbers("1{}2 $1$$2$ $1$ $2$ 1^{2}") == ["12", "12", "1", "2", "1", "2"]
    assert T.numbers("$10^{2}$2 \\mathrm{5}{2}") == ["10", "2", "2", "5", "2"]       # a closing brace is not nothing


def test_a_flattened_exponent_is_matched_only_when_the_parts_are_not_found():
    assert leftovers(["$10^{22}$"], ["1022", "10", "22"]) == ([], ["1022"])      # the plain parts are taken first
    assert leftovers(["$10^{22}$", "$10^{22}$"], ["1022"]) == (["10", "22"], [])  # one word, one exponent
    assert leftovers(["$10^{22}$"], ["1022"]) == ([], [])
    assert leftovers(["$10^{-13}$"], ["10−13", "13"]) == ([], ["13"])             # only the word that carries the minus is switched


def test_a_comma_list_is_matched_only_when_the_numbers_are_not_found_otherwise():
    assert leftovers(["3", "4"], ["(3,4)"]) == ([], [])
    assert leftovers(["3"], ["(3,4)"]) == (["3"], ["3,4"])                        # a lost number, not a match
    assert leftovers(["[50, 100)"], ["[50,100)"]) == ([], [])
    assert leftovers(["1,5"], ["1.5"]) == (["1,5"], ["1.5"])


def test_two_cells_glued_into_one_with_a_comma_are_not_a_match():
    # outside brackets a comma between numbers is no list: a reading that writes two cells as one is refused
    assert leftovers(["12.2,32.3"], ["12.2", "32.3"]) == (["12.2,32.3"], ["12.2", "32.3"])
    assert leftovers(["32.3,12.2"], ["12.2", "32.3"]) == (["32.3,12.2"], ["12.2", "32.3"])
    assert leftovers(["12,34"], ["12", "34"]) == (["12,34"], ["12", "34"])
    assert leftovers(["1,234"], ["1", "234"]) == (["1234"], ["1", "234"])         # separate words are not known to be neighbours
    assert leftovers(["12.2", "32.3"], ["12.2,32.3"]) == (["12.2", "32.3"], ["12.2,32.3"])


def test_a_thousands_group_is_matched_only_inside_one_cell():
    assert leftovers(["1 234"], ["1,234"]) == ([], [])
    assert leftovers(["12 345 678"], ["12,345,678"]) == ([], [])
    assert leftovers(["$1\\,234$"], ["1,234"]) == ([], [])
    assert leftovers(["1", "234"], ["1,234"]) == (["1", "234"], ["1234"])         # two cells, not one number
    assert leftovers(["1 235"], ["1,234"]) == (["1", "235"], ["1234"])
    assert leftovers(["1 23"], ["1,23"]) == (["1", "23"], ["1,23"])               # not a thousands group


def test_a_label_may_be_written_over_each_column_it_spans_but_a_value_may_not():
    layer = ["Set", "K@5", "Lead", "Overlap"]
    assert same_numbers(["Set K@5 Lead", "Set K@5 Overlap"], layer)                 # printed once, written twice
    assert same_numbers(["Set K@5 Lead", "Set K@5 Overlap", "Set K@5 Lead"], layer)
    assert leftovers(["K@6 Lead"], layer) == (["6"], ["5"])                           # a word the layer does not print
    assert leftovers(["K@5 Lead", "5"], layer) == (["5"], [])                         # a value is counted exactly
    assert leftovers(["K@5 Lead", "K@5 Lead 5"], layer) == (["5"], [])
    assert leftovers(["K@5 Lead", "K@10 Lead"], layer) == (["10"], [])
    assert leftovers(["Lead K@5", "Lead K@5", "K@5x"], layer) == (["5"], [])          # another word is not a copy


def test_a_reading_written_in_another_form_is_replaced_and_a_wrong_digit_in_that_form_is_kept():
    layer = ["Item", "Group", "t=27", "10⁻¹⁴", "[50,100)", "−26.4", "D1"]
    table = "| Item | Group |\n|---|---|\n| $D_1$ | t = 27 |\n| $10^{-14}$ | [50, 100) |\n| a | $-$26.4 |"
    rows = T.parse_reading(reply(table))[0]
    d = T.decide({"text": "old"}, rows, T.check_numbers(rows, layer))
    assert d["status"] == "replaced" and d["reason"] is None
    for ok, wrong in [("t = 27", "t = 28"), ("$10^{-14}$", "$10^{-13}$"), ("[50, 100)", "[50, 101)"), ("$-$26.4", "$-$26.5"), ("$D_1$", "$D_2$")]:
        rows = T.parse_reading(reply(table.replace(ok, wrong)))[0]
        d = T.decide({"text": "old"}, rows, T.check_numbers(rows, layer))
        assert (d["status"], d["reason"]) == ("kept", "unverified_numbers"), wrong


# ---- the decision --------------------------------------------------------------
GOOD_ROWS = T.parse_reading(reply(GOOD))[0]
GOOD_TEXT = T.to_block_text(GOOD_ROWS)


def test_same_keeps_the_parsers_text_when_the_rows_agree():
    old = "\n".join("  " + l.replace("; ", ";  ") for l in GOOD_TEXT.split("\n"))   # only whitespace differs
    c = T.check_numbers(GOOD_ROWS, LAYER)
    d = T.decide({"text": old}, GOOD_ROWS, c)
    assert d["status"] == "same" and d["text"] == old


def test_replaced_uses_the_reading_when_it_differs_and_the_check_passes():
    c = T.check_numbers(GOOD_ROWS, LAYER)
    d = T.decide({"text": "- Item = Item A; Group 1 = 12.5 1,234"}, GOOD_ROWS, c)
    assert d["status"] == "replaced" and d["text"] == GOOD_TEXT and d["unverified"] == []


def test_kept_when_a_number_is_not_in_the_text_layer():
    rows = T.parse_reading(reply(GOOD.replace("7.25", "7.26")))[0]
    d = T.decide({"text": "old"}, rows, T.check_numbers(rows, LAYER))
    assert d == {"status": "kept", "text": "old", "reason": "unverified_numbers", "unverified": ["7.26"], "missing": ["7.25"]}


def test_kept_when_the_reading_loses_too_many_numbers():
    rows = [["Item", "Group 1"], ["Item A", "12.5"]]
    layer = ["Item", "Group", "1", "Item", "A", "12.5"] + [f"{i}.5" for i in range(1, 10)]
    d = T.decide({"text": "old"}, rows, T.check_numbers(rows, layer))
    assert d["status"] == "kept" and d["reason"] == "lost_numbers" and len(d["missing"]) == 9
    # one lost number in twenty-five is within the share
    rows2 = [["h", "v"]] + [["r", f"{i}.5"] for i in range(1, 25)]
    ok = T.check_numbers(rows2, ["12.5"] + [f"{i}.5" for i in range(1, 25)])
    assert len(ok["missing"]) == 1 and T.decide({"text": "old"}, rows2, ok)["status"] == "replaced"


@pytest.mark.parametrize("why", ["length", "empty", "not_a_table", "ragged"])
def test_kept_when_the_reading_was_rejected(why):
    d = T.decide({"text": "old"}, None, None, why)
    assert d == {"status": "kept", "text": "old", "reason": why, "unverified": [], "missing": []}


def test_unchecked_uses_the_reading_flagged_when_there_is_no_text_layer():
    d = T.decide({"text": "old"}, GOOD_ROWS, T.check_numbers(GOOD_ROWS, []))
    assert d["status"] == "unchecked" and d["text"] == GOOD_TEXT and d["reason"] == "no_text_layer"
    d = T.decide(None, GOOD_ROWS, T.check_numbers(GOOD_ROWS, LAYER))     # a fallback crop: no parser text at all
    assert d["status"] == "replaced" and d["text"] == GOOD_TEXT


def test_a_replaced_table_has_no_number_the_text_layer_lacks():
    for bad in ("12.5", "1,234", "88", "-3.1"):
        rows = T.parse_reading(reply(GOOD.replace(bad, "9.99")))[0]
        d = T.decide({"text": "old"}, rows, T.check_numbers(rows, LAYER))
        assert d["status"] == "kept"


# ---- the parser's text shape ----------------------------------------------------
def synthetic_table_paper(path):
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_textbox(pymupdf.Rect(72, 60, 540, 100), "1 Results", fontsize=12, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 110, 540, 130), "Table 1: Items per group.", fontsize=9, fontname="helv")
    for r, row in enumerate([HEAD] + ROWS):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(72 + c * 90, 135 + r * 18, 72 + (c + 1) * 90, 135 + (r + 1) * 18)
            page.draw_rect(rect, width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 5), cell, fontsize=9, fontname="helv")
    page.insert_textbox(pymupdf.Rect(72, 240, 540, 300), PROSE * 2, fontsize=10, fontname="tiro")
    doc.save(path)
    doc.close()
    return path


def test_to_block_text_matches_what_the_parser_writes_and_the_app_reads(tmp_path):
    pdf = synthetic_table_paper(tmp_path / "s.pdf")
    data = parse_pdf(pdf, tmp_path / "pkg", "syn")
    tb = next(b for b in data["blocks"] if b["type"] == "table")
    rows = [HEAD] + ROWS
    assert T.to_block_text(rows) == tb["text"]               # the same text, so nothing downstream changes
    assert all(l.startswith(library.ROW) for l in T.to_block_text(rows).split("\n"))
    # a group row (one value) becomes the [group] of the rows after it, as the parser does
    grouped = T.to_block_text([["Item", "Count"], ["Item A", "4"], ["Trained", ""], ["Item B", "5"]])
    assert grouped.split("\n") == ["- Item = Item A; Count = 4", "- [Trained] Item = Item B; Count = 5"]
    # swapped into the blocks, the paper reads with the reading's rows under the caption
    tb["text"] = T.to_block_text([HEAD, ["Item Z", "1.5", "2.5"], ["Item Y", "3.5", "4.5"]])
    paper = library.paper_from_blocks(data, "syn")
    sec = next(s for s in paper["sections"] if "Table 1" in s["text"])
    assert "Table 1: Items per group.\n- Item = Item Z; Group 1 = 1.5; Group 2 = 2.5\n- Item = Item Y" in sec["text"]
    many = T.to_block_text([HEAD] + [[f"Item {i}", f"{i}.5", f"{i}.25"] for i in range(1, 9)])
    pieces = library.split_table("Table 1: cap\n" + many, limit=12)
    assert len(pieces) >= 2 and all(p.startswith("Table 1: cap\n- ") for p in pieces)


def text_of(markdown):
    return T.to_block_text(T.parse_reading(reply(markdown))[0])


def test_the_rows_above_the_separator_are_the_header_whatever_the_cells_hold():
    # a first column that repeats a merged cell and no numbers: the parser's guess takes two data rows for header rows
    md = "| Model | Type | Size |\n|---|---|---|\n| | big | large |\n| | tiny | small |\n| | mid | medium |"
    rows = T.parse_reading(reply(md))[0]
    assert rows.head == 1
    assert "Type = big" not in table_text([list(r) for r in rows])   # the parser's guess makes column names of data rows
    assert text_of(md).split("\n") == ["- Type = big; Size = large", "- Type = tiny; Size = small", "- Type = mid; Size = medium"]


def test_a_second_header_row_is_header_when_it_is_above_the_separator():
    md = "| Model | Results | |\n| | 2020 | 2021 |\n|---|---|---|\n| m1 | 1.5 | 2.5 |\n| m2 | 3.5 | 4.5 |"
    rows = T.parse_reading(reply(md))[0]
    assert rows.head == 2
    assert text_of(md).split("\n") == ["- Model = m1; Results / 2020 = 1.5; Results / 2021 = 2.5",
                                      "- Model = m2; Results / 2020 = 3.5; Results / 2021 = 4.5"]


def test_everything_below_the_separator_is_data_even_when_it_looks_like_a_header():
    md = "| Model | Score |\n|---|---|\n| Dev | |\n| m1 | 1.5 |"
    assert text_of(md) == "- [Dev] Model = m1; Score = 1.5"


def test_a_second_header_row_written_below_the_separator_is_still_header():
    # markdown has one header line, so a model writes the sub-columns of a column group as the first row under it
    md = ("| Model | Seen | | Unseen | |\n|---|---|---|---|---|\n| | Acc | F1 | Acc | F1 |\n"
          "| m1 | 1.5 | 2.5 | 3.5 | 4.5 |\n| m2 | 5.5 | 6.5 | 7.5 | 8.5 |")
    assert T.parse_reading(reply(md))[0].head == 1
    assert text_of(md).split("\n") == ["- Model = m1; Seen / Acc = 1.5; Seen / F1 = 2.5; Unseen / Acc = 3.5; Unseen / F1 = 4.5",
                                      "- Model = m2; Seen / Acc = 5.5; Seen / F1 = 6.5; Unseen / Acc = 7.5; Unseen / F1 = 8.5"]
    # it ends at the first row with a number in it, and a lone value (a group heading) is data
    md = "| Model | Score |\n|---|---|\n| Trained | |\n| m1 | 1.5 |\n| m2 | 2.5 |"
    assert text_of(md).split("\n") == ["- [Trained] Model = m1; Score = 1.5", "- [Trained] Model = m2; Score = 2.5"]
    md = "| Model | Acc | F1 |\n|---|---|---|\n| | a | b |\n| m1 | 1.5 | 2.5 |\n| | c | d |\n| m2 | 3.5 | 4.5 |"
    assert text_of(md).split("\n") == ["- Model = m1; Acc / a = 1.5; F1 / b = 2.5", "- Acc / a = c; F1 / b = d",
                                      "- Model = m2; Acc / a = 3.5; F1 / b = 4.5"]
    # a table with no number at all has nothing to say where its header ends: it ends at the separator
    md = "| Model | Kind | Size |\n|---|---|---|\n| a | big | large |\n| | tiny | small |\n| | mid | medium |"
    assert text_of(md).split("\n")[0] == "- Model = a; Kind = big; Size = large"


def test_a_group_name_repeated_over_its_columns_still_has_its_sub_columns_below_the_separator():
    # the model repeats the group name instead of leaving cells empty, and writes the sub-column row with a label
    md = ("| Name | G1 | G1 | G2 | G2 |\n|---|---|---|---|---|\n| Model | x | y | x | y |\n"
          "| m1 | 1.5 | 2.5 | 3.5 | 4.5 |\n| m2 | 5.5 | 6.5 | 7.5 | 8.5 |")
    assert text_of(md).split("\n") == ["- Name / Model = m1; G1 / x = 1.5; G1 / y = 2.5; G2 / x = 3.5; G2 / y = 4.5",
                                      "- Name / Model = m2; G1 / x = 5.5; G1 / y = 6.5; G2 / x = 7.5; G2 / y = 8.5"]


def test_text_only_data_rows_stay_data_under_a_plain_or_a_repeated_group_header():
    md = "| Item | Kind | Size |\n|---|---|---|\n| a | big | large |\n| b | tiny | small |\n| c | 1.5 | 2.5 |"
    assert text_of(md).split("\n")[0] == "- Item = a; Kind = big; Size = large"
    # a row of words that does not tell the columns of a repeated group apart is a row of the table
    md = ("| Name | G1 | G1 | G2 | G2 |\n|---|---|---|---|---|\n| A | yes | yes | no | no |\n"
          "| m1 | 1.5 | 2.5 | 3.5 | 4.5 |")
    assert text_of(md).split("\n")[0] == "- Name = A; G1 = yes; G1 = yes; G2 = no; G2 = no"


def test_a_reading_without_a_usable_separator_is_written_as_the_parser_would():
    for md in ("| Item | A | B |\n| x | 1.5 | 2.5 |\n| y | 3.5 | 4.5 |",
               "|---|---|---|\n| Item | A | B |\n| x | 1.5 | 2.5 |\n| y | 3.5 | 4.5 |",
               "| Item | A | B |\n| x | 1.5 | 2.5 |\n| y | 3.5 | 4.5 |\n|---|---|---|"):
        rows = T.parse_reading(reply(md))[0]
        assert rows.head is None
        assert T.to_block_text(rows) == table_text([list(r) for r in rows])
    assert T.to_block_text([["Item", "A"], ["x", "1.5"]]) == "- Item = x; A = 1.5"   # plain lists too


def test_a_continuation_row_joins_the_row_above_it_not_the_row_below():
    md = ("| Model | Notes | Score | Rank |\n|---|---|---|---|\n| m1 | wraps over | 12.5 | 3 |\n| | | (0.3) | |\n"
          "| m2 | short | 2.5 | 4 |")
    assert text_of(md).split("\n") == ["- Model = m1; Notes = wraps over; Score = 12.5 (0.3); Rank = 3",
                                      "- Model = m2; Notes = short; Score = 2.5; Rank = 4"]
    md = "| Model | Notes | Score | Rank |\n|---|---|---|---|\n| m1 | wraps over | 1.5 | 3 |\n| | two lines | | |\n| m2 | short | 2.5 | 4 |"
    assert text_of(md).split("\n") == ["- Model = m1; Notes = wraps over two lines; Score = 1.5; Rank = 3",
                                      "- Model = m2; Notes = short; Score = 2.5; Rank = 4"]
    # without a separator, from the third row on
    rows = [["Model", "Notes", "Score", "Rank"], ["m1", "wraps over", "1.5", "3"], ["", "two lines", "", ""], ["m2", "short", "2.5", "4"]]
    assert T.to_block_text(rows).split("\n")[0] == "- Model = m1; Notes = wraps over two lines; Score = 1.5; Rank = 3"


def test_a_group_heading_still_heads_the_rows_below_it():
    md = ("| Model | Notes | Score |\n|---|---|---|\n| Trained | | |\n| m1 | wraps over | 1.5 |\n| | two lines | |\n"
          "| Frozen | | |\n| m2 | short | 2.5 |")
    assert text_of(md).split("\n") == ["- [Trained] Model = m1; Notes = wraps over two lines; Score = 1.5",
                                      "- [Frozen] Model = m2; Notes = short; Score = 2.5"]


@pytest.mark.parametrize("rows", [
    [["m1", "a", "1.5"], ["", "", "2.5"], ["m2", "b", "3.5"]],                # a number under a number: another value, not a wrapped line
    [["Trained", "", ""], ["", "two lines", ""], ["m2", "b", "3.5"]],         # under a group heading
    [["m1", "a", "1.5", "7"], ["", "b", "c", ""], ["m2", "d", "3.5", "8"]],     # more than a third of the cells
    [["m1", "", "1.5"], ["", "wraps", ""], ["m2", "d", "3.5"]],               # nothing above the cell to continue
    [["m1", "a", "1.5"], ["m1b", "wraps", ""], ["m2", "d", "3.5"]],           # it has a label of its own
])
def test_what_is_not_a_continuation_row_is_written_as_before(rows):
    md = "| N | A | B |\n|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)
    md = md.replace("| N | A | B |\n|---|---|---|", "| N | A | B | C |\n|---|---|---|---|" if len(rows[0]) == 4 else "| N | A | B |\n|---|---|---|")
    rows_read = T.parse_reading(reply(md))[0]
    assert T._merge_continuations(rows_read[rows_read.head:]) == [[c.strip() for c in r] for r in rows_read[rows_read.head:]]


def test_the_first_data_rows_of_a_table_of_words_are_rows_not_column_names():
    md = "| Method | Pretrain | Aug |\n|---|---|---|\n| Baseline | yes | no |\n| Ours | yes | yes |\n| Ours+ | 3.5 | 4.1 |"
    assert text_of(md).split("\n") == ["- Method = Baseline; Pretrain = yes; Aug = no", "- Method = Ours; Pretrain = yes; Aug = yes",
                                       "- Method = Ours+; Pretrain = 3.5; Aug = 4.1"]
    # a blank corner is not a group header: nothing spans anything
    md = "| | Pretrain | Aug |\n|---|---|---|\n| Baseline | yes | no |\n| Ours | yes | yes |\n| Ours+ | 3.5 | 4.1 |"
    assert text_of(md).split("\n") == ["- Baseline; Pretrain = yes; Aug = no", "- Ours; Pretrain = yes; Aug = yes",
                                       "- Ours+; Pretrain = 3.5; Aug = 4.1"]


def test_a_group_header_that_names_its_label_column_has_data_rows_with_labels_below_it():
    md = ("| Model | Training | | Eval | |\n|---|---|---|---|---|\n| | data | aug | in | out |\n"
          "| Baseline | yes | no | yes | no |\n| Ours | yes | yes | yes | yes |\n| Ours+ | 3.5 | 4.1 | 5.5 | 6.1 |")
    assert text_of(md).split("\n") == [
        "- Model = Baseline; Training / data = yes; Training / aug = no; Eval / in = yes; Eval / out = no",
        "- Model = Ours; Training / data = yes; Training / aug = yes; Eval / in = yes; Eval / out = yes",
        "- Model = Ours+; Training / data = 3.5; Training / aug = 4.1; Eval / in = 5.5; Eval / out = 6.1"]


def test_the_name_of_the_label_column_under_a_title_row_is_still_header():
    # a title over the whole table above the separator, the column names below it
    md = ("| (a) Panel title | | |\n|---|---|---|\n| Item | Left | Right |\n| x | 1.5 | 2.5 |\n| y | 3.5 | 4.5 |")
    assert text_of(md).split("\n") == ["- (a) Panel title / Item = x; Left = 1.5; Right = 2.5",
                                       "- (a) Panel title / Item = y; Left = 3.5; Right = 4.5"]
    # the label column's name is written once: a second name is the name of a row
    md = ("| (a) Panel title | | |\n|---|---|---|\n| Item | Left | Right |\n| Other | up | down |\n| x | 1.5 | 2.5 |")
    assert text_of(md).split("\n")[0] == "- (a) Panel title / Item = Other; Left = up; Right = down"


def test_a_lone_number_in_a_row_with_no_label_is_a_value_not_the_group_of_the_next_row():
    md = "| Model | A | B |\n|---|---|---|\n| X | 1 | 2 |\n| | 7 | |\n| Y | 3 | 4 |"
    assert text_of(md).split("\n") == ["- Model = X; A = 1; B = 2", "- A = 7", "- Model = Y; A = 3; B = 4"]
    for lone in ("-0.5", "+2", ".5", "0", "\u22123"):
        assert text_of(f"| Model | A | B |\n|---|---|---|\n| X | 1 | 2 |\n| | {lone} | |\n| Y | 3 | 4 |").split("\n")[1] == f"- A = {lone}"
    # a word is still a group's (here nothing above it to continue)
    assert text_of("| Model | A | B |\n|---|---|---|\n| X | | 2 |\n| | Frozen | |\n| Y | 3 | 4 |").split("\n") == [
        "- Model = X; B = 2", "- [Frozen] Model = Y; A = 3; B = 4"]


def test_no_cell_of_a_reading_is_dropped_when_group_rows_follow_each_other_or_end_the_table():
    md = "| Model | A |\n|---|---|\n| Trained | |\n| Frozen | |\n| X | 1.5 |\n| Y | 2.5 |\n| Last | |"
    assert text_of(md).split("\n") == ["- [Trained / Frozen] Model = X; A = 1.5", "- [Trained / Frozen] Model = Y; A = 2.5",
                                       "- Model = Last"]
    # a new group after rows replaces the old one: that is a new section, not a loss
    md = "| Model | A |\n|---|---|\n| Trained | |\n| X | 1.5 |\n| Frozen | |\n| Y | 2.5 |"
    assert text_of(md).split("\n") == ["- [Trained] Model = X; A = 1.5", "- [Frozen] Model = Y; A = 2.5"]


def test_a_value_with_its_error_under_another_is_a_value_of_its_own_not_a_continuation():
    md = ("| Model | A | B | C | D | E | F |\n|---|---|---|---|---|---|---|\n| m1 | 12.5 \u00b1 0.3 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 |\n"
          "| | 13.1 \u00b1 0.2 | | | | | |\n| m2 | 9.5 \u00b1 0.3 | 1.5 | 2.5 | 3.5 | 4.5 | 5.5 |")
    assert text_of(md).split("\n") == ["- Model = m1; A = 12.5 \u00b1 0.3; B = 1.0; C = 2.0; D = 3.0; E = 4.0; F = 5.0", "- A = 13.1 \u00b1 0.2",
                                       "- Model = m2; A = 9.5 \u00b1 0.3; B = 1.5; C = 2.5; D = 3.5; E = 4.5; F = 5.5"]
    for above, under in (("-3.5 (a)", "+0.2 (b)"), (".5x", "12 y"), ("\u22121.5%", "2.5%"), ("1e-3", "2e-3")):
        assert not T._continues(["m", above, "x", "y"], ["", under, "", ""])
    assert T._continues(["m", "wraps over", "x", "y"], ["", "two lines", "", ""])
    assert T._continues(["m", "12.5", "x", "y"], ["", "(0.3)", "", ""])           # a bracket is no value start: the error of the cell above


ODD_READINGS = [
    "| Model | A | B |\n" + "".join(f"| m{i} | 1.0 | 2.0 |\n" for i in range(11)) + "| | | | 9 |",     # one row a cell longer
    "| Model | A | B |\n" + "".join(f"| m{i} | 1.0 | 2.0 |\n" for i in range(11)) + "| m | 1.0 |",       # one row a cell shorter
    "| Model | A | B |\n" + "".join(f"| m{i} | 1.0 | 2.0 |\n" for i in range(11)) + "| | | | | 9 |",    # two cells longer
    "| a |\n| b |",                                                                                        # single cells
    "| a | b |\n| c |",
    "|---|---|\n|---|---|",                                                                                # only separators
    "| |\n|---|\n| |",
    "| a | b |\n|---|---|\n|---|---|\n| 1 | 2 |",
    "| | | | 9 |\n| | | | |\n| 1 | 2 | 3 | 4 |",
]


@pytest.mark.parametrize("md", ODD_READINGS)
@pytest.mark.parametrize("separator", [True, False])
def test_no_reading_shape_raises_when_written_or_decided(md, separator):
    if not separator:
        md = "\n".join(l for l in md.split("\n") if not T._SEP.match(l))
    rows, why = T.parse_reading(reply(md))
    assert (rows is None) == (why is not None)
    if rows is None:
        return
    assert isinstance(T.to_block_text(rows), str)
    check = T.check_numbers(rows, ["1.0", "2.0", "9"])
    assert T.decide({"text": "- Model = m0; A = 1.0"}, rows, check)["status"] in T.STATUSES


def test_no_random_reading_raises_when_written_or_decided():
    import random
    rng = random.Random(20261217)
    cells = ["", "", "x", "Model", "1.5", "-2", "12 \u00b1 3", "(0.3)", "yes", ".5", "Trained", "\u2020"]
    for _ in range(400):
        width = rng.randint(1, 5)
        lines = []
        for _ in range(rng.randint(2, 9)):
            n = width + rng.choice((0, 0, 0, 0, 1, -1))
            lines.append("| " + " | ".join(rng.choice(cells) for _ in range(max(n, 1))) + " |")
        if rng.random() < 0.8:
            lines.insert(rng.randint(0, len(lines)), "|" + "---|" * width)
        rows, why = T.parse_reading(reply("\n".join(lines)))
        if rows is not None:
            assert isinstance(T.to_block_text(rows), str)
            T.decide({"text": "- a = 1"}, rows, T.check_numbers(rows, ["1.5", "2"]))


def test_a_reading_with_its_separator_reads_as_the_parser_writes_an_ordinary_table():
    for rows in ([HEAD] + ROWS,
                 [["Item", "Count"], ["Item A", "4"], ["Trained", ""], ["Item B", "5"]],
                 [["Name", "Set", "", ""], ["r1", "1.5", "2.5", "3.5"], ["r2", "", "", "4.5"]]):
        md = T.parse_reading(reply("\n".join(["| " + " | ".join(r) + " |" for r in rows[:1]] + ["|" + "---|" * len(rows[0])]
                                             + ["| " + " | ".join(r) + " |" for r in rows[1:]])))[0]
        assert md.head == 1
        assert T.to_block_text(md) == table_text([list(r) for r in rows])


def test_with_the_real_parser_the_whole_chain_agrees(tmp_path):
    pdf = synthetic_table_paper(tmp_path / "s.pdf")
    data = parse_pdf(pdf, tmp_path / "pkg", "syn")
    jobs = T.table_jobs(pdf, data)
    assert len(jobs) == 1 and not jobs[0]["fallback"]
    png = T.render(pdf, jobs[0])
    ok = lambda body: reply(GOOD)
    rec = T.read_one(jobs[0], png, ok)
    assert rec["status"] == "same" and rec["block"] == jobs[0]["block"] and not rec["fallback"]
    rec = T.read_one(jobs[0], png, lambda body: reply(GOOD.replace("12.5", "12.6")))
    assert rec["status"] == "kept" and rec["unverified"] == ["12.6"] and rec["text"] == jobs[0]["text"]


# ---- the column check -------------------------------------------------------------
COLS = [100, 200, 300]    # where the three value columns of the synthetic layer are centred


def grid(placed):
    """words and spans of a layer: placed[r] is a list of (text, centre x) for row r, rows 12 points apart."""
    words, spans = [], []
    for r, row in enumerate(placed):
        for text, cx in row:
            words.append(text)
            spans.append([cx - 9, 12 * r, cx + 9, 12 * r + 8])
    return words, spans


def plain(r):
    return [(f"{r + 1}.1", COLS[0]), (f"{r + 1}.2", COLS[1]), (f"{r + 1}.3", COLS[2])]


def reading(table):
    return [["row"] + list(row) for row in table]


def values(r):
    return [f"{r + 1}.1", f"{r + 1}.2", f"{r + 1}.3"]


def test_a_reading_whose_columns_are_the_pdfs_has_no_cell_out_of_place():
    words, spans = grid([plain(r) for r in range(6)])
    assert T.check_columns(reading(values(r) for r in range(6)), words, spans) == []


def test_values_printed_across_two_columns_and_put_in_the_first_one_are_out_of_place():
    # two rows have one value centred between two columns: the reading puts them in the left one of each pair
    placed = [plain(r) for r in range(4)] + [[("5.1", 150), ("5.2", 250)], [("6.1", 150), ("6.2", 250)]]
    table = [values(r) for r in range(4)] + [["5.1", "5.2", ""], ["6.1", "6.2", ""]]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == [(4, 1), (4, 2), (5, 1), (5, 2)]


def test_a_cell_that_holds_numbers_from_separate_columns_is_out_of_place():
    placed = [plain(r) for r in range(5)]
    table = [values(r) for r in range(5)]
    for r in (3, 4):   # the second and third number of the row were written into the first cell
        table[r] = [f"{r + 1}.1 {r + 1}.2 {r + 1}.3", "", ""]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == [(3, 1), (4, 1)]


def test_one_cell_out_of_place_is_not_enough_to_reject_a_reading():
    placed = [plain(r) for r in range(5)]
    table = [values(r) for r in range(5)]
    table[4] = ["5.1 5.2 5.3", "", ""]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == [(4, 1)]
    assert T.MIN_SHIFTED == 2
    rec = T.read_one({"block": "b1", "page": 1, "box": [0, 0, 1, 1], "words": words, "spans": spans, "text": "- old", "fallback": False},
                     b"png", lambda b: reply(md(table)))
    assert rec["status"] == "replaced"


def md(table, head=("row", "a", "b", "c")):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(["row"] + list(r)) + " |" for r in table])


def test_a_value_with_its_error_in_every_row_is_not_out_of_place():
    placed = [[(f"{r + 1}.1", COLS[0]), (f"{r + 1}.2", 190), (f"0.{r + 1}", 214), (f"{r + 1}.3", COLS[2])] for r in range(6)]
    table = [[f"{r + 1}.1", f"{r + 1}.2 +- 0.{r + 1}", f"{r + 1}.3"] for r in range(6)]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == []


def test_a_wider_cell_in_the_last_rows_over_free_space_is_not_out_of_place():
    # a value with an interval in the last two rows reaches left of its column where no other column is
    placed = [[(f"{r + 1}.1", COLS[0]), (f"{r + 1}.2", COLS[1])] for r in range(5)]
    placed += [[("6.1", COLS[0]), ("6.2", 163), ("6.3", 190), ("6.4", 217)], [("7.1", COLS[0]), ("7.2", 163), ("7.3", 190), ("7.4", 217)]]
    table = [[f"{r + 1}.1", f"{r + 1}.2"] for r in range(5)] + [["6.1", "6.2 6.3 6.4"], ["7.1", "7.2 7.3 7.4"]]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == []


def test_a_column_of_fewer_than_three_cells_is_no_reference():
    words, spans = grid([plain(0), plain(1)])
    assert T.check_columns(reading([values(0), values(1)]), words, spans) == []


def test_words_in_a_cell_make_it_no_cell_of_plain_values():
    placed = [[("k", 150), ("2020", 150)]] + [plain(r) for r in range(5)]
    table = [["k = 2020", "", ""]] + [values(r) for r in range(5)]
    words, spans = grid(placed)
    assert T.check_columns([["row"] + r for r in table], words, spans) == []   # centred over two columns, put in the first


def test_a_single_number_over_two_columns_is_one_cell_and_does_not_reject_the_reading():
    placed = [[("2020", 150)]] + [plain(r) for r in range(5)]
    table = [["2020", "", ""]] + [values(r) for r in range(5)]
    words, spans = grid(placed)
    assert len(T.check_columns([["row"] + r for r in table], words, spans)) < T.MIN_SHIFTED


def test_no_positions_means_no_evidence():
    assert T.check_columns(reading([["1.1", "1.2", "1.3"]] * 4), ["1.1", "1.2", "1.3"], []) == []
    assert T.check_columns(reading([["1.1", "1.2", "1.3"]] * 4), [], []) == []


def repeated(r):
    return [("1", COLS[0]), ("2", COLS[1]), ("3", COLS[2])]


def test_a_stray_number_ahead_of_equal_ones_does_not_put_cells_out_of_place():
    # two numbers printed above the table (over the last column) equal the first two of the first row: the longest
    # common run pairs the row's first two cells with them, and they are not where their columns are
    placed = [[("1", COLS[2])], [("2", COLS[2])]] + [repeated(r) for r in range(6)]
    table = [["1", "2", "3"] for _ in range(6)]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == []


def test_a_twin_beyond_the_neighbours_does_not_excuse_a_cell_that_is_out_of_place():
    # the same values in every row; in the last two rows the first two are printed between columns and written into the
    # first two: equal numbers sit in the other rows, but not between the cells' neighbours in the reading's order
    placed = [repeated(r) for r in range(4)] + [[("1", 150), ("2", 250)], [("1", 150), ("2", 250)]]
    table = [["1", "2", "3"] for _ in range(4)] + [["1", "2", ""], ["1", "2", ""]]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == [(4, 1), (4, 2), (5, 1), (5, 2)]


def test_a_twin_on_another_line_does_not_excuse_a_cell_of_a_row_whose_numbers_are_known():
    # row 3's last value is printed between columns; a stray line below it prints an equal number over the right column
    placed = [[(f"{r}.1", COLS[0]), (f"{r}.2", COLS[1]), (f"{r}.3", COLS[2])] for r in range(1, 4)]
    placed += [[("9.1", COLS[0]), ("9.2", COLS[1]), ("5", 250)], [("5", COLS[2])]]
    placed += [[(f"{r}.1", COLS[0]), (f"{r}.2", COLS[1]), (f"{r}.3", COLS[2])] for r in range(6, 9)]
    table = [[f"{r}.1", f"{r}.2", f"{r}.3"] for r in range(1, 4)] + [["9.1", "9.2", "5"]] + [[f"{r}.1", f"{r}.2", f"{r}.3"] for r in range(6, 9)]
    words, spans = grid(placed)
    assert T.check_columns(reading(table), words, spans) == [(3, 3)]


def test_cells_are_matched_to_words_by_the_same_numbers_as_the_number_check():
    # the layer writes a relation glued to each value and a letter glued to each label number
    placed = [plain(r) for r in range(4)] + [[("5.1", 150), ("5.2", 250)], [("6.1", 150), ("6.2", 250)]]
    table = [values(r) for r in range(4)] + [["5.1", "5.2", ""], ["6.1", "6.2", ""]]
    words, spans = grid(placed)
    words = [("≥" if "." in w else "") + w for w in words]
    assert T.check_columns(reading(table), words, spans) == [(4, 1), (4, 2), (5, 1), (5, 2)]


def test_a_reading_with_values_under_the_wrong_names_is_kept_with_its_own_reason():
    placed = [plain(r) for r in range(4)] + [[("5.1", 150), ("5.2", 250)], [("6.1", 150), ("6.2", 250)]]
    table = [values(r) for r in range(4)] + [["5.1", "5.2", ""], ["6.1", "6.2", ""]]
    words, spans = grid(placed)
    job = {"block": "b1", "page": 1, "box": [0, 0, 1, 1], "words": words, "spans": spans, "text": "- old", "fallback": False}
    rec = T.read_one(job, b"png", lambda b: reply(md(table)))
    assert (rec["status"], rec["reason"], rec["text"]) == ("kept", "shifted_columns", "- old")
    ok = [values(r) for r in range(4)] + [["5.1", "", "5.2"], ["6.1", "", "6.2"]]
    rec = T.read_one({**job, "spans": grid([plain(r) for r in range(6)])[1], "words": grid([plain(r) for r in range(6)])[0]}, b"png",
                     lambda b: reply(md([values(r) for r in range(6)])))
    assert rec["status"] == "replaced"


def test_a_reading_is_not_rejected_for_writing_values_without_the_names_the_parsers_text_gave_them():
    # the columns are the geometric check's business alone: bare values in the text say nothing when it finds no cell out of place
    old = T.to_block_text([["Name", "Set", "", ""], ["", "A", "B", "C"], ["r1", "1.5", "2.5", "3.5"]])
    new = [["Name", "Set", "", ""], ["", "95% CI", "B", "C"], ["r1", "1.5", "2.5", "3.5"]]
    check = {"checked": True, "unverified": [], "missing": [], "layer": 3, "shifted": []}
    d = T.decide({"text": old}, new, check)
    assert (d["status"], d["reason"], d["text"]) == ("replaced", None, T.to_block_text(new))
    assert not hasattr(T, "unnamed_values")


# ---- the header check ---------------------------------------------------------------
def head_layer(header, nrows=4):
    """words and spans of a layer: `header` is a list of lines of (text, centre x), then nrows rows of three numbers with
    a label word, 12 points apart; column centres COLS, labels at 40."""
    placed = list(header) + [[(f"r{r}", 40)] + plain(r) for r in range(nrows)]
    return grid(placed)


def md_head(head, nrows=4, second=None):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    if second:
        lines.append("| " + " | ".join(second) + " |")
    return "\n".join(lines + ["| " + " | ".join([f"r{r}"] + values(r)) + " |" for r in range(nrows)])


def lost(header, markdown, nrows=4, **kw):
    words, spans = head_layer(header, nrows)
    return T.lost_header(T.parse_reading(reply(markdown))[0], words, spans, **kw)


GROUPED = [[("Seen", 150), ("Unseen", 250)], [("Model", 40), ("Score", 100), ("Score", 200), ("Score", 300)]]


def test_a_reading_that_leaves_out_the_group_names_has_lost_header_words():
    dropped = md_head(["Model", "Score", "Score", "Score"])
    assert lost(GROUPED, dropped) == ["seen", "unseen"]
    assert lost(GROUPED, md_head(["Model", "Score", "Seen Score", "Unseen Score"])) == []
    assert lost(GROUPED, md_head(["", "Seen", "", "Unseen"], second=["Model", "Score", "Score", "Score"])) == []   # a header row of its own


def test_a_dropped_group_name_makes_a_reading_kept_with_its_own_reason_(monkeypatch):
    monkeypatch.setattr(T, "CHECK_LOST_HEADER", True)
    words, spans = head_layer(GROUPED)
    job = {"block": "b1", "page": 1, "box": [0, 0, 1, 1], "words": words, "spans": spans, "text": "- old", "fallback": False}
    rec = T.read_one(job, b"png", lambda b: reply(md_head(["Model", "Score", "Score", "Score"])))
    assert (rec["status"], rec["reason"], rec["text"]) == ("kept", "lost_header", "- old")
    rec = T.read_one(job, b"png", lambda b: reply(md_head(["Model", "Seen Score", "Unseen Score", "Score"])))
    assert rec["status"] == "replaced"
    monkeypatch.setattr(T, "CHECK_LOST_HEADER", False)
    rec = T.read_one(job, b"png", lambda b: reply(md_head(["Model", "Score", "Score", "Score"])))
    assert (rec["status"], rec["reason"]) == ("replaced", None)


def test_by_default_a_reading_lacking_a_header_word_is_not_rejected():
    assert T.CHECK_LOST_HEADER is False
    words, spans = head_layer(GROUPED)
    job = {"block": "b1", "page": 1, "box": [0, 0, 1, 1], "words": words, "spans": spans, "text": "- old", "fallback": False}
    rec = T.read_one(job, b"png", lambda b: reply(md_head(["Model", "Score", "Score", "Score"])))
    assert (rec["status"], rec["reason"]) == ("replaced", None)


def test_a_word_of_the_header_is_looked_for_in_the_rows_above_the_first_data_row_only():
    # the group names written as the first cells of the data rows (every value then sits one column off) are not header words
    md = "| Model | Score | Score | Score |\n|---|---|---|---|\n| Seen | r0 | 0.1 | 0.2 |"
    assert lost(GROUPED, md_head(["Model", "Score", "Score", "Score"])) == ["seen", "unseen"]
    stray = md_head(["Model", "Score", "Score", "Score"]).replace("| r0 |", "| Seen Unseen r0 |")
    assert lost(GROUPED, stray) == ["seen", "unseen"] and lost(GROUPED, stray, anywhere=True) == []


def test_what_the_check_allows_for():
    header = [[("Model", 40), ("Performance", 150), ("ﬁnal", 250), ("Éèêë", 300), ("of", 340), ("N", 360)]]
    ok = md_head(["Model", "Performance", "final", "x"])
    assert lost(header, ok) == []                                                         # a ligature, words under three letters, a garbled word
    assert lost(header, md_head(["Model", "Performanse", "final", "x"])) == []          # a character different in a word of eight letters
    assert lost(header, md_head(["Model", "Performanxe", "final", "x"])) == []
    assert lost(header, md_head(["Model", "Perfoxmanxe", "final", "x"])) == []          # two, in a word of eleven
    assert lost(header, md_head(["Model", "Perfxxmanxe", "final", "x"])) == ["performance"]   # three
    assert lost([[("Model", 40), ("Acc", 150), ("Seen", 250)]], md_head(["Model", "Ace", "Seem", "x"])) == ["acc"]   # three letters: no slack; four: one


def test_a_word_hyphenated_at_the_end_of_a_line_is_the_joined_word():
    header = [[("Model", 40), ("Perfor-", 150)], [("mance", 150), ("Score", 250)]]
    assert lost(header, md_head(["Model", "Performance", "Score", "x"])) == []
    assert lost(header, md_head(["Model", "Score", "x", "y"])) == ["performance"]
    assert lost([[("Model", 40), ("Perfor-", 150)]], md_head(["Model", "Performance", "x", "y"])) == []   # no continuation: its start is looked for
    assert lost([[("Model", 40), ("Perfor-", 150)]], md_head(["Model", "Score", "x", "y"])) == ["perfor"]


def test_no_evidence_is_no_lost_header():
    words, spans = head_layer(GROUPED)
    rows = T.parse_reading(reply(md_head(["Model", "Score", "Score", "Score"])))[0]
    assert T.lost_header(rows, words, []) == [] and T.lost_header(rows, [], []) == []
    other = T.parse_reading(reply("| Model | A | B | C |\n|---|---|---|---|\n| r | 91.5 | 92.5 | 93.5 |\n| r | 94.5 | 95.5 | 96.5 |"))[0]   # no number of it is in the layer
    assert T.lost_header(other, words, spans) == []
    assert T.lost_header([["a", "b"], ["c", "d"]], ["Seen", "Unseen"], [[0, 0, 5, 5], [6, 0, 9, 5]]) == []


def test_a_page_set_sideways_is_checked_along_the_rows_of_the_table(tmp_path):
    # the table's text runs upward: its columns are bands of y on the page, and the rows run left to right in
    # reading order, so x of the upright frame is -y
    assert T._upright([10, 100, 20, 110], (0, -1)) == [-110, 10, -100, 20]
    assert T._upright([10, 100, 20, 110], (0, 1)) == [100, -20, 110, -10]
    assert T._upright([10, 100, 20, 110], (-1, 0)) == [-20, -110, -10, -100]
    assert T._upright([10, 100, 20, 110], (1, 0)) == [10, 100, 20, 110]
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    for k, word in enumerate(["alpha", "beta", "gamma"]):   # one line of three words, set upward: first word lowest
        page.insert_text((200, 400 - 60 * k), word, fontsize=10, rotate=90)
    path = tmp_path / "up.pdf"
    doc.save(path)
    block = {"id": "b1", "type": "table", "page": 1, "bbox": [190, 180, 215, 410], "text": "- x"}
    [job] = T.table_jobs(path, [block])
    assert job["words"] == ["alpha", "beta", "gamma"]
    xs = [s[0] for s in job["spans"]]
    assert xs == sorted(xs) and xs[0] < xs[1] < xs[2]


def twin_trap(k, cells=1):
    """A reading and layer in which a cell of k numbers has up to six equal twins for each of them (blocks of copies in
    reverse order over the value column, then the real line): the number of ways to pick one twin per number is 6**k."""
    words, spans, rows, y = [], [], [["Name", "Score"]], 0

    def line(items):
        nonlocal y
        for x, w in items:
            words.append(w)
            spans.append([x, y, x + 10, y + 8])
        y += 20
    line([(0, "Name"), (100, "Score")])
    for r in range(12):
        line([(0, str(1000 + r)), (100, str(2000 + r))])
        rows.append([str(1000 + r), str(2000 + r)])
    for c in range(cells):
        values = list(range(10 * (c + 1), 10 * (c + 1) + k))      # distinct per cell, so no number has more than six twins
        for v in reversed(values):
            line([(100 + 2 * i, str(v)) for i in range(5)])
        line([(95 + 3 * i, str(v)) for i, v in enumerate(values)])
        rows.append([" ".join(map(str, values)), ""])
    return rows, words, spans


def test_the_twin_search_ends_after_a_bounded_number_of_steps_whatever_the_cell_holds():
    # 6**30 picks: the search could not end if it walked them; no clock, the step counter is the proof
    rows, words, spans = twin_trap(30)
    work = T._Work(T.MAX_WORK)
    assert T.check_columns(rows, words, spans, work) == [(13, 0)]        # not excused: the search gave up
    assert 0 < work.spent <= T.MAX_CELL_WORK and work.left == T.MAX_WORK - work.spent
    assert T.check_columns(rows, words, spans) == [(13, 0)]


def test_the_twin_searches_of_one_reading_share_a_bound():
    rows, words, spans = twin_trap(20, cells=4)
    work = T._Work(2 * T.MAX_CELL_WORK + 1)
    assert T.check_columns(rows, words, spans, work) == [(13, 0), (14, 0), (15, 0), (16, 0)]
    assert work.spent <= 2 * T.MAX_CELL_WORK + 1 and work.left >= 0
    work = T._Work(0)
    assert T.check_columns(rows, words, spans, work)[0] == (13, 0) and work.spent == 0


def test_a_cell_with_few_twins_is_still_excused_by_one_that_puts_it_in_place():
    # the search is unchanged where it ends: the line prints 5.2 twice, once between columns and once over its own
    placed = [plain(r) for r in range(4)] + [[("1.1", COLS[0]), ("5.2", 150), ("5.2", COLS[1]), ("5.3", COLS[2])]]
    table = [values(r) for r in range(4)] + [["1.1", "5.2", "5.3"]]
    words, spans = grid(placed)
    work = T._Work(T.MAX_WORK)
    assert T.check_columns(reading(table), words, spans, work) == [] and work.spent > 0


def test_the_column_check_takes_its_numbers_from_the_same_view_as_the_number_check():
    # the layer prints a bracketed pair as one word over the first column; the reading splits it over two columns.
    # The number check counts the pair as two numbers, so the column check must see both sit over the first column
    placed = [plain(r) for r in range(4)] + [[("(5.1,5.2)", COLS[0])], [("(6.1,6.2)", COLS[0])]]
    table = [values(r) for r in range(4)] + [["5.1", "5.2", ""], ["6.1", "6.2", ""]]
    words, spans = grid(placed)
    assert T.check_numbers(reading(table), words)["unverified"] == []
    assert T.check_columns(reading(table), words, spans) == [(4, 2), (5, 2)]
    # and a thousands group written with a space in one cell is one number there, at its word
    placed = [[(f"{r + 1},234", COLS[0]), (f"{r + 1}.2", COLS[1]), (f"{r + 1}.3", COLS[2])] for r in range(6)]
    table = [[f"{r + 1} 234", f"{r + 1}.2", f"{r + 1}.3"] for r in range(6)]
    words, spans = grid(placed)
    assert T.check_numbers(reading(table), words)["unverified"] == []
    assert T.check_columns(reading(table), words, spans) == []


def test_a_reading_that_glues_two_cells_into_one_is_refused_by_the_number_check():
    head = ["Name", "A", "B"]
    layer_rows = [head] + [[f"m{r}", f"{10 + r}.{r}", f"{30 + r}.{r + 1}"] for r in range(5)]
    words, spans = [], []
    for y, row in enumerate(layer_rows):
        for x, w in zip((0, 100, 200), row):
            words.append(w)
            spans.append([x, y * 20, x + 20, y * 20 + 8])
    for glued in ("12.2,32.3", "32.3,12.2"):
        rows = [r[:] for r in layer_rows]
        rows[3][1], rows[3][2] = glued, ""
        check = T.check_numbers(rows, words)
        check["shifted"] = T.check_columns(rows, words, spans)
        d = T.decide({"text": "old"}, rows, check)
        assert (d["status"], d["reason"], d["text"]) == ("kept", "unverified_numbers", "old"), glued
    # the same two layer cells as ordinary layer words, written into the right cells, pass
    check = T.check_numbers(layer_rows, words)
    assert T.decide({"text": "old"}, layer_rows, {**check, "shifted": T.check_columns(layer_rows, words, spans)})["status"] == "replaced"
    # layer cells '12' and '34' written '12,34'
    rows = [head, ["x", "12,34", ""]]
    assert T.check_numbers(rows, ["Name", "A", "B", "x", "12", "34"])["unverified"] == ["12,34"]


# ---- read_one -------------------------------------------------------------------
JOB = {"block": "b3", "page": 1, "box": [0, 0, 1, 1], "words": LAYER, "text": "- old", "fallback": True}


def test_read_one_builds_the_request_and_returns_the_record():
    seen = []

    def post(body):
        seen.append(body)
        return reply(GOOD)
    rec = T.read_one(JOB, b"png", post)
    assert seen[0]["max_tokens"] == round(T.CAP_HEADROOM * T.estimate_tokens(LAYER)) and seen[0]["temperature"] == 0
    assert rec["status"] == "replaced" and rec["text"] == GOOD_TEXT and rec["fallback"] is True
    assert rec["raw"] == GOOD and rec["seconds"] >= 0 and rec["block"] == "b3"


def test_a_table_with_no_text_layer_gets_the_full_ceiling():
    assert T.request_body(b"png", [])["max_tokens"] == T.MAX_TOKENS == T.request_body(b"png")["max_tokens"]
    assert T.request_body(b"png", ["a", "1"])["max_tokens"] < T.MAX_TOKENS


def test_read_one_rejection_is_a_kept_record():
    rec = T.read_one(JOB, b"png", lambda b: reply(GOOD, finish="length"))
    assert rec["status"] == "kept" and rec["reason"] == "length" and rec["text"] == "- old"


def test_an_exception_from_post_propagates():
    def boom(body):
        raise ConnectionError("engine down")
    with pytest.raises(ConnectionError):
        T.read_one(JOB, b"png", boom)


# ---- the store ------------------------------------------------------------------
PID = "paper-1"


def record(block, status="replaced", **kw):
    return {"block": block, "status": status, "text": "- a = 1", "raw": "| a |", "reason": None,
            "unverified": ["7.26"], "missing": ["7.25"], "fallback": False, "seconds": 3.5, **kw}


@pytest.fixture
def store(tmp_path):
    s = T.Store(tmp_path / "data" / T.DB_NAME)
    yield s
    s.close()


def test_store_put_get_pending_counts_delete(store):
    v = T.reader_version("model-a")
    store.put(PID, v, record("b3"))
    store.put(PID, v, record("b9", "kept", reason="ragged", fallback=True))
    store.put("other", v, record("b3"))
    got = store.get(PID, v)
    assert set(got) == {"b3", "b9"} and got["b3"]["unverified"] == ["7.26"] and got["b9"]["fallback"] is True
    assert got["b9"]["reason"] == "ragged" and got["b3"]["seconds"] == 3.5 and got["b3"]["created"]
    assert store.pending(PID, ["b3", "b4", "b9", "b5"], v) == ["b4", "b5"]
    assert store.counts(PID, v) == {"same": 0, "replaced": 1, "kept": 1, "unchecked": 0, "merged": 0}
    store.put(PID, v, record("b3", "same"))                 # the same key is replaced, not added
    assert store.counts(PID, v)["same"] == 1 and len(store.get(PID, v)) == 2
    store.delete_paper(PID)
    assert store.get(PID, v) == {} and len(store.get("other", v)) == 1


def test_a_new_reader_version_starts_empty(store):
    a, b = T.reader_version("model-a"), T.reader_version("model-b")
    store.put(PID, a, record("b3"))
    assert store.get(PID, b) == {} and store.pending(PID, ["b3"], b) == ["b3"] and store.pending(PID, ["b3"], a) == []


def test_reader_version_follows_prompt_rules_and_model(monkeypatch):
    base = T.reader_version("m")
    assert base == T.reader_version("m") and len(base) == 16
    assert T.reader_version("m2") != base
    monkeypatch.setattr(T, "PROMPT", T.PROMPT + " Be careful.")
    assert T.reader_version("m") != base
    monkeypatch.undo()
    monkeypatch.setattr(T, "RULES_VERSION", T.RULES_VERSION + 1)
    assert T.reader_version("m") != base


def test_ids_are_validated_and_text_is_never_sql(store):
    v = T.reader_version("m")
    for bad in ("../x", "", "a b", "x'; DROP TABLE readings;--", None, "a" * 200):
        with pytest.raises(ValueError):
            store.get(bad, v)
    with pytest.raises(ValueError):
        store.put(PID, v, record("b3'; --"))
    with pytest.raises(ValueError):
        store.pending(PID, ["ok", "no/slash"], v)
    with pytest.raises(ValueError):
        store.get(PID, "not-a-version")
    # paper text in the stored fields is data
    nasty = "'); DROP TABLE readings; --"
    store.put(PID, v, record("b3", text=nasty, raw=nasty))
    assert store.get(PID, v)["b3"]["text"] == nasty and store.counts(PID, v)["replaced"] == 1


def test_the_file_is_private_and_survives_reopening(tmp_path):
    path = tmp_path / "d" / T.DB_NAME
    s = T.Store(path)
    s.put(PID, T.reader_version("m"), record("b3"))
    s.close()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    s = T.Store(path)
    assert set(s.get(PID, T.reader_version("m"))) == {"b3"} and s.recovered is None
    assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == len(T.MIGRATIONS)
    s.close()


def test_a_corrupt_file_is_moved_aside_and_rebuilt(tmp_path):
    path = tmp_path / T.DB_NAME
    path.write_bytes(b"this is not a database" * 100)
    s = T.Store(path)
    assert s.recovered and (tmp_path / (T.DB_NAME + ".corrupt")).exists()
    v = T.reader_version("m")
    s.put(PID, v, record("b3"))
    assert set(s.get(PID, v)) == {"b3"} and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    s.close()


def test_a_file_from_a_newer_version_is_moved_aside(tmp_path):
    path = tmp_path / T.DB_NAME
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE x (a)")
    db.execute(f"PRAGMA user_version = {len(T.MIGRATIONS) + 5}")
    db.commit()
    db.close()
    s = T.Store(path)
    assert s.recovered and (tmp_path / (T.DB_NAME + ".corrupt")).exists() and s.get(PID, T.reader_version("m")) == {}
    s.close()


def test_a_status_the_table_does_not_know_is_refused(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.put(PID, T.reader_version("m"), record("b3", "great"))


def test_kept_reasons_counts_only_the_kept_tables(store):
    store.put(PID, "0123456789abcdef", record("b1", "kept", reason="length"))
    store.put(PID, "0123456789abcdef", record("b2", "kept", reason="length"))
    store.put(PID, "0123456789abcdef", record("b3", "kept", reason=None))
    store.put(PID, "0123456789abcdef", record("b4", "replaced"))
    assert store.kept_reasons(PID, "0123456789abcdef") == {"length": 2, "unknown": 1}
    assert store.kept_reasons(PID, "fedcba9876543210") == {}


def test_a_file_from_before_merged_is_migrated_with_its_rows_and_then_takes_the_new_status(tmp_path):
    path = tmp_path / T.DB_NAME
    old = sqlite3.connect(path)
    T._v1(old)
    T._v2(old)
    old.execute("PRAGMA user_version = 2")
    v = T.reader_version("m")
    old.execute("INSERT INTO readings (paper, block, version, status, text, raw, created, jobhash) VALUES (?, 'b3', ?, 'kept', '- x', 'r', 'now', 'h')",
                (PID, v))
    old.commit()
    old.close()
    s = T.Store(path)
    assert s.recovered is None and s.get(PID, v)["b3"]["raw"] == "r" and s.get(PID, v)["b3"]["jobhash"] == "h"
    s.put(PID, v, record("b5", "merged", text=T.SHARED_ROWS))
    assert s.counts(PID, v) == {"same": 0, "replaced": 0, "kept": 1, "unchecked": 0, "merged": 1}
    s.close()


# ---- readings are tied to the block they were read for -------------------------------
def test_a_file_from_the_first_version_is_migrated_and_its_readings_are_read_again(tmp_path):
    path = tmp_path / T.DB_NAME
    old = sqlite3.connect(path)
    T._v1(old)
    old.execute("PRAGMA user_version = 1")
    v = T.reader_version("m")
    old.execute("INSERT INTO readings (paper, block, version, status, text, raw, created) VALUES (?, 'b3', ?, 'replaced', '- x', '', 'now')",
                (PID, v))
    old.commit()
    old.close()
    s = T.Store(path)
    assert s.recovered is None and set(s.get(PID, v)) == {"b3"}               # the row survived the migration
    assert s.get(PID, v)["b3"]["jobhash"] == ""
    assert s.get(PID, v, {"b3": "abc"}) == {} and s.pending(PID, ["b3"], v, {"b3": "abc"}) == ["b3"]   # but it never matches
    s.close()


def test_a_reading_counts_only_for_the_block_it_was_made_for(store):
    v = T.reader_version("m")
    store.put(PID, v, record("b3", jobhash="aaa"))
    store.put(PID, v, record("b4", jobhash="bbb", status="kept", reason="lost_numbers"))
    now = {"b3": "aaa", "b4": "changed"}
    assert store.pending(PID, ["b3", "b4"], v, now) == ["b4"] and set(store.get(PID, v, now)) == {"b3"}
    assert store.counts(PID, v, now)["replaced"] == 1 and store.counts(PID, v, now)["kept"] == 0
    assert store.kept_reasons(PID, v, now) == {} and store.kept_reasons(PID, v) == {"lost_numbers": 1}
    assert store.pending(PID, ["b3", "b4"], v) == []    # without hashes the old question is unchanged


def test_block_hash_follows_text_page_and_box_only():
    b = {"id": "b3", "type": "table", "page": 2, "bbox": [10.01, 20, 30, 40], "text": "- a = 1"}
    h = T.block_hash(b)
    assert h == T.block_hash({**b, "id": "other", "bbox": [10.02, 20, 30, 40]})   # a hundredth of a point is not a change
    assert len({h, T.block_hash({**b, "text": "- a = 2"}), T.block_hash({**b, "page": 3}), T.block_hash({**b, "bbox": [11, 20, 30, 40]})}) == 4


def test_a_note_typed_over_a_table_is_neither_in_its_words_nor_in_its_picture(tmp_path):
    clean = tmp_path / "clean.pdf"
    make_pdf(clean)
    blocks = parse_pdf(clean, tmp_path / "pkg", "p")["blocks"]
    doc = pymupdf.open(clean)
    table = next(b for b in blocks if b["type"] == "table")
    x0, y0, x1, y1 = table["bbox"]
    doc[table["page"] - 1].add_freetext_annot(pymupdf.Rect(x0 + 5, y0 + 5, x1 - 5, y1 - 5), "TYPEDNOTE 123456",
                                              fill_color=(1, 0, 0))
    typed = tmp_path / "typed.pdf"
    doc.save(typed)
    [job], [same] = T.table_jobs(typed, blocks), T.table_jobs(clean, blocks)
    assert job["words"] == same["words"] and "TYPEDNOTE" not in job["words"]
    assert T.render(typed, job) == T.render(clean, same)
