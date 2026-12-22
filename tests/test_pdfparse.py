"""pdfparse.py on PDFs built inside the tests (invented ecology text, no real papers, no network)."""
import json
import re
import time

import pymupdf
import pytest

import pdfparse
from pdfparse import PdfError, parse_pdf

W, H = 612, 792
BODY = 10

SENTENCES = [
    "Freshwater mussels filter large volumes of water and anchor the sediment of a river reach.",
    "Each quadrat was searched by two divers for thirty minutes before the counts were pooled.",
    "Density varied strongly between riffles and pools, so the strata were drawn from both habitats.",
    "A second visit in late summer confirmed that the early counts were not an artefact of flow.",
    "We report the mean count per square metre together with a bootstrap interval for each site.",
    "Detection probability fell with turbidity, which we corrected using repeated passes over the plots.",
]


def prose(n, seed=0):
    """About n sentences of invented text, always the same for the same arguments."""
    return " ".join(SENTENCES[(seed + i) % len(SENTENCES)] for i in range(n))


class Builder:
    """Lays text out on pages the way a typesetter would: boxes of wrapped text at fixed places."""

    def __init__(self):
        self.doc = pymupdf.open()
        self.page = None

    def new_page(self):
        self.page = self.doc.new_page(width=W, height=H)
        return self.page

    def text(self, x, y, w, s, size=BODY, font="tiro", h=400):
        rect = pymupdf.Rect(x, y, x + w, y + h)
        left = self.page.insert_textbox(rect, s, fontsize=size, fontname=font)
        assert left >= 0, "synthetic text overflowed its box"
        return rect

    def para(self, x, y, w, s, size=BODY):
        """A paragraph; returns the y where the next one may start."""
        n_lines = max(1, int(len(s) * size * 0.5 / w) + 1)
        self.text(x, y, w, s, size=size, h=n_lines * size * 1.6 + 10)
        return y + n_lines * size * 1.25 + 12

    def heading(self, x, y, s, size=12):
        self.text(x, y, 400, s, size=size, font="hebo", h=size * 2.4)
        return y + size * 1.6 + 8

    def save(self, path):
        self.doc.save(path)
        self.doc.close()
        return path


def single_column_paper(path):
    b = Builder()
    b.new_page()
    b.text(72, 60, 468, "Sampling Freshwater Mussels With Few Plots", size=20, font="hebo", h=60)
    b.text(72, 125, 468, "A. Author and B. Author, Riverside Institute", size=11)
    y = b.heading(72, 175, "Abstract")
    y = b.para(72, y, 468, prose(4, 0))
    y = b.heading(72, y + 6, "1 Introduction")
    y = b.para(72, y, 468, prose(5, 1))
    y = b.heading(72, y + 6, "2 Methods")
    y = b.heading(72, y, "2.1 Sampling design", size=11)
    y = b.para(72, y, 468, prose(4, 2))
    b.new_page()
    y = b.heading(72, 72, "3 Results")
    y = b.para(72, y, 468, prose(4, 3))
    y = b.heading(72, y + 6, "References")
    b.text(72, y, 468, "[1] A. Author. Mussel beds of the upper river. Journal of Rivers, 2019.\n"
                       "[2] B. Author. Plots and strata. Riverine Methods, 2021.\n"
                       "[3] C. Author. Counting without bias. Field Notes, 2022.", h=80)
    y += 90
    y = b.heading(72, y, "A Additional site data")
    y = b.para(72, y, 468, prose(3, 4))
    b.new_page()
    y = b.heading(72, 72, "B Counting protocol")
    b.para(72, y, 468, prose(3, 5))
    return b.save(path)


@pytest.fixture(scope="module")
def paper_pdf(tmp_path_factory):
    return single_column_paper(tmp_path_factory.mktemp("pdf") / "paper.pdf")


@pytest.fixture(scope="module")
def parsed(paper_pdf, tmp_path_factory):
    out = tmp_path_factory.mktemp("pkg")
    return parse_pdf(paper_pdf, out, "synthetic-1"), out


def by_text(data, start):
    return next(b for b in data["blocks"] if b["text"].startswith(start))


# --- schema ---------------------------------------------------------------

def check_invariants(data):
    ids = [b["id"] for b in data["blocks"]]
    assert ids == [f"b{i}" for i in range(1, len(ids) + 1)]
    sec_ids = [s["id"] for s in data["sections"]]
    assert len(set(sec_ids)) == len(sec_ids)
    pages = {p["page"]: p for p in data["pages"]}
    for b in data["blocks"]:
        assert b["type"] in pdfparse.TYPES
        assert b["zone"] in ("front", "body", "appendix", "references")
        assert b["section"] is None or b["section"] in sec_ids
        assert len(b["bbox"]) == 4 and all(isinstance(v, (int, float)) for v in b["bbox"])
        x0, y0, x1, y1 = b["bbox"]
        pg = pages[b["page"]]
        assert 0 <= x0 <= x1 <= pg["width"] and 0 <= y0 <= y1 <= pg["height"]
    for s in data["sections"]:
        assert s["parent"] is None or s["parent"] in sec_ids
    pages_seen = [b["page"] for b in data["blocks"]]
    assert pages_seen == sorted(pages_seen)


def test_package_is_written_and_valid(parsed):
    data, out = parsed
    assert json.loads((out / "blocks.json").read_text()) == data
    assert not (out / "blocks.json.tmp").exists()
    assert data["schema"] == 1 and data["paper_id"] == "synthetic-1"
    assert data["parser"]["name"] == "fast"
    assert [p["page"] for p in data["pages"]] == [1, 2, 3]
    assert data["pages"][0]["width"] == W and data["pages"][0]["height"] == H
    check_invariants(data)


def test_title_is_found(parsed):
    data, _ = parsed
    assert data["title"] == "Sampling Freshwater Mussels With Few Plots"
    title = by_text(data, "Sampling Freshwater")
    assert title["type"] == "heading" and title["section"] is None and "title" in title["flags"]
    assert all(s["title"] != data["title"] for s in data["sections"])


# --- sections and zones ---------------------------------------------------

def test_section_tree_and_levels(parsed):
    data, _ = parsed
    got = [(s["title"], s["level"], s["zone"]) for s in data["sections"]]
    assert got == [
        ("Abstract", 1, "body"), ("1 Introduction", 1, "body"), ("2 Methods", 1, "body"),
        ("2.1 Sampling design", 2, "body"), ("3 Results", 1, "body"), ("References", 1, "references"),
        ("A Additional site data", 1, "appendix"), ("B Counting protocol", 1, "appendix"),
    ]
    sec = {s["title"]: s for s in data["sections"]}
    assert sec["2.1 Sampling design"]["parent"] == sec["2 Methods"]["id"]
    assert sec["2 Methods"]["parent"] is None
    assert sec["2.1 Sampling design"]["page"] == 1 and sec["3 Results"]["page"] == 2


def test_blocks_before_the_first_heading_have_no_section(parsed):
    data, _ = parsed
    before = [b for b in data["blocks"] if b["zone"] == "front"]
    assert before and all(b["section"] is None for b in before)
    intro = by_text(data, "Freshwater mussels filter")
    assert intro["section"] == next(s["id"] for s in data["sections"] if s["title"] == "Abstract")


def test_zones(parsed):
    data, _ = parsed
    assert by_text(data, "A. Author and B. Author")["zone"] == "front"
    assert by_text(data, "Freshwater mussels filter")["zone"] == "body"
    refs = [b for b in data["blocks"] if b["zone"] == "references"]
    assert [b["type"] for b in refs] == ["heading", "reference", "reference", "reference"]
    assert refs[1]["text"].startswith("[1] A. Author") and refs[3]["text"].startswith("[3] C. Author")
    # An appendix placed after the references is still the appendix.
    appendix = [b for b in data["blocks"] if b["zone"] == "appendix"]
    assert [b["text"][:1] for b in appendix if b["type"] == "heading"] == ["A", "B"]
    assert appendix[0]["page"] == 2 and appendix[-1]["page"] == 3


# --- reading order --------------------------------------------------------

def test_two_column_page_reads_left_column_first(tmp_path):
    b = Builder()
    b.new_page()
    b.text(72, 60, 468, "Quadrat Surveys in Two Columns", size=18, font="hebo", h=40)
    for col, x in enumerate((72, 318)):
        y = 120
        for k in range(3):
            y = b.para(x, y, 222, f"{'LEFT' if col == 0 else 'RIGHT'}{k} " + prose(3, k + col))
    path = b.save(tmp_path / "two.pdf")
    data = parse_pdf(path, tmp_path / "pkg", "two")
    order = [b["text"].split()[0] for b in data["blocks"] if b["text"].startswith(("LEFT", "RIGHT"))]
    assert order == ["LEFT0", "LEFT1", "LEFT2", "RIGHT0", "RIGHT1", "RIGHT2"]


def test_header_footer_and_page_numbers_are_dropped(tmp_path):
    b = Builder()
    for n in range(1, 5):
        b.new_page()
        b.text(72, 28, 468, "Journal of Invented Rivers - running head", size=8)
        b.text(300, 760, 40, str(n), size=9)
        y = b.heading(72, 100, f"{n} Section number {n}")
        b.para(72, y, 468, prose(4, n))
    data = parse_pdf(b.save(tmp_path / "hf.pdf"), tmp_path / "pkg", "hf")
    assert not any("running head" in x["text"] for x in data["blocks"])
    assert not any(x["text"] in {"1", "2", "3", "4"} for x in data["blocks"])
    assert len([x for x in data["blocks"] if x["type"] == "heading"]) == 4


def test_paragraph_continues_across_a_page_break(tmp_path):
    b = Builder()
    b.new_page()
    b.heading(72, 72, "1 Introduction")
    b.text(72, 640, 468, "The survey crews returned to the same plots every summer, and over the years "
                         "the counts rose steadily until the river was reopened to dredging and the", h=60)
    b.new_page()
    b.text(72, 72, 468, "mussel beds were buried under silt, which ended the series of observations "
                        "at the oldest site.", h=60)
    data = parse_pdf(b.save(tmp_path / "join.pdf"), tmp_path / "pkg", "join")
    paras = [x for x in data["blocks"] if x["type"] == "paragraph"]
    assert len(paras) == 1
    assert "and the mussel beds were buried" in paras[0]["text"]
    assert paras[0]["page"] == 1


def test_hyphenated_line_ends_are_joined_and_lists_found(tmp_path):
    b = Builder()
    b.new_page()
    b.heading(72, 72, "1 Introduction")
    b.text(72, 110, 468, "The evalu-\nation of every quadrat took one afternoon and a boat.", h=40)
    b.text(72, 170, 468, "- first the stratum is chosen\n- then the plot is placed\n"
                          "- finally the divers count", h=60)
    data = parse_pdf(b.save(tmp_path / "list.pdf"), tmp_path / "pkg", "list")
    assert "evaluation of every quadrat" in by_text(data, "The evalu")["text"]
    lst = next(x for x in data["blocks"] if x["type"] == "list")
    assert lst["text"].split("\n") == ["• first the stratum is chosen", "• then the plot is placed",
                                       "• finally the divers count"]


# --- tables and figures ---------------------------------------------------

def draw_table(page, x, y, rows, col_w=90, row_h=18):
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            rect = pymupdf.Rect(x + c * col_w, y + r * row_h, x + (c + 1) * col_w, y + (r + 1) * row_h)
            page.draw_rect(rect, width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 5), cell, fontsize=9, fontname="helv")
    return y + len(rows) * row_h


def test_table_becomes_rows_with_caption_and_crop(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.text(72, 110, 468, "Table 1: Mussels per square metre at three invented sites.", size=9, h=20)
    draw_table(page, 72, 135, [["Site", "Density", "Interval"], ["Alder Creek", "12.4", "10.1-14.8"],
                               ["Birch Run", "7.9", "6.0-9.7"], ["Cedar Bend", "21.3", "18.2-24.5"]])
    b.para(72, 230, 468, prose(3, 1))
    out = tmp_path / "pkg"
    data = parse_pdf(b.save(tmp_path / "table.pdf"), out, "table")
    check_invariants(data)
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["label"] == "Table 1"
    assert table["text"].split("\n") == [
        "- Site = Alder Creek; Density = 12.4; Interval = 10.1-14.8",
        "- Site = Birch Run; Density = 7.9; Interval = 6.0-9.7",
        "- Site = Cedar Bend; Density = 21.3; Interval = 18.2-24.5",
    ]
    cap = next(x for x in data["blocks"] if x["id"] == table["caption"])
    assert cap["type"] == "caption" and cap["label"] == "Table 1" and cap["text"].startswith("Table 1:")
    assert (out / table["crop"]).is_file() and (out / table["crop"]).stat().st_size > 200
    assert data["quality"]["flagged_pages"] == []


def test_a_column_edge_through_a_word_does_not_cut_the_word_between_two_cells(tmp_path):
    b = Builder()
    page = b.new_page()
    b.text(72, 110, 468, "Table 6: Totals by site.", size=9, h=20)
    edges = [72, 142, 212, 282]
    for r, (a, t, s) in enumerate([("Site", "Total", "Share"), ("Alder", "123456789.1234", "4.1"), ("Birch", "987654321.4567", "5.0")]):
        for c, text in enumerate((a, t, s)):
            page.draw_rect(pymupdf.Rect(edges[c], 135 + r * 18, edges[c + 1], 153 + r * 18), width=0.8)
            # the long numbers start late in their cell and run over its right edge; the next cell starts later still
            dx = 4 if not r else (8, 12)[c - 1] if c else 4
            page.insert_text((edges[c] + dx, 148 + r * 18), text, fontsize=9, fontname="helv")
    data = parse_pdf(b.save(tmp_path / "cut.pdf"), tmp_path / "pkg", "cut")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n") == ["- Site = Alder; Total = 123456789.1234; Share = 4.1",
                                         "- Site = Birch; Total = 987654321.4567; Share = 5.0"]


def test_a_word_that_starts_left_of_the_first_column_keeps_its_first_letters(tmp_path):
    b = Builder()
    page = b.new_page()
    b.text(72, 110, 468, "Table 7: Counts by site.", size=9, h=20)
    for r, row in enumerate([["Site", "Count", "Share"], ["Alderwood", "12", "4.1"], ["Birchwood", "7", "5.0"]]):
        for c, text in enumerate(row):
            x = 100 + c * 70
            page.draw_rect(pymupdf.Rect(x, 135 + r * 18, x + 70, 153 + r * 18), width=0.8)
            page.insert_text((x + 4 - (14 if c == 0 and r else 0), 148 + r * 18), text, fontsize=9, fontname="helv")
    data = parse_pdf(b.save(tmp_path / "edge.pdf"), tmp_path / "pkg", "edge")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n") == ["- Site = Alderwood; Count = 12; Share = 4.1", "- Site = Birchwood; Count = 7; Share = 5.0"]


def test_a_header_or_cell_with_an_equals_sign_cannot_be_read_as_a_value(tmp_path):
    b = Builder()
    page = b.new_page()
    b.text(72, 110, 468, "Table 5: Gain by budget.", size=9, h=20)
    draw_table(page, 72, 135, [["Site", "Gain (B = 1)", "Gain (B = 2)"], ["Alder", "3.2", "4.1"], ["Birch; east", "2.7", "5.0"]])
    data = parse_pdf(b.save(tmp_path / "eq.pdf"), tmp_path / "pkg", "eq")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n") == ["- Site = Alder; Gain (B=1) = 3.2; Gain (B=2) = 4.1",
                                         "- Site = Birch, east; Gain (B=1) = 2.7; Gain (B=2) = 5.0"]
    for line in table["text"].split("\n"):
        assert all(c.count(" = ") == 1 for c in line[2:].split("; "))


def sideways_page(doc, turn, rows, upright=None):
    """A portrait page whose text runs up the page (turn 90) or down it (turn 270): a caption and a
    ruled table laid out as on a landscape page, then drawn turned. upright is an ordinary
    horizontal line (text, x, y) set on the same page."""
    page = doc.new_page(width=W, height=H)
    lw, lh = H, W                                    # the landscape frame the page is read in

    def at(x, y):                                    # a point of the landscape frame on the portrait page
        return pymupdf.Point(y, H - x) if turn == 90 else pymupdf.Point(W - y, x)

    page.insert_text(at(72, 60), "Table 4: Counts by site, set sideways.", fontsize=9, fontname="helv", rotate=turn)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            a, b = at(72 + c * 110, 80 + r * 18), at(72 + (c + 1) * 110, 80 + (r + 1) * 18)
            page.draw_rect(pymupdf.Rect(a, b).normalize(), width=0.8)
            page.insert_text(at(72 + c * 110 + 4, 80 + (r + 1) * 18 - 5), cell, fontsize=9, fontname="helv", rotate=turn)
    if upright:
        page.insert_text((upright[1], upright[2]), upright[0], fontsize=9, fontname="helv")
    return page


SIDEWAYS_SITES = ["Alder Creek", "Birch Run", "Cedar Bend", "Elm Gap", "Fir Hollow", "Hazel Ford", "Larch Point", "Maple Reach"]
SIDEWAYS_ROWS = [["Site", "Density", "Interval"]] + [[n, f"{i + 3}.{i + 1}", f"{i + 1}.5-{i + 5}.9"] for i, n in enumerate(SIDEWAYS_SITES)]
SIDEWAYS_TEXT = [f"- Site = {n}; Density = {i + 3}.{i + 1}; Interval = {i + 1}.5-{i + 5}.9" for i, n in enumerate(SIDEWAYS_SITES)]


@pytest.mark.parametrize("turn", [90, 270], ids=["text running up", "text running down"])
def test_a_sideways_table_page_is_read_as_upright_rows(tmp_path, turn):
    doc = pymupdf.open()
    sideways_page(doc, turn, SIDEWAYS_ROWS)
    path = tmp_path / "side.pdf"
    doc.save(path)
    data = parse_pdf(path, tmp_path / "pkg", "side")
    check_invariants(data)
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n") == SIDEWAYS_TEXT
    assert table["label"] == "Table 4" and table["flags"] == []
    assert data["quality"]["flagged_pages"] == []
    # the box stays in the page's own frame: it surrounds the cells where they are drawn
    cells = [pymupdf.Rect(w[:4]) for w in doc[0].get_text("words") if w[4] in ("3.1", "10.8", "Maple")]
    assert all(pymupdf.Rect(table["bbox"]).contains(c) for c in cells)
    crop = pymupdf.Pixmap(str(tmp_path / "pkg" / table["crop"]))
    assert crop.width < crop.height                   # drawn turned: the picture of the table is tall, not wide


def test_the_upright_parts_of_a_sideways_page_are_kept(tmp_path):
    doc = pymupdf.open()
    sideways_page(doc, 90, SIDEWAYS_ROWS, upright=("Sampling notes are kept in the field log.", 300, 300))
    path = tmp_path / "mixed.pdf"
    doc.save(path)
    data = parse_pdf(path, tmp_path / "pkg", "mixed")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n") == SIDEWAYS_TEXT
    note = next(x for x in data["blocks"] if "field log" in x["text"])
    assert note["type"] == "paragraph" and note["text"] == "Sampling notes are kept in the field log."
    assert pymupdf.Rect(note["bbox"]).contains(pymupdf.Rect(doc[0].search_for("field log")[0]))


def test_a_page_of_upright_text_with_a_rotated_stamp_is_not_turned(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.para(72, 100, 468, prose(4, 0))
    page.insert_text((30, 700), "Stamp: a long identifier set up the margin of the page " * 2, fontsize=9, fontname="helv", rotate=90)
    data = parse_pdf(b.save(tmp_path / "stamp.pdf"), tmp_path / "pkg", "stamp")
    assert [x["type"] for x in data["blocks"]] == ["heading", "paragraph"]
    assert data["blocks"][1]["text"] == prose(4, 0)
    assert data["quality"]["flagged_pages"] == []


def test_grouped_headers_are_joined_with_a_slash(tmp_path):
    b = Builder()
    page = b.new_page()
    b.text(72, 110, 468, "Table 2: Counts by season.", size=9, h=20)
    draw_table(page, 72, 135, [["", "Spring", ""], ["Site", "Adults", "Juveniles"], ["Alder", "14", "3"],
                               ["Birch", "9", "5"]])
    data = parse_pdf(b.save(tmp_path / "grp.pdf"), tmp_path / "pkg", "grp")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"].split("\n")[0] == "- Site = Alder; Spring / Adults = 14; Spring / Juveniles = 3"


def side_label_table(path, groups, how):
    """A table typeset with horizontal rules only (no ruled cells). Each (label, rows) group is
    set between two rules, its label written once: on a line of its own above its rows
    ("above"), centred beside them ("centred"), turned 90 degrees beside them ("turned"), on the
    first row of the group ("top"), or not at all ("none"). Each row holds a name and 3 + 2 + 3 numbers in three column groups."""
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_text((72, 110), "Table 1: Counts by habitat.", fontsize=9, fontname="helv")
    xs, step, y = [72, 130, 240, 330, 420], 10.9, 140

    def put(x, yy, s, **kw):
        page.insert_text((x, yy), s, fontsize=9, fontname="helv", **kw)

    page.draw_line((72, y), (500, y), width=0.8)
    for x, s in zip(xs[2:], ["Spring (3)", "Summer (2)", "Autumn (3)"]):
        put(x, y + step, s)
    y += step + 3
    for x0, x1 in ((xs[2], xs[3] - 10), (xs[3], xs[4] - 10), (xs[4], 500)):
        page.draw_line((x0, y), (x1, y), width=0.3)
    for x, s in zip(xs[1:], ["Site", "A1 B1 C1", "A2 B2", "A3 B3 C3"]):
        put(x, y + step, s)
    y += step + 4
    page.draw_line((72, y), (500, y), width=0.5)
    y += 2
    n = 0
    for gi, (label, rows) in enumerate(groups):
        if how == "above":
            put(xs[1] - 3, y + step - 2, label)
            y += step
        top = y
        for name in rows:
            n += 1
            put(xs[1], y + step - 2, name)
            for x, s in zip(xs[2:], [f"{n}.11 {n}.22 {n}.33", f"{n}.44 {n}.55", f"{n}.66 {n}.77 {n}.88"]):
                put(x, y + step - 2, s)
            y += step
        mid = (top + y) / 2
        if how == "top":
            put(xs[0], top + step - 2, label)
        elif how == "centred":
            put(xs[0], mid + 3, label)
        elif how == "turned":
            put(xs[0] + 8, mid + 15, label, rotate=90)
        y += 3
        page.draw_line((72, y), (500, y), width=0.5 if gi < len(groups) - 1 else 0.8)
        y += 2
    page.insert_textbox(pymupdf.Rect(72, y + 30, 540, y + 120), prose(2, 3), fontsize=10, fontname="tiro")
    doc.save(path)
    doc.close()
    return path


def parsed_rows(text):
    """('group', [cell values]) for each '- [group] Col = value; ...' line of a table block."""
    out = []
    for line in text.split("\n"):
        m = re.match(r"^- (?:\[([^\]]*)\] )?(.*)$", line)
        out.append((m.group(1) or "", [c.split(" = ", 1)[1] for c in m.group(2).split("; ")]))
    return out


def expected_rows(groups, labelled=True):
    out, n = [], 0
    for label, names in groups:
        for name in names:
            n += 1
            out.append((label if labelled else "", [name, f"{n}.11 {n}.22 {n}.33", f"{n}.44 {n}.55", f"{n}.66 {n}.77 {n}.88"]))
    return out


TWO_GROUPS = [("Reeds", ["Alder", "Birch", "Cedar", "Elm"]), ("Gravel", ["Fir", "Hazel", "Larch"])]


@pytest.mark.parametrize("how", ["above", "centred", "turned", "top"])
@pytest.mark.parametrize("groups", [TWO_GROUPS[:1], TWO_GROUPS], ids=["one group", "two groups"])
def test_a_side_label_is_kept_as_a_group_and_does_not_merge_the_rows_it_spans(tmp_path, how, groups):
    data = parse_pdf(side_label_table(tmp_path / "t.pdf", groups, how), tmp_path / "pkg", "side")
    tables = [b for b in data["blocks"] if b["type"] == "table"]
    assert len(tables) == 1 and tables[0]["flags"] == []
    assert parsed_rows(tables[0]["text"]) == expected_rows(groups)


def unruled_top_label_table(path, groups):
    """One body with no rule between its groups; each group's label is written once, on the group's first row,
    under a header that names the label column."""
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    page.insert_text((72, 110), "Table 1: Counts by habitat.", fontsize=9, fontname="helv")
    xs, step, y = [72, 130, 240, 330, 420], 10.9, 140

    def put(x, yy, s):
        page.insert_text((x, yy), s, fontsize=9, fontname="helv")

    page.draw_line((72, y), (500, y), width=0.8)
    for x, s in zip(xs, ["Habitat", "Site", "A1 B1 C1", "A2 B2", "A3 B3 C3"]):
        put(x, y + step, s)
    y += step + 4
    page.draw_line((72, y), (500, y), width=0.5)
    y += 2
    n = 0
    for label, names in groups:
        for i, name in enumerate(names):
            n += 1
            if i == 0:
                put(xs[0], y + step - 2, label)
            put(xs[1], y + step - 2, name)
            for x, s in zip(xs[2:], [f"{n}.11 {n}.22 {n}.33", f"{n}.44 {n}.55", f"{n}.66 {n}.77 {n}.88"]):
                put(x, y + step - 2, s)
            y += step
    y += 3
    page.draw_line((72, y), (500, y), width=0.8)
    page.insert_textbox(pymupdf.Rect(72, y + 30, 540, y + 120), prose(2, 3), fontsize=10, fontname="tiro")
    doc.save(path)
    doc.close()
    return path


def test_a_label_set_once_on_the_first_row_of_its_group_names_the_rows_below_it_not_the_next_group(tmp_path):
    groups = [("Reeds", ["Alder", "Birch", "Cedar", "Elm"]), ("Gravel", ["Fir", "Hazel", "Larch", "Oak"])]
    data = parse_pdf(unruled_top_label_table(tmp_path / "t.pdf", groups), tmp_path / "pkg", "top")
    table = next(b for b in data["blocks"] if b["type"] == "table")
    assert parsed_rows(table["text"]) == expected_rows(groups)


def test_a_table_without_side_labels_has_one_row_per_line(tmp_path):
    rows = [("", ["Alder", "Birch", "Cedar", "Elm", "Fir"])]
    data = parse_pdf(side_label_table(tmp_path / "t.pdf", rows, "none"), tmp_path / "pkg", "plain")
    table = next(b for b in data["blocks"] if b["type"] == "table")
    assert parsed_rows(table["text"]) == expected_rows(rows, labelled=False)


def test_figure_with_caption(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 160, 100), False)
    pix.set_rect(pix.irect, (30, 120, 200))
    page.insert_image(pymupdf.Rect(150, 110, 450, 300), pixmap=pix)
    b.text(72, 310, 468, "Figure 1: Layout of the sampling plots along one reach.", size=9, h=20)
    b.para(72, 345, 468, prose(3, 2))
    out = tmp_path / "pkg"
    data = parse_pdf(b.save(tmp_path / "fig.pdf"), out, "fig")
    check_invariants(data)
    fig = next(x for x in data["blocks"] if x["type"] == "figure")
    assert fig["label"] == "Figure 1"
    cap = next(x for x in data["blocks"] if x["id"] == fig["caption"])
    assert cap["type"] == "caption" and cap["text"].startswith("Figure 1:")
    assert (out / fig["crop"]).is_file()
    pix = pymupdf.Pixmap(str(out / fig["crop"]))
    assert pix.width > 100 and pix.height > 100
    # The figure sits above its caption in the reading order.
    ids = [x["id"] for x in data["blocks"]]
    assert ids.index(fig["id"]) < ids.index(cap["id"])


def test_a_table_caption_with_no_table_is_flagged(tmp_path):
    b = Builder()
    b.new_page()
    b.text(72, 110, 468, "Table 3: Icons only, so the text layer has no cells.", size=9, h=20)
    b.para(72, 400, 468, prose(3, 0))
    data = parse_pdf(b.save(tmp_path / "lost.pdf"), tmp_path / "pkg", "lost")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert table["text"] == "" and "table_lost" in table["flags"]
    assert data["quality"]["flagged_pages"] == [{"page": 1, "reasons": ["table_lost"]}]


# --- equations ------------------------------------------------------------

def test_stacked_displayed_math_is_flagged_as_garbled(tmp_path):
    # The Symbol font is how a text layer looks when it comes from a math font.
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Model")
    y = b.para(72, 100, 468, prose(2, 0))
    page.insert_text((250, y + 14), "(a + b)", fontsize=11, fontname="symb")
    page.insert_text((258, y + 28), "g - d", fontsize=11, fontname="symb")
    page.insert_text((258, y + 42), "e", fontsize=11, fontname="symb")
    page.insert_text((500, y + 28), "(1)", fontsize=10, fontname="tiro")
    b.para(72, y + 70, 468, prose(2, 1))
    data = parse_pdf(b.save(tmp_path / "eq.pdf"), tmp_path / "pkg", "eq")
    eq = [x for x in data["blocks"] if x["type"] == "equation"]
    assert eq and all("garbled_math" in x["flags"] for x in eq)
    assert data["quality"]["flagged_pages"] == [{"page": 1, "reasons": ["garbled_math"]}]


def test_a_rotated_page_reports_boxes_in_the_displayed_frame(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 160, 100), False)
    pix.set_rect(pix.irect, (200, 40, 40))
    page.insert_image(pymupdf.Rect(150, 110, 450, 300), pixmap=pix)
    b.text(72, 310, 468, "Figure 1: Layout of the sampling plots along one reach.", size=9, h=20)
    page.set_rotation(90)
    out = tmp_path / "pkg"
    data = parse_pdf(b.save(tmp_path / "rot.pdf"), out, "rot")
    assert (data["pages"][0]["width"], data["pages"][0]["height"]) == (H, W)
    check_invariants(data)
    fig = next(x for x in data["blocks"] if x["type"] == "figure")
    crop = pymupdf.Pixmap(str(out / fig["crop"]))
    assert crop.height > crop.width * 0.9                 # the picture was 300x190 upright, so it is taller than wide here


# --- scans and quality ----------------------------------------------------

def image_page(b, shade=(240, 240, 235)):
    page = b.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 306, 396), False)
    pix.set_rect(pix.irect, shade)
    page.insert_image(page.rect, pixmap=pix)
    return page


def test_an_image_only_page_is_flagged_low_text(tmp_path):
    b = Builder()
    b.new_page()
    b.heading(72, 72, "1 Introduction")
    b.para(72, 100, 468, prose(4, 0))
    image_page(b)
    b.new_page()
    b.para(72, 72, 468, prose(4, 1))
    out = tmp_path / "pkg"
    data = parse_pdf(b.save(tmp_path / "scan1.pdf"), out, "scan1")
    assert data["quality"]["flagged_pages"] == [{"page": 2, "reasons": ["low_text"]}]
    assert data["quality"]["low_quality"] is False
    page_blocks = [x for x in data["blocks"] if x["page"] == 2]
    assert len(page_blocks) == 1 and page_blocks[0]["flags"] == ["low_text"]
    assert (out / page_blocks[0]["crop"]).is_file()      # the page picture, for a better parser to read


def test_a_fully_scanned_document_is_low_quality(tmp_path):
    b = Builder()
    for _ in range(3):
        image_page(b)
    data = parse_pdf(b.save(tmp_path / "scan.pdf"), tmp_path / "pkg", "scan")
    assert [f["reasons"] for f in data["quality"]["flagged_pages"]] == [["low_text"]] * 3
    assert data["quality"]["low_quality"] is True


# --- errors ---------------------------------------------------------------

def test_malformed_bytes_raise_pdferror(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf at all, just some bytes " * 20)
    with pytest.raises(PdfError, match="not a readable PDF"):
        parse_pdf(bad, tmp_path / "pkg", "bad")


def test_a_truncated_pdf_raises_pdferror(tmp_path, paper_pdf):
    cut = tmp_path / "cut.pdf"
    cut.write_bytes(paper_pdf.read_bytes()[:200])
    with pytest.raises(PdfError):
        parse_pdf(cut, tmp_path / "pkg", "cut")


def test_empty_file_raises_pdferror(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(PdfError, match="empty"):
        parse_pdf(empty, tmp_path / "pkg", "empty")


def test_missing_file_raises_pdferror(tmp_path):
    with pytest.raises(PdfError, match="no such file"):
        parse_pdf(tmp_path / "nope.pdf", tmp_path / "pkg", "nope")


def test_encrypted_pdf_raises_pdferror(tmp_path):
    b = Builder()
    b.new_page()
    b.para(72, 72, 468, prose(3, 0))
    doc = b.doc
    path = tmp_path / "locked.pdf"
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="reader", owner_pw="owner")
    with pytest.raises(PdfError, match="password"):
        parse_pdf(path, tmp_path / "pkg", "locked")
    assert not (tmp_path / "pkg" / "blocks.json").exists()


def test_cli_reports_errors_on_one_line(tmp_path, capsys):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"nope")
    assert pdfparse.main(["pdfparse.py", str(bad), str(tmp_path / "pkg")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1


def test_cli_prints_one_summary_line(paper_pdf, tmp_path, capsys):
    assert pdfparse.main(["pdfparse.py", str(paper_pdf), str(tmp_path / "pkg"), "--id", "x1"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("x1: 3 pages") and "sections" in out and "flagged pages" in out


# --- determinism, progress, repair, size ----------------------------------

def test_same_pdf_gives_identical_blocks_json(paper_pdf, tmp_path):
    parse_pdf(paper_pdf, tmp_path / "a", "same")
    parse_pdf(paper_pdf, tmp_path / "b", "same")
    assert (tmp_path / "a" / "blocks.json").read_bytes() == (tmp_path / "b" / "blocks.json").read_bytes()


def test_progress_is_called_once_per_page(paper_pdf, tmp_path):
    calls = []
    parse_pdf(paper_pdf, tmp_path / "pkg", "p", progress=lambda done, total: calls.append((done, total)))
    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_repair_replaces_only_flagged_pages(tmp_path):
    b = Builder()
    b.new_page()
    b.heading(72, 72, "1 Introduction")
    b.para(72, 100, 468, prose(4, 0))
    image_page(b)
    b.new_page()
    b.para(72, 72, 468, prose(4, 1))
    pdf = b.save(tmp_path / "mixed.pdf")
    plain = parse_pdf(pdf, tmp_path / "plain", "m")
    asked = []

    def repair(path, pages):
        asked.append((path, pages))
        return {2: [{"type": "heading", "text": "2 Recovered scan", "bbox": [72, 72, 300, 90]},
                    {"type": "paragraph", "text": "Text read from the scan by a better parser.",
                     "bbox": [72, 100, 500, 130]}]}

    fixed = parse_pdf(pdf, tmp_path / "fixed", "m", repair=repair)
    assert asked == [(str(pdf), [2])]
    texts = lambda d, p: [x["text"] for x in d["blocks"] if x["page"] == p]
    assert texts(fixed, 1) == texts(plain, 1) and texts(fixed, 3) == texts(plain, 3)
    assert texts(fixed, 2) == ["2 Recovered scan", "Text read from the scan by a better parser."]
    assert {s["title"] for s in fixed["sections"]} == {"1 Introduction", "2 Recovered scan"}
    flagged = fixed["quality"]["flagged_pages"]
    assert flagged == [{"page": 2, "reasons": ["low_text"], "repaired": True}]
    assert all("repaired" in x["flags"] for x in fixed["blocks"] if x["page"] == 2)
    check_invariants(fixed)


def test_repair_is_not_called_when_nothing_is_flagged(paper_pdf, tmp_path):
    parse_pdf(paper_pdf, tmp_path / "pkg", "p", repair=lambda *a: pytest.fail("called"))


def test_repair_with_an_unknown_block_type_is_an_error(tmp_path):
    b = Builder()
    image_page(b)
    pdf = b.save(tmp_path / "s.pdf")
    with pytest.raises(PdfError, match="unknown block type"):
        parse_pdf(pdf, tmp_path / "pkg", "s",
                  repair=lambda path, pages: {1: [{"type": "banana", "text": "", "bbox": [0, 0, 1, 1]}]})


def test_rerunning_clears_stale_crops(tmp_path):
    out = tmp_path / "pkg"
    (out / "figures").mkdir(parents=True)
    (out / "figures" / "b999.png").write_bytes(b"stale")
    b = Builder()
    b.new_page()
    b.para(72, 72, 468, prose(2, 0))
    parse_pdf(b.save(tmp_path / "x.pdf"), out, "x")
    assert not (out / "figures" / "b999.png").exists()


@pytest.mark.slow
def test_a_250_page_document_parses_in_reasonable_time(tmp_path):
    b = Builder()
    for n in range(1, 251):
        page = b.new_page()
        b.text(72, 28, 468, "Invented Rivers Handbook", size=8)
        b.text(300, 760, 40, str(n), size=9)
        y = b.heading(72, 72, f"{n} Chapter on reach {n}")
        for k in range(3):
            y = b.para(72, y, 468, prose(4, n + k))
        if n % 25 == 0:
            draw_table(page, 72, y + 10, [["Site", "Count"], ["A", str(n)], ["B", str(n + 1)]])
    pdf = b.save(tmp_path / "big.pdf")
    calls = []
    start = time.time()
    data = parse_pdf(pdf, tmp_path / "pkg", "big", progress=lambda d, t: calls.append(d))
    seconds = time.time() - start
    print(f"\n250-page parse: {seconds:.1f}s")
    assert seconds < 180
    assert len(data["pages"]) == 250 and calls == list(range(1, 251))
    assert len([x for x in data["blocks"] if x["type"] == "heading"]) == 250
    assert len([x for x in data["blocks"] if x["type"] == "table"]) == 10
    check_invariants(data)


# ---- limits: page size, page count, crop size, pieces on a page -----------------------
def image_pdf(path, side, boxes=None):
    """One page of `side` x `side` points holding a tiny image drawn into each box (the whole page by
    default). The draw commands are written in one go: insert_image per box is quadratic."""
    doc = pymupdf.open()
    page = doc.new_page(width=side, height=side)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2, 2), False)
    pix.clear_with(100)
    page.insert_image(pymupdf.Rect(0, 0, 1, 1), pixmap=pix)
    name = "fzImg0"   # what insert_image calls the first image of a page
    ops = b"".join(b"q %f 0 0 %f %f %f cm /%s Do Q\n" % (r.width, r.height, r.x0, side - r.y1, name.encode())
                   for r in boxes or [pymupdf.Rect(0, 0, side, side)])
    doc.update_stream(page.get_contents()[0], ops)
    doc.save(path)
    doc.close()
    return path


def watch_pixmaps(monkeypatch):
    """Record the pixel count of every pixmap the parser asks for."""
    asked, real = [], pymupdf.Page.get_pixmap

    def spy(self, matrix=None, clip=None, **kw):
        asked.append(round(clip.width * matrix.a) * round(clip.height * matrix.d))
        return real(self, matrix=matrix, clip=clip, **kw)
    monkeypatch.setattr(pymupdf.Page, "get_pixmap", spy)
    return asked


def test_a_page_larger_than_the_pdf_limit_is_refused_before_anything_is_rendered(tmp_path, monkeypatch):
    asked = watch_pixmaps(monkeypatch)
    pdf = image_pdf(tmp_path / "huge.pdf", 100000)
    assert pdf.stat().st_size < 10_000
    with pytest.raises(PdfError, match=r"page 1 is 100000 x 100000 points; the limit is 14400") as e:
        parse_pdf(pdf, tmp_path / "out", "huge")
    assert "\n" not in str(e.value) and asked == []


def test_a_page_at_the_limit_is_cropped_to_a_bounded_picture(tmp_path, monkeypatch):
    asked = watch_pixmaps(monkeypatch)
    pdf = image_pdf(tmp_path / "wide.pdf", 14400)
    data = parse_pdf(pdf, tmp_path / "out", "wide")
    assert asked and max(asked) <= pdfparse.MAX_CROP_PIXELS
    assert data["blocks"] and all(b["crop"] for b in data["blocks"] if b["type"] == "figure")


def test_a_crop_that_would_be_too_big_is_skipped_and_flagged(tmp_path, monkeypatch):
    asked = watch_pixmaps(monkeypatch)
    monkeypatch.setattr(pdfparse, "CROP_PX", 20000)
    pdf = image_pdf(tmp_path / "scan.pdf", 2000)
    data = parse_pdf(pdf, tmp_path / "out", "scan")
    figures = [b for b in data["blocks"] if b["type"] == "figure"]
    assert figures and all(b["crop"] is None and "crop_too_large" in b["flags"] for b in figures)
    assert asked == [] and not list((tmp_path / "out" / "figures").glob("*.png"))


def test_a_document_with_too_many_pages_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfparse, "MAX_PAGES", 3)
    doc = pymupdf.open()
    for _ in range(4):
        doc.new_page()
    doc.save(tmp_path / "many.pdf")
    with pytest.raises(PdfError, match="has 4 pages; the limit is 3"):
        parse_pdf(tmp_path / "many.pdf", tmp_path / "out", "many")


def naive_regions(rects):
    """The merge this replaced: a full scan again after every merge."""
    rects = [[pymupdf.Rect(r), img] for r, img in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if (rects[i][0] + (-8, -8, 8, 8)).intersects(rects[j][0]):
                    rects[i] = [rects[i][0] | rects[j][0], rects[i][1] or rects[j][1]]
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return rects


def test_merging_regions_gives_the_same_regions_as_the_old_scan():
    import random
    rnd = random.Random(7)
    for trial in range(60):
        n = rnd.choice([1, 2, 5, 20, 60])
        spread = rnd.choice([60, 200, 600])
        items = []
        for _ in range(n):
            x, y = rnd.uniform(0, spread), rnd.uniform(0, spread)
            items.append([pymupdf.Rect(x, y, x + rnd.uniform(3, 40), y + rnd.uniform(3, 40)), rnd.random() < .4])
        want = [(tuple(round(v, 2) for v in r), img) for r, img in naive_regions(items)]
        got = [(tuple(round(v, 2) for v in r), img) for r, img in pdfparse.merge_regions(items)]
        assert len(got) == len(want) and all(
            gi == wi and all(abs(a - b) < .02 for a, b in zip(g, w)) for (g, gi), (w, wi) in zip(got, want)), (trial, got, want)


def test_a_chain_of_hundreds_of_images_is_not_cubic(tmp_path):
    n = 400
    isolated = [pymupdf.Rect((k % 200) * 60 + 20, (k // 200) * 60 + 20, (k % 200) * 60 + 40, (k // 200) * 60 + 40) for k in range(n)]
    chain = [pymupdf.Rect((k % 500) * 25 + 20, 8000 + (k // 500) * 25, (k % 500) * 25 + 40, 8020 + (k // 500) * 25) for k in range(n)]
    pdf = image_pdf(tmp_path / "chain.pdf", 14400, isolated + chain)
    doc = pymupdf.open(pdf)
    t = time.time()
    regions = pdfparse.graphic_regions(doc[0], [], [])
    took = time.time() - t
    assert took < 3 and len(regions) == n + 1   # every isolated image, and the chain as one region
    t = time.time()
    data = parse_pdf(pdf, tmp_path / "out", "chain")
    assert time.time() - t < 10 and data["pages"]


def test_a_page_with_too_many_pieces_skips_figure_detection_and_is_flagged(tmp_path):
    boxes = [pymupdf.Rect((k % 100) * 100 + 20, (k // 100) * 100 + 20, (k % 100) * 100 + 60, (k // 100) * 100 + 60)
             for k in range(pdfparse.MAX_REGIONS + 1)]
    pdf = image_pdf(tmp_path / "dust.pdf", 14400, boxes)
    doc = pymupdf.open(pdf)
    assert pdfparse.graphic_regions(doc[0], [], []) is None
    data = parse_pdf(pdf, tmp_path / "out", "dust")
    assert data["quality"]["flagged_pages"] == [{"page": 1, "reasons": ["too_many_graphics"]}]
    assert not [b for b in data["blocks"] if b["type"] == "figure"]


# ---- the command line the library runs in a child process -----------------------------
def test_cli_progress_prints_one_flushed_line_per_page(paper_pdf, tmp_path, capsys):
    assert pdfparse.main(["pdfparse.py", str(paper_pdf), str(tmp_path / "o"), "--id", "x", "--progress"]) == 0
    lines = capsys.readouterr().out.splitlines()
    n = json.loads((tmp_path / "o" / "blocks.json").read_text())["pages"].__len__()
    assert lines[:n] == [f"progress {i} {n}" for i in range(1, n + 1)] and len(lines) == n + 1   # then the summary line


def test_cli_prints_no_progress_without_the_flag(paper_pdf, tmp_path, capsys):
    assert pdfparse.main(["pdfparse.py", str(paper_pdf), str(tmp_path / "o")]) == 0
    assert "progress" not in capsys.readouterr().out.split("\n", 1)[0]


def test_cli_turns_any_exception_into_one_error_line(paper_pdf, tmp_path, capsys, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom\nwith a second line")
    monkeypatch.setattr(pdfparse, "parse_pdf", boom)
    assert pdfparse.main(["pdfparse.py", str(paper_pdf), str(tmp_path / "o")]) == 1
    assert capsys.readouterr().err == "error: parsing failed: RuntimeError: boom with a second line\n"


# ---- front matter of a two-column first page ----------------------------------------------
GRID = [("Alex Rivera", "Riverside Institute of Hydrology", "alex.rivera@riverside.example", 72, 105),
        ("Blake Moreno", "Northfield Polytechnic, Department of Ecology", "b.moreno@northfield.example", 318, 105),
        ("Casey Tran", "Coastal Survey Office", "casey@coastal.example", 72, 165),
        ("Drew Okafor", "Lakeside Research Centre", "https://lakeside.example/drew", 318, 165)]


def two_column_first_page(path, acronym_lead=False):
    """A title, a two-by-two grid of authors (name, institution, e-mail) across both columns, then an
    abstract and the body in two columns, as on many conference papers."""
    b = Builder()
    b.new_page()
    b.text(72, 50, 468, "Counting Mussels With Few Plots", size=18, font="hebo", h=40)
    for name, inst, mail, x, y in GRID:
        b.text(x, y, 222, name, size=12, h=20)
        b.text(x, y + 14, 222, f"{inst}\n{mail}", size=10, h=40)
    y = b.heading(72, 235, "Abstract", size=10)
    y = b.para(72, y, 222, prose(5, 0), size=9)
    y = b.heading(72, y + 6, "1 Introduction", size=10)
    y = b.para(72, y, 222, prose(6, 1), size=9)
    y = 235
    if acronym_lead:
        lead = "Reading facts from KLN."
        x = 318 + pymupdf.get_text_length(lead, fontname="hebo", fontsize=9) + 3
        b.page.insert_text((318, y + 9), lead, fontsize=9, fontname="hebo")
        b.page.insert_text((x, y + 9), "We describe how the", fontsize=9, fontname="tiro")
        b.page.insert_text((318, y + 20), "plots are read in practice and why it matters.", fontsize=9, fontname="tiro")
        b.page.insert_text((318, y + 31), "A last line of this short opening paragraph follows.", fontsize=9, fontname="tiro")
        y += 50
    for k in range(3):
        y = b.para(318, y, 222, f"RIGHT{k} " + prose(5, k + 2), size=9)
    return b.save(path)


def test_author_and_affiliation_lines_of_a_two_column_first_page_stay_front_matter(tmp_path):
    data = parse_pdf(two_column_first_page(tmp_path / "grid.pdf"), tmp_path / "pkg", "grid")
    for name, inst, mail, _, _ in GRID:
        hits = [b for b in data["blocks"] if name in b["text"] or inst in b["text"] or mail in b["text"]]
        assert hits, name
        assert all(b["type"] != "heading" and b["zone"] == "front" for b in hits), (name, [(b["type"], b["zone"]) for b in hits])
    assert [s["title"] for s in data["sections"]][:2] == ["Abstract", "1 Introduction"]
    texts = [b["text"] for b in data["blocks"]]
    assert max(i for i, t in enumerate(texts) if any(g[0] in t for g in GRID)) < texts.index(next(t for t in texts if t == "Abstract"))
    order = [t.split()[0] for t in texts if t.startswith("RIGHT")]
    assert order == ["RIGHT0", "RIGHT1", "RIGHT2"]
    assert all(b["type"] != "heading" for b in data["blocks"] if b["page"] == 1 and "@" in b["text"] + "http")


def test_a_line_with_an_email_address_or_a_link_is_never_a_heading():
    for text in ("Riverside Institute alex@riverside.example", "Lakeside Centre https://lakeside.example"):
        blk = pdfparse.Blk([pdfparse.line_of(pymupdf.Rect(72, 100, 300, 112), text)], 1)
        blk.size, blk.bold, blk.text, blk.words = 12, 1.0, text, len(text.split())
        assert pdfparse.heading_candidate(blk, 9) is None


def test_a_bold_lead_ending_in_an_acronym_is_a_run_in_heading_not_a_whole_heading(tmp_path):
    data = parse_pdf(two_column_first_page(tmp_path / "x.pdf", acronym_lead=True), tmp_path / "pkg", "x")
    titles = [s["title"] for s in data["sections"]]
    assert "Reading facts from KLN" in titles and not any("We describe" in t for t in titles)


@pytest.mark.parametrize("line", ["1. Introduction", "A. Notation", "3.2. Experimental Setup", "II. Background"])
def test_numbered_headings_still_pass_the_sentence_break_test(line):
    blk = pdfparse.Blk([pdfparse.line_of(pymupdf.Rect(72, 100, 300, 112), line)], 1)
    blk.size, blk.bold, blk.text, blk.words = 11, 1.0, line, len(line.split())
    assert pdfparse.heading_candidate(blk, 9) == "strong"


# --- roman and letter numbering --------------------------------------------

def roman_paper(path, extra=()):
    """Sections 'I.' to 'III.' with lettered subsections, in bold at body size and in italics; the
    abstract comes first. `extra` is (after_heading, text, font) lines of plain extra material."""
    b = Builder()
    b.new_page()
    b.text(72, 50, 468, "Counting Mussels With Few Plots", size=18, font="hebo", h=40)
    y = b.para(72, 120, 468, "Abstract " + prose(4, 0))
    plan = [("I. Introduction", "hebo"), ("II. Study Area", "hebo"), ("A. Sampling Design", "hebi"),
            ("B. Count Method", "hebi"), ("III. Results", "hebo"), ("A. Counts per Site", "hebi")]
    for title, font in plan:
        y = b.para(72, y, 468, prose(2, len(title)))
        b.text(72, y, 400, title, size=BODY, font=font, h=22)
        y += 18
        for after, text, f in extra:
            if after == title:
                b.text(72, y, 468, text, size=BODY, font=f, h=22)
                y += 18
    b.para(72, y, 468, prose(2, 3))
    return b.save(path)


def test_roman_sections_with_lettered_subsections_nest_letters_under_romans(tmp_path):
    data = parse_pdf(roman_paper(tmp_path / "r.pdf"), tmp_path / "pkg", "r")
    got = [(s["level"], s["title"], s["zone"]) for s in data["sections"]]
    assert got == [(1, "I. Introduction", "body"), (1, "II. Study Area", "body"), (2, "A. Sampling Design", "body"),
                   (2, "B. Count Method", "body"), (1, "III. Results", "body"), (2, "A. Counts per Site", "body")]
    assert [s["parent"] for s in data["sections"]] == [None, None, "s2", "s2", None, "s5"]


def test_a_numeral_or_letter_out_of_sequence_is_not_a_heading(tmp_path):
    extra = [("II. Study Area", "E. Unrelated Capitalised Words", "hebi"), ("III. Results", "VII. Misplaced Numeral Line", "hebo")]
    data = parse_pdf(roman_paper(tmp_path / "r.pdf", extra), tmp_path / "pkg", "r")
    titles = [s["title"] for s in data["sections"]]
    assert "E. Unrelated Capitalised Words" not in titles and "VII. Misplaced Numeral Line" not in titles
    assert len(titles) == 6


def test_sequence_kind_reads_a_bare_i_v_x_by_what_is_due():
    seq = {"roman": 0, "letter": 0}
    assert pdfparse.sequence_kind("I. Introduction", seq) == ("roman", 1)
    assert pdfparse.sequence_kind("A. First", seq) == ("sub", 2)
    assert pdfparse.sequence_kind("V. Late Numeral", seq) is None          # 5 is too far after 1
    assert pdfparse.sequence_kind("II. Next", seq) == ("roman", 1) and seq["letter"] == 0
    assert pdfparse.sequence_kind("B. Out Of Order After Reset", seq) == ("sub", 2)
    for t in ("C. Third", "D. Fourth", "E. Fifth", "F. Sixth", "G. Seventh", "H. Eighth"):
        assert pdfparse.sequence_kind(t, seq) == ("sub", 2)
    assert pdfparse.sequence_kind("I. Letter Nine", seq) == ("sub", 2)      # the next letter is due, not roman I
    assert pdfparse.sequence_kind("Hale, V. and Li", seq) is None


def test_a_numbered_subheading_under_a_title_of_the_same_weight_starts_its_own_block():
    a = pdfparse.line_of(pymupdf.Rect(72, 100, 250, 110), "III. Related Work")
    b = pdfparse.line_of(pymupdf.Rect(72, 112, 250, 122), "A. Survey Methodology")
    a.bold = b.bold = 1.0
    a.size = b.size = 9.0
    assert pdfparse.breaks(a, b, None, 72, 300)
    wrapped = pdfparse.line_of(pymupdf.Rect(72, 112, 250, 122), "and Positioning")
    wrapped.bold, wrapped.size = 1.0, 9.0
    assert not pdfparse.breaks(a, wrapped, None, 72, 300)
    words = pdfparse.line_of(pymupdf.Rect(72, 112, 250, 122), "A Survey of Methods")      # a wrapped title, not a lettered subsection
    words.bold, words.size = 1.0, 9.0
    assert not pdfparse.breaks(a, words, None, 72, 300)


# --- run-in titles --------------------------------------------------------

def runin_paper(path, items):
    """A section '1 Introduction' whose paragraphs open with a run-in title. items are
    (number, number_font, title, title_font, title_follows_period_in_body_font)."""
    b = Builder()
    b.new_page()
    b.text(72, 50, 468, "Counting Mussels With Few Plots", size=18, font="hebo", h=40)
    y = b.heading(72, 120, "Abstract")
    y = b.para(72, y, 468, prose(4, 0))
    y = b.heading(72, y + 6, "1 Introduction")
    for number, nfont, title, tfont, plain_stop in items:
        x = 72
        if number and nfont == tfont:            # one run of text, as a typesetter writes "a) Title."
            title, number = f"{number} {title}", ""
        if number:
            b.page.insert_text((x, y + 10), number, fontsize=BODY, fontname=nfont)
            x += pymupdf.get_text_length(number + " ", fontname=nfont, fontsize=BODY)
        b.page.insert_text((x, y + 10), title, fontsize=BODY, fontname=tfont)
        x += pymupdf.get_text_length(title, fontname=tfont, fontsize=BODY)
        if plain_stop:
            b.page.insert_text((x, y + 10), ".", fontsize=BODY, fontname="tiro")
            x += 3
        b.page.insert_text((x + 4, y + 10), "We describe how the plots are read", fontsize=BODY, fontname="tiro")
        y = b.para(72, y + 12, 468, "in practice and why it matters. " + prose(2, 3)) + 4
    return b.save(path)


def test_a_numbered_run_in_title_is_split_off_and_ranked_by_its_number(tmp_path):
    items = [("1.1.", "tiro", "Study area.", "hebo", False), ("1.2.", "tiro", "Sampling design", "tiit", True),
             ("Proof.", "tiit", "", "tiit", False)]
    data = parse_pdf(runin_paper(tmp_path / "r.pdf", items), tmp_path / "pkg", "r")
    got = [(s["level"], s["title"]) for s in data["sections"]]
    assert got == [(1, "Abstract"), (1, "1 Introduction"), (2, "1.1. Study area"), (2, "1.2. Sampling design")]
    assert all(not t.startswith("Proof") for _, t in got)
    para = next(b for b in data["blocks"] if b["type"] == "paragraph" and b["text"].startswith("We describe how"))
    assert "1.1." not in para["text"] and para["section"] == "s3"


def test_run_in_titles_of_one_rank_are_siblings(tmp_path):
    items = [("", "tiro", "First topic.", "hebo", False), ("", "tiro", "Second topic.", "hebo", False),
             ("", "tiro", "Third topic.", "hebo", False)]
    data = parse_pdf(runin_paper(tmp_path / "r.pdf", items), tmp_path / "pkg", "r")
    assert [(s["level"], s["title"]) for s in data["sections"]][2:] == [(2, "First topic"), (2, "Second topic"), (2, "Third topic")]


def test_a_lettered_run_in_title_that_ends_in_a_full_stop_and_a_colon_is_still_a_heading(tmp_path):
    items = [("a)", "tiit", "Test firings.:", "tiit", False), ("b)", "tiit", "Crack diagnosis.:", "tiit", False)]
    data = parse_pdf(runin_paper(tmp_path / "r.pdf", items), tmp_path / "pkg", "r")
    assert [s["title"] for s in data["sections"]][2:] == ["a) Test firings", "b) Crack diagnosis"]


@pytest.mark.parametrize("number_font", ["tiro", "hebo"])
def test_a_numbered_list_of_bold_terms_in_the_body_is_not_split_into_headings(tmp_path, number_font):
    b = Builder()
    b.new_page()
    b.text(72, 50, 468, "Counting Mussels With Few Plots", size=18, font="hebo", h=40)
    y = b.heading(72, 120, "Abstract")
    y = b.para(72, y, 468, prose(4, 0))
    y = b.heading(72, y + 6, "1 Introduction")
    y = b.para(72, y, 468, "Our contributions are the following. " + prose(1, 2))
    for i, term in enumerate(["Fixed plots:", "Repeat passes:", "Open data:"], 1):
        x = 72
        b.page.insert_text((x, y + 10), f"{i})", fontsize=BODY, fontname=number_font)
        x += pymupdf.get_text_length(f"{i}) ", fontname=number_font, fontsize=BODY)
        b.page.insert_text((x, y + 10), term, fontsize=BODY, fontname="hebo")
        x += pymupdf.get_text_length(term + " ", fontname="hebo", fontsize=BODY)
        b.page.insert_text((x, y + 10), "we describe how the plots are read", fontsize=BODY, fontname="tiro")
        y = b.para(72, y + 12, 468, "in practice and why it matters. " + prose(1, 3)) + 4
    y = b.heading(72, y + 6, "2 Methods")
    b.para(72, y, 468, prose(3, 1))
    data = parse_pdf(b.save(tmp_path / "l.pdf"), tmp_path / "pkg", "l")
    assert [s["title"] for s in data["sections"]] == ["Abstract", "1 Introduction", "2 Methods"]
    assert any(blk["text"].startswith("1) Fixed plots: we describe") for blk in data["blocks"])


def test_lettered_italic_run_in_titles_count_only_in_sequence(tmp_path):
    items = [("a)", "tiit", "Test firings.", "tiit", False), ("b)", "tiit", "Crack diagnosis.", "tiit", False),
             ("e)", "tiit", "Out of sequence.", "tiit", False)]
    data = parse_pdf(runin_paper(tmp_path / "r.pdf", items), tmp_path / "pkg", "r")
    assert [s["title"] for s in data["sections"]][2:] == ["a) Test firings", "b) Crack diagnosis"]
    assert any(b["text"].startswith("e) Out of sequence. We describe how") for b in data["blocks"])


def test_a_number_set_apart_from_a_bold_title_still_gives_a_lead():
    seg = lambda t, b=False, i=False: (t, b, i)
    assert pdfparse.numbered_lead([seg("1.1."), seg(" ", True), seg("Study", True), seg(" ", True), seg("area.", True),
                                   seg(" "), seg("Text follows")]) == "1.1. Study area."
    assert pdfparse.numbered_lead([seg("1.1."), seg(" "), seg("Study area", False, True), seg(". Text")]) == "1.1. Study area."
    assert pdfparse.numbered_lead([seg("1.1."), seg(" Plain words only")]) == ""
    assert pdfparse.numbered_lead([seg("Table"), seg(" 1.", True), seg(" caption words")]) == ""
    assert pdfparse.numbered_lead([seg("2.5", False, True), seg(" plain text")]) == ""     # an italic number alone is no title


def test_a_paragraph_line_starting_with_an_italic_dotted_number_does_not_fail_the_parse(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    y = b.para(72, 100, 468, prose(4, 0))
    page.insert_text((72, y + 10), "2.5", fontsize=10, fontname="tiit")
    page.insert_text((72 + pymupdf.get_text_length("2.5 ", fontname="tiit", fontsize=10), y + 10),
                     "is the bound used in every plot of this study.", fontsize=10, fontname="tiro")
    b.para(72, y + 30, 468, prose(3, 2))
    data = parse_pdf(b.save(tmp_path / "i.pdf"), tmp_path / "pkg", "i")
    assert any("is the bound used in every plot" in blk["text"] for blk in data["blocks"])


def test_a_name_followed_by_a_citation_comma_is_not_a_run_in_title():
    ln = pdfparse.line_of(pymupdf.Rect(72, 100, 400, 112), "Smith, Alex J., \u201cA title\u201d")
    ln.lead = "Smith, Alex J."
    blk = pdfparse.Blk([ln], 1)
    assert blk.text.startswith(ln.lead) and pdfparse.split_runin(blk) is None


# --- tables whose cells are wrapped prose ---------------------------------

PROSE_ROWS = [("Alder reach", ["Divers searched each quadrat for", "thirty minutes before the", "counts were pooled."],
               ["Counts fell with", "turbidity and were", "corrected by repeat passes."]),
              ("Birch run", ["A second visit in late", "summer confirmed the", "early counts."],
               ["Flow was low at both", "visits, so no", "correction was applied."]),
              ("Cedar bend", ["Pools were searched with", "a mask and a hand", "net for each plot."],
               ["Detection stayed high", "in every pool, with", "no repeat passes."]),
              ("Elm pool", ["Riffles at this site were", "too shallow to dive, so", "wading counts were made."],
               ["Wading counts were", "lower than dive counts", "in matched plots."])]


def prose_table(path, row_rules=True):
    """A table of three text columns whose cells wrap over three lines; the key is set once, on the first line."""
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.text(72, 110, 468, "Table 1: Survey notes at four invented sites.", size=9, h=20)
    x, y, widths, line = 72, 135, (90, 180, 180), 11
    heads = ["Site", "Method", "Outcome"]
    page.draw_line((x, y), (x + sum(widths), y), width=.8)
    for i, h in enumerate(heads):
        page.insert_text((x + sum(widths[:i]) + 3, y + 10), h, fontsize=9, fontname="hebo")
    y += 16
    page.draw_line((x, y), (x + sum(widths), y), width=.8)
    for key, method, outcome in PROSE_ROWS:
        page.insert_text((x + 3, y + 10), key, fontsize=9, fontname="helv")
        for k, (m, o) in enumerate(zip(method, outcome)):
            page.insert_text((x + widths[0] + 3, y + 10 + k * line), m, fontsize=9, fontname="helv")
            page.insert_text((x + widths[0] + widths[1] + 3, y + 10 + k * line), o, fontsize=9, fontname="helv")
        y += 3 * line + 6
        if row_rules:
            page.draw_line((x, y), (x + sum(widths), y), width=.5)
    if not row_rules:
        page.draw_line((x, y), (x + sum(widths), y), width=.8)
    b.para(72, y + 20, 468, prose(3, 1))
    return b.save(path)


@pytest.mark.parametrize("row_rules", [True, False], ids=["rule between rows", "rules at top, head and foot only"])
def test_a_row_of_wrapped_prose_cells_is_one_row_not_one_per_line(tmp_path, row_rules):
    data = parse_pdf(prose_table(tmp_path / "t.pdf", row_rules), tmp_path / "pkg", "p")
    table = next(b for b in data["blocks"] if b["type"] == "table")
    rows = [l for l in table["text"].split("\n") if l.startswith("- ")]
    assert len(rows) == len(PROSE_ROWS), rows
    for line, (key, method, outcome) in zip(rows, PROSE_ROWS):
        assert key in line and " ".join(method) in line and " ".join(outcome) in line


def test_wrapped_prose_is_told_from_one_table_row_per_line():
    prose_row = ["Glaze crawling", "Thick glaze is\napplied over a bisque\nor a once-fired body", "Shelf,\nwall\nrows"]
    assert pdfparse.wrapped_prose(prose_row)
    per_line = ["alder.py\nbirch.py\ncedar.py", "ash, frit\nslips, all\nkiln shelf wrapper", "52\n117\n28"]
    assert not pdfparse.wrapped_prose(per_line)                 # a key on every line
    numbers = ["Reeds", "12.4\n7.9\n21.3", "10\n6\n18"]
    assert not pdfparse.wrapped_prose(numbers)                  # a label for rows of numbers


def test_a_continuation_line_joins_the_row_above_but_a_number_row_does_not():
    grid = [["Dim.", "Example"], ["Cone", "256 pots from one"], ["", "member shelf reported"],
            ["Glaze", "slip fired within"], ["", "one week (K7)"]]
    assert pdfparse.join_wrapped(grid) == [["Dim.", "Example"], ["Cone", "256 pots from one member shelf reported"],
                                           ["Glaze", "slip fired within one week (K7)"]]
    same_as_above = [["Group", "n"], ["Reeds", "12"], ["", "7"], ["Gravel", "3"]]
    assert pdfparse.join_wrapped(same_as_above) == same_as_above
    new_entry = [["Dim.", "Note"], ["Cone", "per member shelf"], ["", "Capitalised start, a new row"]]
    assert pdfparse.join_wrapped(new_entry) == new_entry


def test_a_table_of_words_has_a_one_row_header_and_a_number_still_ends_it():
    words = [["Fault", "Effect"], ["Crawling", "Patchy surface"], ["Pinholing", "Rough spots in 4B zones"]]
    assert pdfparse.table_text(words).split("\n") == ["- Fault = Crawling; Effect = Patchy surface",
                                                      "- Fault = Pinholing; Effect = Rough spots in 4B zones"]
    grouped = [["Site", "Counts", ""], ["", "Spring", "Summer"], ["Alder", "12", "9"], ["Birch", "7", "6"]]
    assert pdfparse.table_text(grouped).split("\n")[0] == "- Site = Alder; Counts / Spring = 12; Counts / Summer = 9"


# --- exponents in table cells ---------------------------------------------

def exponent_table(path):
    """A ruled table whose cells hold a power of ten, a squared unit and an asterisk mark on a number."""
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.text(72, 110, 468, "Table 1: Rates at three invented sites.", size=9, h=20)
    rows = [["Site", "Rate", "Area", "Count"], ["Alder", "3.1 x 10", "72", "88"], ["Birch", "4.2 x 10", "15", "12"],
            ["Cedar", "5.0 x 10", "40", "31"]]
    sups = {(1, 1): "25", (2, 1): "-14", (3, 1): "9", (1, 2): "2", (2, 3): "*", (3, 2): "2", (3, 3): "a"}
    draw_table(page, 72, 135, rows)
    for (r, c), sup in sups.items():
        x = 72 + c * 90 + 4 + pymupdf.get_text_length(rows[r][c], fontname="helv", fontsize=9)
        page.insert_text((x, 135 + (r + 1) * 18 - 5 - 4), sup, fontsize=6, fontname="helv")
    b.para(72, 230, 468, prose(3, 1))
    return b.save(path)


def test_an_exponent_in_a_table_cell_keeps_its_caret_and_a_footnote_mark_does_not(tmp_path):
    data = parse_pdf(exponent_table(tmp_path / "e.pdf"), tmp_path / "pkg", "e")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    rows = table["text"].split("\n")
    assert rows == ["- Site = Alder; Rate = 3.1 x 10^25; Area = 72^2; Count = 88",
                    "- Site = Birch; Rate = 4.2 x 10^-14; Area = 15; Count = 12*",
                    "- Site = Cedar; Rate = 5.0 x 10^9; Area = 40^2; Count = 31a"]


def test_exponents_marks_only_digits_raised_after_a_base():
    b = Builder()
    page = b.new_page()
    page.insert_text((72, 100), "12", fontsize=9, fontname="helv")
    page.insert_text((72 + pymupdf.get_text_length("12", fontname="helv", fontsize=9), 96), "3", fontsize=6, fontname="helv")
    page.insert_text((72, 130), "12", fontsize=9, fontname="helv")
    page.insert_text((72 + pymupdf.get_text_length("12", fontname="helv", fontsize=9), 134), "3", fontsize=6, fontname="helv")   # lowered
    page.insert_text((72, 160), "12", fontsize=9, fontname="helv")
    page.insert_text((72 + pymupdf.get_text_length("12", fontname="helv", fontsize=9), 156), "a", fontsize=6, fontname="helv")  # a letter
    assert [k for k, *_ in pdfparse.exponents(page)] == ["123"]
    assert pdfparse.mark_exponents("1223 123", [("123", None, 2)]) == "1223 12^3"
    assert pdfparse.mark_exponents("10 x 105 and 105", [("105", None, 2), ("105", None, 2)]) == "10 x 10^5 and 10^5"


def test_an_exponent_is_put_on_its_own_base_and_not_on_equal_digits_inside_another_number(tmp_path):
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.text(72, 110, 468, "Table 1: Rates at three invented sites.", size=9, h=20)
    rows = [["Site", "Rate", "Count"], ["Alder", "1.05 x 10", "88"], ["Birch", "2.10 x 10", "12"], ["Cedar", "3.30 x 10", "31"]]
    draw_table(page, 72, 135, rows, col_w=110)
    for r, sup in ((1, "5"), (2, "3"), (3, "7")):
        x = 72 + 110 + 4 + pymupdf.get_text_length(rows[r][1], fontname="helv", fontsize=9)
        page.insert_text((x, 135 + (r + 1) * 18 - 5 - 4), sup, fontsize=6, fontname="helv")
    b.para(72, 230, 468, prose(3, 1))
    data = parse_pdf(b.save(tmp_path / "e.pdf"), tmp_path / "pkg", "e")
    table = next(x for x in data["blocks"] if x["type"] == "table")
    assert [r.split("; ")[1] for r in table["text"].split("\n")] == ["Rate = 1.05 x 10^5", "Rate = 2.10 x 10^3", "Rate = 3.30 x 10^7"]


def test_exponents_stays_fast_on_a_page_with_twenty_thousand_spans():
    """Digit spans of two sizes packed along one band: each one is a candidate raised piece, and a pass over
    every span of the band for each candidate would take minutes."""
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_font(fontname="helv")
    ops, x = ["BT"], 10.0
    for i in range(20000):
        ops.append(f"/helv {4 if i % 2 else 5} Tf 1 0 0 1 {x % 580 + 5:.2f} {700 - (i % 3) * .5} Tm (7) Tj")
        x += .13
    page.clean_contents()
    doc.update_stream(page.get_contents()[0], "\n".join(ops + ["ET"]).encode())
    page = pymupdf.open("pdf", doc.tobytes())[0]
    start = time.time()
    pdfparse.exponents(page)
    assert time.time() - start < 2


def half_ruled_table(path):
    """Ruled rows, but a vertical rule only after the first column: the ruled read sees two columns, the
    words line up in four."""
    b = Builder()
    page = b.new_page()
    b.heading(72, 72, "1 Results")
    b.text(72, 110, 468, "Table 1: Counts at five invented sites.", size=9, h=20)
    x, y, edges = 72, 135, (0, 90, 170, 250, 330)
    rows = [["Site", "Spring", "Summer", "Autumn"]] + [[name, f"{10 + k}", f"{20 + k}", f"{30 + k}"] for k, name in enumerate(("Alder", "Birch", "Cedar", "Elm", "Fir"))]
    for r, row in enumerate(rows):
        page.draw_line((x, y + r * 18), (x + edges[-1], y + r * 18), width=.6)
        for c, cell in enumerate(row):
            page.insert_text((x + edges[c] + 4, y + r * 18 + 13), cell, fontsize=9, fontname="helv")
    page.draw_line((x, y + len(rows) * 18), (x + edges[-1], y + len(rows) * 18), width=.6)
    for xx in (0, 90, 330):
        page.draw_line((x + xx, y), (x + xx, y + len(rows) * 18), width=.6)
    b.para(72, y + len(rows) * 18 + 20, 468, prose(3, 1))
    return b.save(path)


def test_a_ruled_read_with_fewer_columns_than_the_word_read_does_not_stop_the_re_read(tmp_path):
    data = parse_pdf(half_ruled_table(tmp_path / "h.pdf"), tmp_path / "pkg", "h")
    table = next(b for b in data["blocks"] if b["type"] == "table")
    assert table["text"].split("\n")[0] == "- Site = Alder; Spring = 10; Summer = 20; Autumn = 30"


def test_a_header_cell_wrapped_onto_a_row_with_no_key_stays_in_the_header_of_a_table_of_words():
    grid = [["Work", "Reference", "Fields"], ["", "answers", "checked"], ["Alpha", "Hand notes", "None"],
            ["Beta", "Potters", "Cone and shelf"]]
    assert pdfparse.table_text(grid).split("\n") == ["- Work = Alpha; Reference / answers = Hand notes; Fields / checked = None",
                                                     "- Work = Beta; Reference / answers = Potters; Fields / checked = Cone and shelf"]


# --- spaced-out text -------------------------------------------------------

def typeset(page, y, text, pitch, x=72, width=468, indent=0, size=12, font="tiro", hang=0, full=False):
    """Justified lines set one by one at a fixed line distance, as a word processor does; returns
    the baseline of the line after the last. hang indents every line but the first; full justifies the
    last line too."""
    words, lines = text.split(), [[]]
    for w in words:
        room = width - (indent if len(lines) == 1 else hang)
        if lines[-1] and pymupdf.get_text_length(" ".join(lines[-1] + [w]), font, size) > room:
            lines.append([])
        lines[-1].append(w)
    for i, line in enumerate(lines):
        left = x + (indent if i == 0 else hang)
        right = x + width
        gaps = len(line) - 1
        natural = sum(pymupdf.get_text_length(w, font, size) for w in line)
        space = (right - left - natural) / gaps if (full or i < len(lines) - 1) and gaps else size * .25
        for w in line:
            page.insert_text((left, y), w, fontsize=size, fontname=font)
            left += pymupdf.get_text_length(w, font, size) + space
        y += pitch
    return y


def squash(s):
    return " ".join(s.split())


@pytest.mark.parametrize("pitch", [24, 18])       # double and one-and-a-half spacing at 12 pt
def test_spaced_out_lines_are_one_paragraph(tmp_path, pitch):
    b = Builder()
    page = b.new_page()
    first, second, third, fourth = prose(4, 0), prose(4, 1), prose(3, 2), prose(3, 3)
    page.insert_text((72, 90), "1 Introduction", fontsize=14, fontname="hebo")
    y = typeset(page, 122, first, pitch, indent=18)
    y = typeset(page, y, second, pitch, indent=18)
    y = typeset(page, y + 10, third, pitch)                  # no indent: set apart by space alone
    y = typeset(page, y, "1. Count every mussel in the plot.", pitch, x=90, width=450)
    typeset(page, y, "2. Record the depth of the water.", pitch, x=90, width=450)
    page = b.new_page()
    y = typeset(page, 90, fourth, pitch, indent=18)
    page.insert_text((200, y + 8), "d = n / a", fontsize=12, fontname="symb")
    page.insert_text((510, y + 8), "(1)", fontsize=12, fontname="tiro")
    y = typeset(page, y + 8 + pitch + 8, "where the area is measured along the bed of the river and the count "
                                         "is taken over every plot that the divers could reach safely.", pitch)
    quote = "We walked the reach for three seasons and found the beds where the old maps had put them."
    y = typeset(page, y + 14, quote + " " + quote, 14, x=108, width=396)
    typeset(page, y + 14, prose(3, 4), pitch, indent=18)
    note = "Field notes are kept by the institute and can be requested from either author at any time."
    typeset(page, 740, "1 " + note + " " + note, 12, size=10)
    page = b.new_page()
    page.insert_text((72, 90), "References", fontsize=14, fontname="hebo")
    refs = ["[1] A. Author. Mussel beds of the upper river, their history and their present extent along "
            "the lower reaches. Journal of Rivers, 2019.",
            "[2] B. Author. Plots and strata for counting animals that live partly buried in gravel and "
            "sand. Riverine Methods, 2021."]
    y = typeset(page, 122, refs[0], 14)
    typeset(page, y + 10, refs[1], 14)
    data = parse_pdf(b.save(tmp_path / "spaced.pdf"), tmp_path / "pkg", "spaced")

    of = lambda kind: [squash(x["text"]) for x in data["blocks"] if x["type"] == kind]
    paragraphs = of("paragraph")
    for text in (first, second, third, fourth, prose(3, 4), quote + " " + quote):
        assert squash(text) in paragraphs
    assert sum(p.startswith("where the area") and p.endswith("safely.") for p in paragraphs) == 1
    assert of("heading") == ["1 Introduction", "References"]
    assert of("list") == ["1. Count every mussel in the plot. 2. Record the depth of the water."]
    assert any("(1)" in e for e in of("equation"))
    assert of("footnote") == [squash("1 " + note + " " + note)]
    assert of("reference") == [squash(r) for r in refs]


def test_figure_panels_above_a_caption_are_one_figure(tmp_path):
    b = Builder()
    page = b.new_page()
    boxes = [pymupdf.Rect(72, 100, 290, 220), pymupdf.Rect(320, 100, 540, 220), pymupdf.Rect(72, 260, 290, 380)]
    for i, r in enumerate(boxes):
        page.draw_rect(r)
        page.draw_line(r.bl, r.tr)
        page.insert_text(((r.x0 + r.x1) / 2 - 6, r.y1 + 16), f"({'abc'[i]})", fontsize=10, fontname="tiro")
    b.text(310, 280, 230, "Figure 1: Counts of mussels by site, by depth and by season in the three reaches.")
    b.text(72, 430, 468, prose(5, 0))
    data = parse_pdf(b.save(tmp_path / "panels.pdf"), tmp_path / "pkg", "panels")

    figure, = [x for x in data["blocks"] if x["type"] == "figure"]
    assert figure["label"] == "Figure 1"
    x0, y0, x1, y1 = figure["bbox"]
    assert x0 <= 72 and y0 <= 100 and x1 >= 540 and y1 >= 380
    assert not [x for x in data["blocks"] if x["type"] == "paragraph" and x["text"].startswith("(")]


# Each case draws after a page of ordinary double-spaced prose and says what must come out.

def texts(data, kind):
    return [squash(x["text"]) for x in data["blocks"] if x["type"] == kind]


def panel(page, x, y, letter, width=220, height=100):
    r = pymupdf.Rect(x, y, x + width, y + height)
    page.draw_rect(r)
    page.draw_line(r.bl, r.tr)
    page.insert_text(((r.x0 + r.x1) / 2 - 6, r.y1 + 14), f"({letter})", fontsize=10, fontname="tiro")


def caption(page, x, y, s):
    page.insert_text((x, y), s, fontsize=10, fontname="tiro")


def figures(data):
    return {x["label"]: x["bbox"] for x in data["blocks"] if x["type"] == "figure"}


FULL = "Counts were pooled across the three reaches before the bootstrap interval was computed here."


def tiny_hidden_text(b):
    page = b.new_page()
    for i in range(60):
        page.insert_text((72, 60 + i * 10), "tiny hidden words here " * 20, fontsize=.2)
    return lambda data: "A page of ordinary double-spaced prose" in str(data["blocks"])


def panels_of_two_columns(b):
    page = b.new_page()
    for x, k in ((72, 1), (320, 2)):
        panel(page, x, 80, "a")
        panel(page, x, 210, "b")
        caption(page, x, 370, f"Figure {k}: Counts by site and depth.")
    return lambda data: all(figures(data)[f"Figure {k}"][0] >= x - 1 and figures(data)[f"Figure {k}"][2] <= x + 221
                            and figures(data)[f"Figure {k}"][3] > 300 for k, x in ((1, 72), (2, 320)))


def panels_of_two_figures(b):
    page = b.new_page()
    panel(page, 72, 80, "a")
    caption(page, 72, 225, "Figure 1: Counts by site.")
    page.insert_text((72, 260), "3 Results", fontsize=12, fontname="hebo")
    panel(page, 72, 290, "b")
    caption(page, 72, 440, "Figure 2: Counts by depth.")
    return lambda data: figures(data)["Figure 1"][3] < 225 and figures(data)["Figure 2"][1] > 260 \
        and "3 Results" in texts(data, "heading")


def heading_between_panels(b):
    page = b.new_page()
    panel(page, 72, 80, "a")
    page.insert_text((72, 215), "4 Discussion", fontsize=12, fontname="hebo")
    typeset(page, 232, SENTENCES[0], 12, size=10)
    panel(page, 72, 270, "b")
    caption(page, 72, 415, "Figure 1: Counts.")
    return lambda data: "4 Discussion" in texts(data, "heading")


def table_between_panels(b):
    page = b.new_page()
    panel(page, 72, 80, "a")
    for i in range(5):
        page.draw_line((72, 230 + i * 16), (300, 230 + i * 16))
    for x in (72, 148, 224, 300):
        page.draw_line((x, 230), (x, 294))
    for i, row in enumerate(("Site Depth Count", "A 1.5 20", "B 2.5 30", "C 3.5 41")):
        for j, cell in enumerate(row.split()):
            caption(page, 78 + 76 * j, 242 + 16 * i, cell)
    panel(page, 72, 330, "b")
    caption(page, 72, 470, "Figure 1: Counts.")

    def check(data):
        table, = [x["bbox"] for x in data["blocks"] if x["type"] == "table"]
        return all(x["bbox"][3] <= table[1] or x["bbox"][1] >= table[3]
                   for x in data["blocks"] if x["type"] == "figure")
    return check


def headings_after_a_full_line(b):
    page = b.new_page()
    y = 90
    for head, font in (("2.1 Study Area", "tiro"), ("2.2 Field Season", "tiit"), ("Results", "tiro")):
        y = typeset(page, y, FULL, 24, full=True)
        page.insert_text((72, y), head, fontsize=12, fontname=font)
        y = typeset(page, y + 24, SENTENCES[1], 24)
    y = typeset(page, y, FULL, 24, full=True)
    page.insert_text((72, y), "Data.", fontsize=12, fontname="hebo")
    typeset(page, y, "We gathered counts from every reach in all of the seasons of the study.", 24, x=105, width=435)
    return lambda data: {"2.1 Study Area", "2.2 Field Season", "Results", "Data"} <= set(texts(data, "heading"))


def theorem_after_a_full_line(b):
    page = b.new_page()
    y = typeset(page, 90, FULL, 24, full=True)
    typeset(page, y, "Theorem 1. The mean count exists on the whole river and it is unique.", 24)
    return lambda data: any(p.startswith("Theorem 1.") for p in texts(data, "paragraph"))


def hanging_list(b):
    page = b.new_page()
    y = typeset(page, 90, "The steps of the survey are these:", 24)
    items = [f"{i}. {SENTENCES[i]} {SENTENCES[i + 1]}" for i in (1, 2, 3)]
    for item in items:
        y = typeset(page, y, item, 24, x=90, width=450, hang=14)
    typeset(page, y, prose(3), 24)
    return lambda data: texts(data, "list") == [" ".join(items)] and prose(3) in texts(data, "paragraph")


def hanging_references(b):
    page = b.new_page()
    page.insert_text((72, 90), "References", fontsize=14, fontname="hebo")
    doi = " https://doi.org/10.1000/"
    refs = [f"Author, A. (2019). {SENTENCES[0]} Journal of Rivers, 12, 1-20.{doi}abcdefgh",
            f"Builder, B. (2020). {SENTENCES[1]} Riverine Methods, 3, 44-61.{doi}qrstuvw",
            f"Carver, C. (2021). {SENTENCES[2]} Annals of Cold Water, 9, 2-9.{doi}zzzyyy",
            "Diver, D. (2022). Turbidity and detection. River Notes, 1, 1-3."]
    y = 122
    for ref in refs:
        y = typeset(page, y, ref, 24, hang=36)
    return lambda data: [r[:6] for r in texts(data, "reference")] == [r[:6] for r in refs]


def legends_without_full_stops(b):
    page = b.new_page()
    legends = ["Table 1. Mussel counts by site", "Table 2. Mussel counts by depth",
               "Figure 1. Map of the river reach", "Figure 2. Map of the lake shores"]
    for i, legend in enumerate(legends):
        page.insert_text((72, 90 + 24 * i), legend, fontsize=12, fontname="tiro")
    return lambda data: texts(data, "caption") == legends


def equation_with_few_symbols(b):
    page = b.new_page()
    y = typeset(page, 90, prose(2) + " The count is then written as", 24, indent=18)
    page.insert_text((250, y), "a = b + c x = d", fontsize=12, fontname="tiro")
    page.insert_text((520, y), "(4)", fontsize=12, fontname="tiro")
    typeset(page, y + 24, "where the constant is measured along the bed of the river in every plot.", 24)
    return lambda data: any(e.endswith("(4)") for e in texts(data, "equation"))


def decimal_at_a_page_end(b):
    page = b.new_page()
    y = typeset(page, 90, prose(4), 18, indent=18)
    typeset(page, y, "Over three seasons the pooled detector on the long reaches had a score of 0.95", 18, full=True)
    typeset(b.new_page(), 90, "BLEU points and three other scores were recorded. " + prose(3), 18)
    return lambda data: any("score of 0.95 BLEU points" in p for p in texts(data, "paragraph"))


def notes_under_tables_on_two_pages(b):
    note = ("Estimates of the pooled count for every reach and season of the survey, with the depth of each plot "
            "and the number of passes that the divers made over it. Significance: * p<0.05")
    typeset(b.new_page(), 90, note, 12, size=10)
    typeset(b.new_page(), 90, note, 12, size=10)
    return lambda data: texts(data, "paragraph").count(note) == 2


@pytest.mark.parametrize("case", [
    notes_under_tables_on_two_pages, tiny_hidden_text, panels_of_two_columns, panels_of_two_figures, heading_between_panels, table_between_panels,
    headings_after_a_full_line, theorem_after_a_full_line, hanging_list, hanging_references,
    legends_without_full_stops, equation_with_few_symbols, decimal_at_a_page_end], ids=lambda f: f.__name__)
def test_spaced_out_pages_and_panels_keep_things_apart(tmp_path, case):
    b = Builder()
    typeset(b.new_page(), 90, "A page of ordinary double-spaced prose. " + prose(12), 24, indent=18)
    check = case(b)
    assert check(parse_pdf(b.save(tmp_path / "case.pdf"), tmp_path / "pkg", "case"))


def test_what_a_reader_typed_on_the_pdf_is_not_paper_text(tmp_path):
    b = Builder()
    page = b.new_page()
    b.text(72, 60, 468, prose(4, 0))
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 80), False)
    pix.set_rect(pix.irect, (10, 90, 200))
    page.insert_image(pymupdf.Rect(72, 220, 312, 380), pixmap=pix)
    b.text(72, 390, 468, "Figure 1: A blue box.")
    page.add_highlight_annot(page.search_for("Freshwater mussels")[0])
    page.add_freetext_annot(pymupdf.Rect(72, 440, 400, 470), "TYPEDNOTE")
    page.add_freetext_annot(pymupdf.Rect(100, 250, 280, 300), "OVERFIGURE", fill_color=(1, 0, 0))
    field = pymupdf.Widget()
    field.field_type, field.field_name, field.field_value = pymupdf.PDF_WIDGET_TYPE_TEXT, "name", "FILLEDFIELD"
    field.rect = pymupdf.Rect(72, 500, 400, 520)
    page.add_widget(field)
    path = b.save(tmp_path / "typed.pdf")
    before = path.read_bytes()
    data = parse_pdf(path, tmp_path / "pkg", "typed")

    everything = " ".join(x["text"] for x in data["blocks"])
    assert not any(word in everything for word in ("TYPEDNOTE", "OVERFIGURE", "FILLEDFIELD"))
    assert squash(prose(4, 0)) in squash(everything)
    figure, = [x for x in data["blocks"] if x["type"] == "figure"]
    crop = pymupdf.Pixmap(str(tmp_path / "pkg" / figure["crop"]))
    assert crop.pixel(crop.width // 2, crop.height // 3) == (10, 90, 200)
    assert path.read_bytes() == before
