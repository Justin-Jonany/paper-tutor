"""Turn a PDF into a "paper package": blocks.json plus PNG crops of figures and tables.

    uv run python pdfparse.py paper.pdf out_dir [--id ID]

This is the fast parser: PyMuPDF on the PDF's text layer, rules only, no model.
It is wrong in known ways (displayed equations, tables without cell text,
scans), and says so in `quality`: those pages are flagged so that a second,
slower parser can re-do them (the `repair` argument of `parse_pdf`).

Zones, decided from the document's structure and generic heading words, never
from a topic:
  front       everything before the abstract or the first section heading
              (title, authors, affiliations, notices)
  body        from there on, including the abstract
  references  from a References / Bibliography heading to the next appendix
  appendix    from an Appendix / Supplementary heading, or a lettered heading
              ("A Title", "A.1 Title") once numbered sections have been seen,
              or any heading after the references; wherever it sits
"""
import bisect
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf

PARSER = {"name": "fast", "version": "2"}
SCHEMA = 1
ROW = "- "                 # table rows, same convention as ingest.py
MAX_ZOOM = 2.0             # crops are rendered at up to 144 dpi, at most CROP_PX on a side
CROP_PX = 2000
MAX_CROP_PIXELS = 4_500_000   # CROP_PX squared is 4 million; a crop asking for more is skipped, not rendered
MAX_PAGE_PT = 14400           # the PDF limit on a page side (200 inches)
MAX_PAGES = 5000
MAX_REGIONS = 2000            # images and drawing clusters on one page; beyond that figure detection is skipped
LOOSE = 1.35                  # a usual line distance above this many font sizes is spaced-out text (1.5 or double)
TYPES = ("heading", "paragraph", "list", "table", "caption", "equation", "figure",
         "reference", "footnote")


class PdfError(Exception):
    """The file cannot be parsed as a PDF; the message is one line fit to show a user."""


# --- text helpers ---------------------------------------------------------

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
             "ﬅ": "st", "ﬆ": "st", "­": "", " ": " ", " ": " ", " ": " "}
LIG_RX = re.compile("|".join(LIGATURES))


def clean(text):
    return re.sub(r"\s+", " ", LIG_RX.sub(lambda m: LIGATURES[m.group()], text)).strip()


def join_text(parts):
    """Join wrapped lines; a hyphen at a line end that splits a word is dropped."""
    out = ""
    for p in parts:
        if not out:
            out = p
        elif re.search(r"[A-Za-z]{2}-$", out) and p[:1].islower():
            out = out[:-1] + p
        else:
            out += " " + p
    return out


MATH_FONT = re.compile(r"CM(?:MI|SY|EX|BSY|MIB)|MSAM|MSBM|math|symbol|stix|rsfs|euler|eufm|eusm|wasy|"
                       r"mnsymbol|xits|lmmath", re.I)
BOLD_FONT = re.compile(r"bold|black|heavy|semibold|demi|-medi\b|cmbx|-bd\b", re.I)
ITAL_FONT = re.compile(r"italic|oblique|-it\b|cmti|cmsl|-ital", re.I)


def is_mathchar(ch):
    o = ord(ch)
    return (0x2190 <= o <= 0x22ff or 0x0391 <= o <= 0x03c9 or 0x2100 <= o <= 0x214f
            or 0x27c0 <= o <= 0x27ef or 0x2980 <= o <= 0x2aff or 0x1d400 <= o <= 0x1d7ff
            or ch in "=+<>^_~×±−·")


def is_badchar(ch):
    o = ord(ch)
    return ch == "�" or 0xe000 <= o <= 0xf8ff


# --- lines ----------------------------------------------------------------

class Line:
    __slots__ = ("x0", "y0", "x1", "y1", "text", "size", "bold", "ital", "math", "bad", "n", "b", "lead", "ilead",
                 "base")

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2


RUNIN_NUMBER = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){1,3}\.?|[A-Z](?:\.\d{1,2}){1,3}\.?|\d{1,2}\)|[a-z]\))$")


def numbered_lead(segs):
    """'1.1. Title.' from a line set as a section number, a bold or italic title, then plain text.
    The number may be in the body font, so the styled lead does not start the line, or in the
    title's style. segs are the line's (text, bold, italic) spans. Returns '' when the line has
    another shape."""
    k = next((i for i, sg in enumerate(segs) if sg[0].strip()), None)
    if k is None:
        return ""
    tok, _, tail = segs[k][0].strip().partition(" ")
    if not RUNIN_NUMBER.match(tok):
        return ""
    if tail:                                     # number and title in one run of text
        segs = segs[:k] + [(tok,) + segs[k][1:], (" " + tail,) + segs[k][1:]] + segs[k + 1:]
    title, style, j = "", "b" if segs[k][1] else "i" if segs[k][2] else None, k + 1
    while j < len(segs):
        t, bold, ital = segs[j]
        if t.strip():
            now = "b" if bold else "i" if ital else None
            if now is None or style not in (None, now):
                break
            style = now
        title += t
        j += 1
    rest = "".join(sg[0] for sg in segs[j:]).lstrip()
    if style is None or not rest:
        return ""
    title = title.strip()
    if not title:                                # a styled number alone, then body text
        return ""
    if title[-1] not in ".:" and rest[0] in ".:":
        title += rest[0]                         # the full stop after the title is set in the body font
    return clean(segs[k][0].strip() + " " + title)


def upright(page):
    """The page rectangle in the frame the text, drawing and image queries use: the page before
    its /Rotate is applied. Output coordinates are turned into the displayed frame at the end."""
    return page.rect * page.derotation_matrix


def read_lines(page):
    """(text lines of a page, number of characters in rotated text, characters of text running
    up and running down the page). Rotated text is dropped: a margin stamp is noise, and a whole
    sideways page is turned upright by sideways_turn or else flagged by process_page."""
    d = page.get_text("dict", flags=pymupdf.TEXT_MEDIABOX_CLIP)
    out, rotated = [], 0
    vertical = {"up": 0, "down": 0}
    for bi, blk in enumerate(d["blocks"]):
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            if abs(ln["dir"][0]) < 0.9:
                k = sum(len(sp["text"].strip()) for sp in ln["spans"])
                rotated += k
                if ln["dir"][1] <= -0.9:
                    vertical["up"] += k
                elif ln["dir"][1] >= 0.9:
                    vertical["down"] += k
                continue
            sizes, bold, ital, math_n, bad, n = Counter(), 0, 0, 0, 0, 0
            parts, lead, leading, ilead, ileading = [], [], True, [], True
            segs = []
            for sp in ln["spans"]:
                t = sp["text"]
                segs.append((t, bool(sp["flags"] & 16 or BOLD_FONT.search(sp["font"])),
                             bool(sp["flags"] & 2 or ITAL_FONT.search(sp["font"]))))
                parts.append(t)
                if not t.strip():
                    if leading:                  # a space set as its own span still belongs to the lead
                        lead.append(t)
                    if ileading:
                        ilead.append(t)
                    continue
                k = len(t.replace(" ", ""))
                n += k
                sizes[round(sp["size"], 1)] += k
                font = sp["font"]
                if sp["flags"] & 16 or BOLD_FONT.search(font):
                    bold += k
                    if leading:
                        lead.append(t)
                else:
                    leading = False
                if sp["flags"] & 2 or ITAL_FONT.search(font):
                    if ileading:
                        ilead.append(t)
                else:
                    ileading = False
                if sp["flags"] & 2 or ITAL_FONT.search(font):
                    ital += k
                if MATH_FONT.search(font):
                    math_n += k
                else:
                    math_n += sum(is_mathchar(c) for c in t)
                bad += sum(is_badchar(c) for c in t)
            text = clean("".join(parts))
            if not text or not n:
                continue
            ln_ = Line()
            ln_.x0, ln_.y0, ln_.x1, ln_.y1 = ln["bbox"]
            ln_.text, ln_.n, ln_.b = text, n, bi
            ln_.size = sizes.most_common(1)[0][0]
            # the baseline of the main text: superscripts and tall symbols move a line's box, not this
            ln_.base = next((sp["origin"][1] for sp in ln["spans"]
                             if sp["text"].strip() and round(sp["size"], 1) == ln_.size), ln["bbox"][3])
            ln_.bold, ln_.ital, ln_.math = bold / n, ital / n, min(1.0, math_n / n)
            ln_.bad = bad
            ln_.lead = clean("".join(lead)) if not leading else ""   # a bold start followed by plain text
            ln_.ilead = clean("".join(ilead)) if not ileading else ""
            if not ln_.lead and NUMBERING.match(ln_.ilead):
                ln_.lead = ln_.ilead                                 # an italic numbered run-in heading
            if not ln_.lead:
                ln_.lead = numbered_lead(segs)
            out.append(ln_)
    return out, rotated, vertical


def sideways_turn(lines, vertical):
    """Clockwise degrees (90 or 270) that make a page's text run left to right, or 0 for an
    ordinary page. A page is sideways when most of its text runs one way up or down the page; the
    amount keeps a few rotated axis labels from turning a page of upright text."""
    total = sum(l.n for l in lines) + vertical["up"] + vertical["down"]
    for way, turn in (("up", 90), ("down", 270)):
        if vertical[way] >= 200 and vertical[way] > .5 * total:
            return turn
    return 0


def turned_page(doc, number, turn):
    """(scratch document, its page, matrix) for a page drawn turned clockwise by `turn` degrees, so
    that sideways text runs left to right and every query that works on upright pages (words,
    tables, drawings, images) works on it. The matrix takes the page's own unrotated frame, the one
    all its text and drawing queries use, to the turned page; its inverse maps boxes back."""
    page = doc[number]
    area = upright(page)
    source, pno = doc, number
    if page.rotation:                               # show_pdf_page clips a /Rotate page to its displayed shape
        source = pymupdf.open()
        source.insert_pdf(doc, from_page=number, to_page=number)
        source[0].set_rotation(0)
        pno = 0
    w, h = area.width, area.height
    matrix = pymupdf.Matrix(0, 1, -1, 0, h, 0) if turn == 90 else pymupdf.Matrix(0, -1, 1, 0, 0, w)
    scratch = pymupdf.open()
    turned = scratch.new_page(width=h, height=w)
    turned.show_pdf_page(turned.rect, source, pno, rotate=(360 - turn) % 360, clip=area)
    return scratch, turned, matrix


def repeated_margins(pages_lines, heights):
    """Indices of running headers, footers and page numbers: lines in the top or
    bottom margin whose text (digits ignored) recurs on several pages."""
    keys = Counter()
    for lines, h in zip(pages_lines, heights):
        keys.update({margin_key(l) for l in lines if in_margin(l, h)})
    need = max(2, math.ceil(0.2 * len(pages_lines)))
    drop = []
    for lines, h in zip(pages_lines, heights):
        drop.append({i for i, l in enumerate(lines) if in_margin(l, h)
                     and (keys[margin_key(l)] >= need or re.fullmatch(r"[\divxlc]{1,5}|page \d+", l.text, re.I))})
    return drop


def in_margin(line, h):
    return line.y1 < 0.085 * h or line.y0 > 0.915 * h


def margin_key(line):
    return re.sub(r"\d+", "#", line.text.lower())


# --- blocks ---------------------------------------------------------------

class Blk:
    """A run of lines that read as one unit, plus what the page analysis learns about it."""

    def __init__(self, lines, page):
        self.lines, self.page = lines, page
        self.x0 = min(l.x0 for l in lines)
        self.y0 = min(l.y0 for l in lines)
        self.x1 = max(l.x1 for l in lines)
        self.y1 = max(l.y1 for l in lines)
        self.step = 0       # the page's usual line distance in points when it is spaced out, else 0
        n = sum(l.n for l in lines)
        by_size = Counter()
        for l in lines:
            by_size[l.size] += l.n
        self.size = max(by_size.items(), key=lambda t: (t[1], t[0]))[0]
        self.bold = sum(l.bold * l.n for l in lines) / n
        self.ital = sum(l.ital * l.n for l in lines) / n
        self.math = sum(l.math * l.n for l in lines) / n
        self.text = join_text([l.text for l in lines])
        self.type = "paragraph"
        self.hc = None          # "strong" / "weak": looks like a heading; the document pass decides
        self.level = None       # forced heading level (repair blocks)
        self.label = None
        self.key = None
        self.cap_key = None     # key of the caption block (on table/figure blocks)
        self.crop = None        # page rectangle to render, for figure/table blocks
        self.flags = []
        self.words = len(self.text.split())
        self.cap_taken = False
        self.marker = None
        self.kind, self.depth = None, 0   # section numbering, for headings
        self.rest = None        # on a run-in title: the paragraph it was cut from, whose text it can be put back into
        self.zone = self.section = None

    @property
    def nlines(self):
        return len(self.lines)

    @property
    def w(self):
        return self.x1 - self.x0

    @property
    def rect(self):
        return pymupdf.Rect(self.x0, self.y0, self.x1, self.y1)


def same_column(a, b):
    return min(a.x1, b.x1) > max(a.x0, b.x0)


def usual_spacing(lines, body):
    """(usual line distance of the body text in font sizes, the share of line pairs that have it,
    the number of pairs); (0, 0, 0) with no two body lines under each other."""
    steps = Counter()
    for a, b in zip(lines, lines[1:]):
        d = (b.base - a.base) / body
        if abs(a.size - body) <= .6 and abs(b.size - body) <= .6 and same_column(a, b) and .8 < d < 3:
            steps[round(d * 20)] += 1
    n = sum(steps.values())
    if not n:
        return 0, 0, 0
    near = lambda k: steps[k - 1] + steps[k] + steps[k + 1]
    best = max(sorted(steps), key=lambda k: (near(k), steps[k]))
    return best / 20, near(best) / n, n


def clear_spacing(lines, body):
    """The page's own line distance in font sizes when it has plenty of lines that agree, else 0."""
    ratio, share, n = usual_spacing(lines, body)
    return ratio if n >= 12 and share >= .6 else 0


def page_step(lines, body, doc_ratio, wider):
    """The line distance, in points, that a gap on this page is judged against, or 0 for a page set
    solid, where the extractor's own blocks and the gap between the boxes already do. A page goes
    by the document's spacing unless its own lines are wider apart: plenty of them, or a few that
    agree with the clearly spaced pages of the same document (wider)."""
    ratio, share, n = usual_spacing(lines, body)
    agrees = share >= .6 and n >= 3 and any(abs(ratio - w) <= .1 for w in wider)
    ratio = max(doc_ratio, ratio if agrees or n >= 12 and share >= .6 else 0)
    return ratio * body if ratio > LOOSE else 0


def spaced_apart(a, b, limit):
    """Is b too far under a to be the next line of the same paragraph of spaced-out text?"""
    if abs(a.size - b.size) > 1.2 or (a.bold >= .8 and b.bold < .3) or (b.bold >= .8 and a.bold < .3):
        return True
    if a.b == b.b and b.y0 - a.y1 <= 0.4 * max(a.size, b.size):
        return False                # the extractor's own block: a title in large type is spaced for its size
    return not same_column(a, b) or not 0 < b.base - a.base <= limit


def spaced_runs(lines, step):
    """Lines of spaced-out text cut wherever the distance is more than the text around it uses. The
    distance to the line before or after counts when it is the tighter one, so that a passage set
    closer than the page (a quotation, a footnote, a reference) keeps its own measure."""
    runs = [[lines[0]]]
    for i in range(1, len(lines)):
        a, b = lines[i - 1], lines[i]
        near = []
        if len(runs[-1]) > 1:
            near.append(a.base - runs[-1][-2].base)
        if i + 1 < len(lines) and same_column(b, lines[i + 1]) and abs(b.size - lines[i + 1].size) <= .6:
            near.append(lines[i + 1].base - b.base)
        # only a clearly closer setting: a tall symbol moves one baseline by a little
        limit = min([d for d in near if .8 * b.size < d < .85 * step], default=step)
        if spaced_apart(a, b, limit + .25 * b.size):
            runs.append([])
        runs[-1].append(b)
    return runs


def sentence_ended(text):
    """Ends a sentence, a footnote number after the stop allowed for; "0.95" does not."""
    return bool(re.search(r"(?:[.?!:]|[^\d\s][.?!]\d{1,3})$", text))


def opens_unit(b, right, width):
    """A line that, after a finished sentence, starts something of its own however full that
    sentence's line is: a run-in title, a theorem or proof, a plain numbered or usual heading."""
    if b.lead.endswith((".", ":")) or STATEMENT.match(b.text):
        return True
    if b.x1 >= right - .2 * width or b.text.endswith((".", ",", ";")):
        return False
    return bool(NUMBERING.match(b.text) and NUMBER_DELIMITED.match(b.text) or GENERIC_HEADING.match(heading_title(b.text)))


def spaced_break(a, b, left, right):
    """What else ends a unit in spaced-out text, where lines that the extractor kept apart are put
    together and so nothing may be left to its blocks."""
    width, size = right - left, b.size
    if a.x1 < left + .6 * width and not a.text.endswith("-"):
        return True                 # far too short to be a line that runs on
    if a.x1 < right - .2 * width and a.text.endswith((".", "?", "!", ":")) and b.text[:1].isupper():
        return True
    if (BULLET.match(b.text) or ENUM.match(b.text)) and (a.text.endswith((".", ":", ";")) or a.x1 < right - 2 * size):
        return True
    shown = [l.math >= .45 or l.math >= .2 and bool(EQNUM.search(l.text)) for l in (a, b)]
    if shown[0] != shown[1] and (a if shown[0] else b).x0 > left + 2 * size:
        return True                 # a displayed equation
    if b.x0 - left > 45 and a.x0 - left < 6:
        return True                 # set well inside the margin: centred material
    if sentence_ended(a.text) and opens_unit(b, right, width):
        return True
    c, before = CAPTION.match(b.text), CAPTION.match(a.text)
    return bool(c and c.group("d") and (a.text.endswith((".", ":")) or before and before.group("d")))


def breaks(a, b, c, left, right, spaced=False, first=None):
    """Does a new unit start at line b? (a is the line before, c the one after, or None;
    first is the line the unit so far began with)"""
    size = max(a.size, b.size)
    if abs(a.size - b.size) > 1.2:
        return True
    if (a.bold >= .8 and b.bold < .3) or (b.bold >= .8 and a.bold < .3):
        return True
    if spaced:
        if spaced_break(a, b, left, right):
            return True
    elif b.y0 - a.y1 > 0.4 * size:
        return True
    if a.bold >= .8 and b.bold >= .8 and a.x1 < right - 6 and NUMBERING.match(b.text) and NUMBER_DELIMITED.match(b.text):
        return True                 # a numbered subheading set right under a section title in the same weight
    if spaced and (BULLET.match(first.text) or ENUM.match(first.text)):
        if a.x0 > first.x0 + 6:
            return abs(b.x0 - a.x0) > 2      # hanging lines share an edge; leaving it ends the item
        if a is first and b.x0 > first.x0 + 6:
            return False
    indent = b.x0 - left
    centred = abs(a.cx - b.cx) < 3
    if 6 <= indent <= 45 and not centred and (a.x1 < right - 6 or (c is not None and c.x0 < b.x0 - 5)):
        return True
    return False


def join_row(a, b):
    """One line from two pieces on the same row (a section number and its title, say)."""
    out = Line()
    out.x0, out.y0, out.x1, out.y1 = min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)
    out.text, out.n, out.b = join_text([a.text, b.text]), a.n + b.n, a.b
    out.size = a.size if a.n >= b.n else b.size
    out.bold, out.ital, out.math = [(x * a.n + y * b.n) / out.n for x, y in
                                    ((a.bold, b.bold), (a.ital, b.ital), (a.math, b.math))]
    out.bad = a.bad + b.bad
    out.base = a.base if a.n >= b.n else b.base
    if re.fullmatch(r"\d+(?:\.\d+)*\.?", a.text) and (b.lead or b.ilead):
        out.lead = a.text + " " + (b.lead or b.ilead)      # a section number beside an italic or bold run-in title
    else:
        out.lead = a.text if a.bold >= .9 and b.bold < .5 else a.lead
    out.ilead = ""
    return out


def join_rows(lines):
    """Pieces of one row become one line."""
    row = [lines[0]]
    for l in lines[1:]:
        p = row[-1]
        if l.x0 >= p.x0 and min(p.y1, l.y1) - max(p.y0, l.y0) > .6 * min(p.y1 - p.y0, l.y1 - l.y0):
            row[-1] = join_row(p, l)
        else:
            row.append(l)
    return row


def make_blocks(lines, page, step=0):
    """The page's lines as blocks. The extractor's blocks are the starting point; in spaced-out text
    (step > 0) it makes every line a block of its own, so there they are ignored and the runs
    come from the distances between the lines."""
    groups = {}
    for l in lines:
        groups.setdefault(l.b, []).append(l)
    if step and lines:
        # two pieces of one row can come as two blocks; side by side columns are far apart
        rows = [lines[0]]
        for l in lines[1:]:
            p = rows[-1]
            if abs(l.base - p.base) < 1 and 0 <= l.x0 - p.x1 < l.size:
                rows[-1] = join_row(p, l)
            else:
                rows.append(l)
        runs = spaced_runs(join_rows(rows), step)
    else:
        runs = [join_rows(g) for g in groups.values()]
    blocks = []
    for g in runs:
        left, right = min(l.x0 for l in g), max(l.x1 for l in g)
        run = [g[0]]
        for i in range(1, len(g)):
            nxt = g[i + 1] if i + 1 < len(g) else None
            if breaks(g[i - 1], g[i], nxt, left, right, bool(step), run[0]):
                blocks.append(Blk(run, page))
                run = []
            run.append(g[i])
        blocks.append(Blk(run, page))
    for b in blocks:
        b.step = step
    return blocks


# --- recognising block kinds ----------------------------------------------

CAPTION = re.compile(r"^(Figure|Fig\.?|Table|Tab\.?|Algorithm|Listing)\s*"
                     r"(S?\d+[A-Za-z]?|[IVXLC]+|[A-Z]\.\d+|[A-Z]\d+)\b\s*(?P<d>[:.|—–-])?", re.I)
EQNUM = re.compile(r"\(\s*\d+(?:\.\d+)?[a-z]?\s*\)\s*$")
FOOTNOTE = re.compile(r"^(?:[*†‡§¶‖]|\d{1,2})\s*[A-Z(]")
BULLET = re.compile(r"^(?:[•◦▪●·‣⁃*\-–—])\s+")
ENUM = re.compile(r"^\(?(\d{1,2}|[a-z]|[ivx]{1,4})[.)]\s+\S")
REF_START = re.compile(r"^(?:\[[^\]]{1,12}\]|\d{1,3}\.)\s*\S")

STATEMENT = re.compile(r"^(?:(?:theorem|lemma|proposition|corollary|definition)\s+\d|proof\.)", re.I)
NUMBER_DELIMITED = re.compile(r"^(?:\d|[A-Z]\.|[IVX]{1,5}\.)")      # a letter or numeral counts as a number only with its full stop: "A Better Kiln" is words
NUMBERING = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2}){0,3})\.?|([A-Z](?:\.\d{1,2}){0,3})\.?|([IVX]{1,5})\.)\s+(?=[A-Z0-9])")
APPENDIX_WORD = re.compile(r"^(?:appendix|appendices|supplement(?:ary|al)?\b|supporting information|online supplement)", re.I)
REFERENCES_WORD = re.compile(r"^(?:references?(?: and notes| cited| list)?|bibliography|works cited|literature cited)$", re.I)
GENERIC_HEADING = re.compile(
    r"^(?:abstract|summary|introduction|background|related (?:work|literature)s?|preliminar(?:y|ies)|"
    r"methods?|methodology|materials and methods|approach|experiments?|experimental (?:setup|results|design)|"
    r"results?|results and discussion|discussion|analysis|evaluation|limitations?|conclusions?|"
    r"conclusions? and future work|future work|acknowledg(?:e)?ments?|ethics statement|broader impacts?|"
    r"data availability(?: statement)?|author contributions?|funding|competing interests?|"
    r"references?|bibliography|appendix\b.*|appendices|supplement(?:ary|al)?\b.*)$", re.I)


def heading_title(text):
    """Heading text without its number: 'A.1 Proofs' -> 'Proofs'."""
    m = NUMBERING.match(text)
    t = text[m.end():] if m else text
    t = re.sub(r"^(?:appendix\s+[A-Z0-9]+\s*[:.—–-]?\s*)", "", t, flags=re.I) or t
    return t.strip(" .:")


def numbering_of(text):
    """(kind, depth) of a leading section number: kind 'num', 'letter' or 'roman'; or (None, 0)."""
    m = NUMBERING.match(text)
    if m:
        if m.group(1):
            return "num", m.group(1).count(".") + 1
        if m.group(2):
            return "letter", m.group(2).count(".") + 1
        return "roman", 1
    m = re.match(r"^appendix\s+([A-Z]|\d+|[IVX]+)\b", text, re.I)
    if m:
        return "letter", 1
    return None, 0


ITEM_NUMBER = re.compile(r"^(?:(\d{1,2})|([a-z]))\)\s")
ROMAN_VALUE = re.compile(r"^(X{0,3})(IX|IV|V?I{0,3})$")
ROMAN_TOKEN = re.compile(r"^([IVX]{1,5}|[A-Z])\.\s+(?=[A-Z0-9])")


def roman_value(tok):
    """1 to 39 for a roman numeral, else None."""
    m = ROMAN_VALUE.match(tok)
    if not m or not tok:
        return None
    tens, ones = m.groups()
    return 10 * len(tens) + {"": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9}[ones]


def sequence_kind(text, seq):
    """(kind, depth) of a heading that starts 'II.' or 'B.' when it fits the numbering seen so far
    (seq: last roman value and last letter, advanced here), else None. A bare 'I.', 'V.' or 'X.'
    is a roman numeral when the next roman is due and a letter when the next letter is due. A
    letter under a roman section is a subsection ('sub'), not an appendix. The first numeral may
    be the 2nd or 3rd, and one or two may be skipped, because the parser can miss a heading."""
    m = ROMAN_TOKEN.match(text)
    if not m:
        return None
    tok = m.group(1)
    r = roman_value(tok)
    letter = ord(tok) - 64 if len(tok) == 1 else 0
    if letter and seq["roman"] and seq["letter"] and letter == seq["letter"] + 1:
        seq["letter"] = letter
        return "sub", 2
    if r and (seq["roman"] < r <= seq["roman"] + 3 if seq["roman"] else r <= 3):
        seq["roman"], seq["letter"] = r, 0
        return "roman", 1
    if letter and seq["roman"] and seq["letter"] < letter <= seq["letter"] + (2 if seq["letter"] else 3):
        seq["letter"] = letter
        return "sub", 2
    return None


def caption_of(b):
    """Return (kind, number) when the block is a figure/table caption, else None.
    A body sentence that merely starts with 'Figure 2 shows' has no delimiter and no label style."""
    m = CAPTION.match(b.text)
    if not m:
        return None
    if not (m.group("d") or b.lines[0].bold >= .5):
        return None
    word = m.group(1).lower()
    kind = "Figure" if word.startswith("fig") else "Table" if word.startswith("tab") else word.capitalize()
    return kind, m.group(2).upper() if m.group(2).isalpha() else m.group(2)


def is_equation(b, body, col_w):
    if b.nlines > 8 or b.words > 40:
        return False
    long_words = len(re.findall(r"[A-Za-z]{4,}", b.text))
    if b.math >= .45 and (long_words <= 4 or b.w < .8 * col_w):
        return True
    return bool(EQNUM.search(b.text)) and b.math >= .2 and long_words <= 3


def equation_garbled(b):
    """Displayed math the text layer cannot reproduce: stacked pieces (fractions, limits),
    big operators, private-use glyphs, or mostly one-character fragments."""
    toks = b.text.split()
    singles = sum(len(t) == 1 for t in toks)
    return (b.nlines >= 3 or any(l.bad for l in b.lines) or bool(re.search(r"[∑∏∫√]", b.text))
            or (len(toks) >= 6 and singles / len(toks) > .6))


def split_list(b):
    """Items of a list block, or None when it is not a list."""
    items, cur = [], []
    for l in b.lines:
        if BULLET.match(l.text) or ENUM.match(l.text):
            if cur:
                items.append(cur)
            cur = [l.text]
        elif cur:
            cur.append(l.text)
        else:
            return None
    if cur:
        items.append(cur)
    # A dash bullet becomes a round one: lines starting with "- " are table rows everywhere else.
    return [re.sub(r"^[-\u2013\u2014]\s+", "\u2022 ", join_text(i)) for i in items] if len(items) >= 2 else None


PROOF_WORD = re.compile(r"^(?:theorem|lemma|proposition|corollary|definition|proof|remark|example|claim|"
                        r"assumption|conjecture|fact|observation|note|case|step)\b", re.I)


def split_runin(b):
    """A paragraph that opens with a bold lead-in ('Title. text...') is a heading plus a paragraph:
    the paragraph keeps the rest of the text and the new heading block is returned."""
    lead = b.lines[0].lead
    if not (4 <= len(lead) <= 100 and lead[-1] in ".:" and len(lead.split()) <= 12 and b.text.startswith(lead)):
        return None
    rest = b.text[len(lead):].strip()
    if rest[:1] in tuple(",;)]"):
        return None                    # not the start of a sentence: a name followed by a citation's punctuation
    number = lead.split(" ", 1)[0]
    if RUNIN_NUMBER.match(number):
        if number.endswith(")") and lead[-1] == ":" and lead[-2:-1] != ".":
            return None                # "1) Term: text" is an item of a list in the body; a run-in title ends in a full stop (maybe then a colon)
        title = lead[len(number):].strip()          # "1.1. Title." and "a) Title.": the number sets the rank
        if not rest or not title[:1].isupper():
            return None
    elif not rest or PROOF_WORD.match(lead) or not lead[0].isupper() and not lead[0].isdigit() and lead[0] != "(":
        return None
    first = b.lines[0]
    h = Blk([line_of(pymupdf.Rect(b.x0, first.y0, b.x1, first.y1), lead)], b.page)
    h.type, h.text, h.size, h.hc, h.words = "paragraph", lead.rstrip(".:"), b.size, "runin", len(lead.split())
    h.x0, h.x1 = b.x0, first.x1          # not the indent: a block that starts at the same height sorts by x0, and the paragraph must come second
    h.key = f"{h.page}:{id(h)}"
    h.rest, h.lead_text = b, lead
    b.text, b.words = rest, len(rest.split())
    return h


CONTACT = re.compile(r"\S+@\S+\.\w+|https?://")
SENTENCE_BREAK = re.compile(r"[A-Za-z0-9)][.?!] [A-Z]")   # "... from the KLN. We": a capital or digit before the stop counts too


def heading_candidate(b, body):
    """'strong' for numbered or generic section names, 'weak' for a short isolated bold/large line."""
    if b.nlines > 3 or b.words > 16 or len(b.text) > 160:
        return None
    t = b.text
    if CONTACT.search(t):
        return None            # an e-mail address or a link: an author or affiliation line
    if t[-1] in ",;" or not (t[0].isupper() or t[0].isdigit()) or SENTENCE_BREAK.search(NUMBERING.sub("", t)):
        return None            # a sentence break inside the line: a bold lead-in, not a heading
    kind, _ = numbering_of(t)
    styled = b.size >= body + 0.8 or b.bold >= .8 or (kind is not None and b.ital >= .8)
    name = heading_title(t)
    if kind and styled and not t.endswith(".") or (kind == "num" and b.bold >= .5 and b.words <= 12):
        return "strong"
    if GENERIC_HEADING.match(name) and (styled or b.words <= 4):
        return "strong"
    caps = [w for w in re.findall(r"[A-Za-z]{4,}", name)]
    titled = bool(caps) and sum(w[0].isupper() for w in caps) >= .6 * len(caps)
    if kind and b.nlines == 1 and b.words <= 10 and titled and not t.endswith("."):
        return "strong"        # numbered and set in small caps or plain type
    if b.words < 2 or t.endswith("-") or ("," in t and b.words > 6):
        return None            # a lone label, a wrapped line or a bold sentence is not a heading
    if b.nlines == 1 and b.words <= 8 and len(re.sub(r"[^A-Za-z]", "", name)) >= 8 and name.isupper() \
            and not t.endswith((".", ":")):
        return "weak"
    if styled and b.words <= 12 and not t.endswith((".", ":")) and b.size >= body - 0.5:
        return "weak"
    return None


# --- tables ---------------------------------------------------------------

def is_number(text):
    return bool(re.match(r"^[\\$\s{}+\-−±~≈<>]*\d", text))


NUMERIC_CELL = re.compile(r"^[\s$\\{}+\-\u2212\u00b1~\u2248<>(\[]*\d[\d\s.,%/()\[\]*\u2020\u2021\u00b1+\-\u2212^]*$")   # a number, not "4B" or "3 models"


class GroupRow(list):
    """A one-cell row that names the group (a side label) of the rows after it; an empty label ends the group."""


def cell_text(text):
    """A cell's text as it may sit in a row: ' = ' and '; ' are what a row splits on, so a header such
    as 'B = 1' is written 'B=1' and a cell 'a; b' as 'a, b'. Otherwise the number in a key would
    be read as a value of the row."""
    return clean(clean(text).replace(" = ", "=").replace("; ", ", "))


def table_text(grid):
    """Rows as '- Col = value; Col = value', grouped header cells joined with ' / '
    (the convention of ingest.py)."""
    grid = [GroupRow([cell_text(r[0])]) if isinstance(r, GroupRow) else [cell_text(c or "") for c in r] for r in grid]
    grid = [r for r in grid if isinstance(r, GroupRow) or any(r)]
    if grid and isinstance(grid[0], GroupRow):       # nothing above it to head
        grid[0] = list(grid[0])
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    grid = [r if isinstance(r, GroupRow) else r + [""] * (width - len(r)) for r in grid]
    n_head = 1
    # A table of words only has no number to say where the data starts: its header is the first row,
    # and a row with no key (first cell) after it, the wrapped end of a header cell.
    words_only = len(grid) >= 3 and not any(NUMERIC_CELL.match(c) for r in grid[1:] if not isinstance(r, GroupRow) for c in r[1:])
    while (n_head < min(4, len(grid) - 1) and not isinstance(grid[n_head], GroupRow)
           and not any(is_number(c) for c in grid[n_head][1:]) and not (words_only and grid[n_head][0])):
        n_head += 1
    if n_head >= len(grid):
        n_head = 1
    heads = []
    for r in range(n_head):
        row = list(grid[r])
        if r < n_head - 1:                       # a group header spans the columns to its right
            for c in range(2, width):
                if not row[c] and row[c - 1]:
                    row[c] = row[c - 1]
        grid[r] = row
    for c in range(width):
        parts = []
        for r in range(n_head):
            if grid[r][c] and grid[r][c] not in parts:
                parts.append(grid[r][c])
        heads.append(" / ".join(parts))
    lines, group = [], ""
    for row in grid[n_head:]:
        if isinstance(row, GroupRow):
            group = row[0]
            continue
        filled = [(h, v) for h, v in zip(heads, row) if v]
        if not filled:
            continue
        if len({v for _, v in filled}) == 1:     # a lone value is a group label such as "Trained"
            group = filled[0][1]
            continue
        pairs = "; ".join(f"{h} = {v}" if h else v for h, v in filled)
        lines.append(f"{ROW}[{group}] {pairs}" if group else f"{ROW}{pairs}")
    return "\n".join(lines)


EXPONENT = re.compile(r"^[+\-−]?\d{1,3}$")
EXPONENT_PIECE = re.compile(r"^[+\-\u2212]?\d{0,3}$")      # a sign may be a span of its own


def exponents(page):
    """(base's last token + exponent, box, length of that token) for each run of digits set smaller
    and raised right after a base that ends in a letter, digit or closing bracket: the '25' of 10^25.
    The finder and the word reader glue it to the base ('1025'), so a table cell would read as another
    number. The whole last token comes along because it tells which of several equal digits the exponent
    is: a single character would also match inside another number in the cell ('1.05'). Marks
    set as a superscript (daggers, letters) are not digits and stay as they are. Spans are matched
    across lines: the reader may put a raised run on a line of its own."""
    spans = [sp for blk in page.get_text("dict", flags=pymupdf.TEXT_MEDIABOX_CLIP)["blocks"] if blk["type"] == 0
             for ln in blk["lines"] for sp in ln["spans"] if sp["text"].strip()]
    # Every lookup is by x within the few 4-point bands a base can sit in, so the work grows with the
    # spans that are really close, not with all the spans of a band.
    bands = {}
    for seq, sp in enumerate(spans):
        bands.setdefault(int(sp["origin"][1] // 4), []).append((seq, sp))
    by_end = {k: sorted(v, key=lambda t: t[1]["bbox"][2]) for k, v in bands.items()}
    by_start = {k: sorted(v, key=lambda t: t[1]["bbox"][0]) for k, v in bands.items()}
    ends = {k: [t[1]["bbox"][2] for t in v] for k, v in by_end.items()}
    starts = {k: [t[1]["bbox"][0] for t in v] for k, v in by_start.items()}
    widest = max((sp["size"] for sp in spans), default=0) * .3
    LOOK = 64                                       # spans looked at per band: more stacked on one spot is not text

    def raised_on(sp, base, edge):
        return (sp["size"] <= .85 * base["size"] and base["origin"][1] - sp["origin"][1] >= .15 * base["size"]
                and -1 <= sp["bbox"][0] - edge < .3 * base["size"]
                and sp["bbox"][3] > base["bbox"][1] and sp["bbox"][1] < base["bbox"][3])

    def base_of(sp, y):
        """The span the piece sp is raised on: the one whose end is nearest to its start."""
        best = None
        for k in range(y, y + 6):
            if k not in by_end:
                continue
            left = sp["bbox"][0]
            at = bisect.bisect_right(ends[k], left + 1)
            for seq, b in reversed(by_end[k][max(0, at - LOOK):at]):
                if left - b["bbox"][2] >= widest:
                    break
                if b is not sp and raised_on(sp, b, b["bbox"][2]):
                    key = (left - b["bbox"][2], k, seq)
                    if best is None or key < best[0]:
                        best = key, b
        return best[1] if best else None

    def next_piece(run, y, base, edge):
        """The first span (by start) that is a raised digit piece on base, right after edge and not in the run."""
        best = None
        for k in range(y, y + 6):
            if k not in by_start:
                continue
            at = bisect.bisect_left(starts[k], edge - 1)
            for seq, n in by_start[k][at:at + LOOK]:
                if n["bbox"][0] - edge >= .3 * base["size"]:
                    break
                if (best is None or (n["bbox"][0], k, seq) < best[0]) and raised_on(n, base, edge) \
                        and EXPONENT_PIECE.match(n["text"].strip()) and not any(n is r for r in run):
                    best = (n["bbox"][0], k, seq), n
                    break
        return best[1] if best else None

    out, used = [], set()
    for sp in sorted((sp for sp in spans if EXPONENT_PIECE.match(sp["text"].strip())), key=lambda sp: sp["bbox"][0]):
        if id(sp) in used:
            continue
        y = int(sp["origin"][1] // 4)
        base = base_of(sp, y)
        if base is None:
            continue
        run, edge = [sp], sp["bbox"][2]
        while len(run) < 4:                         # a longer run cannot be an exponent (sign and three digits)
            nxt = next_piece(run, y, base, edge)
            if nxt is None:
                break
            run.append(nxt)
            edge = nxt["bbox"][2]
        text = "".join(r["text"] for r in run).strip()
        token = (base["text"].split() or [""])[-1]
        tail = token[-1:]
        if EXPONENT.match(text) and (tail.isalnum() or tail in ")]"):
            used.update(id(r) for r in run)
            box = pymupdf.Rect(run[0]["bbox"])
            for r in run:
                box |= pymupdf.Rect(r["bbox"])
            out.append((token + text, box, len(token)))
    return out


def mark_exponents(text, sups):
    """text with '^' after the base of each exponent of sups (from exponents()) that it holds. A key
    counts only as a whole number, not inside another one ('1.05' for the key '105'). Each is looked
    for from the start: a marked one no longer matches, so a repeated key marks the next place."""
    for key, _, cut in sups:
        m = re.search(r"(?<![\w.])" + re.escape(key) + r"(?!\w|\.\d)", text)
        if m:
            text = text[:m.start() + cut] + "^" + text[m.start() + cut:]
    return text


def marked_cell(text, box, sups):
    """A finder cell's text (the cell's box) with the exponents that sit inside the cell marked."""
    inside = [s for s in sups if box.contains(pymupdf.Point((s[1].x0 + s[1].x1) / 2, (s[1].y0 + s[1].y1) / 2))]
    return mark_exponents(text, inside) if inside else text


def marked_grid(tb, grid, sups):
    """The finder's grid with the exponents of its cells marked."""
    if not sups:
        return grid
    out = []
    for row, cells in zip(grid, [r.cells for r in tb.rows] + [[]] * len(grid)):
        out.append([marked_cell(t, pymupdf.Rect(c), sups) if t and c else t for t, c in zip(row, list(cells) + [None] * len(row))])
    return out


def marked_words(words, sups):
    """Word tuples of page.get_text('words') with the exponents inside each word marked."""
    if not sups:
        return words
    return [w[:4] + (marked_cell(w[4], pymupdf.Rect(w[:4]), sups),) + w[5:] for w in words]


def whole_words(page, rect, sups=()):
    """The words that touch rect, whole. A clip keeps only the characters inside it, so a word that
    starts a little left of a table's first column would lose its first letters."""
    wide = rect + (-60, 0, 60, 0)
    words = [w for w in page.get_text("words", clip=wide) if w[2] > rect.x0 + .5 and w[0] < rect.x1 - .5]
    return marked_words(words, sups)


def side_labels(page, rect):
    """Rotated text lines in rect as (text, box): a label written sideways beside the rows it names."""
    out = []
    for blk in page.get_text("dict", clip=rect, flags=pymupdf.TEXT_MEDIABOX_CLIP)["blocks"]:
        for ln in blk.get("lines", []) if blk["type"] == 0 else []:
            text = clean(" ".join(sp["text"] for sp in ln["spans"]))
            if abs(ln["dir"][0]) < 0.9 and text:
                out.append((text, pymupdf.Rect(ln["bbox"])))
    return out


def physical_rows(page, cells, rect, turned, least=2, sups=(), keyed_above=False):
    """A table row the finder returned tall, cut into the rows it is typeset as: the words are
    grouped into lines by their vertical position across all the columns, so a label that spans
    several rows can neither join them nor be counted as one of them. cells are the column
    x-ranges, turned the rotated labels of the table. A line with text in one column only is
    a label (when it is the first column) or the wrapped end of a cell. Returns None unless
    at least `least` lines hold text in two or more columns, i.e. unless the row really is several rows.
    keyed_above says the table row just above this one is a plain data row with a first cell, which is
    then the first row of a group whose label is set on its first row."""
    words = [w for w in whole_words(page, rect, sups)
             if rect.y0 <= (w[1] + w[3]) / 2 <= rect.y1
             and not any(t.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)) for _, t in turned)]
    columns = [i for i, c in enumerate(cells) if c]
    if not words or not columns:
        return None
    tol = .3 * sorted(w[3] - w[1] for w in words)[len(words) // 2]      # words of one line differ by far less
    bands = []                                       # [centre, {column: [(x, word)]}]
    for w in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        cy, cx = (w[1] + w[3]) / 2, (w[0] + w[2]) / 2
        col = next((i for i in columns if cells[i][0] <= cx <= cells[i][1]), None)
        if col is None:                              # in a gutter: the nearest column
            col = min(columns, key=lambda i: min(abs(cx - cells[i][0]), abs(cx - cells[i][1])))
        if not bands or cy - bands[-1][0] > tol:
            bands.append([cy, {}])
        bands[-1][1].setdefault(col, []).append((w[0], w[4]))
    lines = [(cy, {c: " ".join(t for _, t in sorted(ws)) for c, ws in cols.items()}) for cy, cols in bands]
    data = [i for i, (_, cols) in enumerate(lines) if len(cols) >= 2]
    if len(data) < least:
        return None
    first = min(c for _, cols in lines for c in cols)
    # a first column filled in only some of the rows, beside a column filled in all of them,
    # holds side labels written once for several rows
    sparse = (len(data) > 2 and sum(first in lines[i][1] for i in data) <= len(data) / 2
              and all(len(lines[i][1]) >= 2 for i in data))
    rows, labels = [], []                            # data rows; (centre, text, 'above' or None) of each label
    inline = []                                      # (index of the data row, label) of a label set on a data line
    gap = sorted(lines[b][0] - lines[a][0] for a, b in zip(data, data[1:]) if b == a + 1)
    pitch = gap[len(gap) // 2] if gap else None
    is_data = set(data)
    before_of, last = [], None                       # the nearest data line above and below each line, found once
    for i in range(len(lines)):
        before_of.append(last)
        if i in is_data:
            last = i
    after_of, nxt = [None] * len(lines), None
    for i in range(len(lines) - 1, -1, -1):
        after_of[i] = nxt
        if i in is_data:
            nxt = i
    for i, (cy, cols) in enumerate(lines):
        before, after = before_of[i], after_of[i]
        if i in is_data:
            if sparse and first in cols:
                labels.append((cy, cols.pop(first), None))
                inline.append((len(rows), labels[-1]))
            rows.append((cy, cols))
        elif len(cols) == 1 and first in cols and before is not None and after is not None:
            on_grid = pitch is None or lines[after][0] - lines[before][0] >= 1.5 * pitch
            labels.append((cy, cols[first], "above" if on_grid else None))
        elif len(cols) == 1 and first in cols and before is None:
            labels.append((cy, cols[first], "above"))
        elif rows:                                   # the wrapped end of a cell of the row above
            c, text = next(iter(cols.items()))
            rows[-1][1][c] = f"{rows[-1][1].get(c, '')} {text}".strip()
    labels += [((b.y0 + b.y1) / 2, t, None) for t, b in turned if rect.y0 <= (b.y0 + b.y1) / 2 <= rect.y1]
    sides = [l for l in labels if l[2] is None]       # centred on the rows they name
    tops = [l for l in labels if l[2] == "above"]     # on a line of their own above their rows
    width = len(cells)
    # Labels written on a data line are either at the top of their group's rows or centred on them.
    # They are top-aligned when the first one is on the cut's first row (no row of its group above it),
    # when the row above the cut is itself labelled in the first column (the same plain form: the label
    # on the group's first row), or when the rows above the first label are more than half a group (a
    # centred label has about as many rows above as below). Each then holds from its row down to the
    # next label, and the rows before the first one belong to the group of the row above the cut.
    # Otherwise the rows are named by the nearest label.
    top_aligned = bool(inline) and len(inline) == len(sides) and (
        inline[0][0] == 0 or keyed_above
        or (len(inline) >= 2 and 2 * inline[0][0] > inline[1][0] - inline[0][0] + 2))
    out, current = [], None
    for n, (cy, cols) in enumerate(rows):
        label = ""
        if top_aligned:
            label = next((l[1] for r, l in reversed(inline) if r <= n), "")
        elif sides:
            label = min(sides, key=lambda l: abs(l[0] - cy))[1]
        elif any(l[0] <= cy for l in tops):
            label = max((l for l in tops if l[0] <= cy), key=lambda l: l[0])[1]
        if label != current and (label or current is not None):
            out.append(GroupRow([label]))
        current = label
        out.append([cols.get(i, "") for i in range(width)])
    return out


def wrapped_prose(row):
    """Does a grid row hold one table row whose cells are sentences wrapped over several lines, rather
    than one table row per text line? Two signs together: the first column (the row's key) is set on
    at most half the lines the other cells take, and the lines after a cell's first line often start
    in lower case with two or more words ('persistent or short-term memory to'), which the first
    lines of separate rows, labels and numbers do not."""
    rest = [ln.strip() for c in row[1:] for ln in (c or "").split("\n")[1:] if ln.strip()]
    cont = [ln for ln in rest if ln[0].islower() and len(ln.split()) >= 2]
    key = len([ln for ln in (row[0] or "").split("\n") if ln.strip()])
    deepest = max(len([ln for ln in (c or "").split("\n") if ln.strip()]) for c in row)
    return key * 2 <= deepest and len(cont) >= 2 and len(cont) >= .5 * len(rest)


def tall_rows(page, tb, grid, sups=()):
    """For each row of the finder's grid whose cells hold several lines, the rows it is typeset as
    (see physical_rows). When the table has side labels, a tall row of a single line plus a
    label is cut too: a label line above a lone row is not the first line of a wrapped cell."""
    tall = [n for n, row in enumerate(grid) if n < len(tb.rows) and any("\n" in (c or "") for c in row)
            and not wrapped_prose(row)]
    if not tall:
        return {}
    width = max(len(r) for r in grid)
    spare = [None] * width                           # a column's x-range, from any row that has the cell
    for r in tb.rows:
        for i, c in enumerate(r.cells[:width]):
            if c and spare[i] is None:
                spare[i] = (c[0], c[2])
    turned = side_labels(page, pymupdf.Rect(tb.bbox))

    def cut(n, least):
        r = tb.rows[n]
        cells = [(c[0], c[2]) if c else spare[i] for i, c in enumerate(r.cells[:width])]
        above = grid[n - 1] if n and n - 1 not in tall else None
        keyed = bool(above and (above[0] or "").strip() and any(is_number(c or "") for c in above[1:]))
        return physical_rows(page, cells, pymupdf.Rect(r.bbox), turned, least, sups, keyed)

    found = {n: cut(n, 2) for n in tall}
    if any(isinstance(x, GroupRow) for rows in found.values() if rows for x in rows):
        for n in tall:
            if not found[n]:
                again = cut(n, 1)
                found[n] = again if again and any(isinstance(x, GroupRow) for x in again) else None
    found = {n: rows for n, rows in found.items() if rows}
    # A group label set on the first row of its group, when the finder put that row in a row of its own
    # above the cut: the cut's rows before its first label belong to the same group, so that row becomes
    # the start of the group and its label is no longer a key.
    for n, rows in list(found.items()):
        row = grid[n - 1] if n and n - 1 not in found else None
        if (row and not isinstance(rows[0], GroupRow) and any(isinstance(x, GroupRow) for x in rows)
                and (row[0] or "").strip() and any(is_number(c or "") for c in row[1:])):
            found[n - 1] = [GroupRow([row[0].strip()]), [""] + list(row[1:])]
    return found


def join_wrapped(grid):
    """A row with no first cell whose other cells are plain words continuing the cells above (they start
    in lower case, or the cell above ends mid-sentence) is the wrapped end of that row, not a row of
    its own: the key of a prose row is set once, on its first line. Rows with a number are left alone,
    since a blank first cell there means 'same as above'."""
    out = []
    for n, row in enumerate(grid):
        prev = out[-1] if out else None
        cells = [(i, (c or "").strip()) for i, c in enumerate(row) if (c or "").strip()]
        if (n and prev is not None and not isinstance(row, GroupRow) and not isinstance(prev, GroupRow)
                and cells and not (row[0] or "").strip() and (prev[0] or "").strip() and len(prev) == len(row)
                and not any(is_number(c) or c[0].isdigit() for _, c in cells)
                and all((c[0].islower() and (len(c.split()) >= 2 or (prev[i] or "").rstrip()[-1:] in ",;-"))
                        or (prev[i] or "").rstrip()[-1:] in ",;-" for i, c in cells)):
            out[-1] = [clean(f"{a or ''} {b or ''}") for a, b in zip(prev, row)]
            continue
        out.append(row)
    return out


def expand_rows(grid, geometry=None):
    """A table with no rule between its rows comes out as one tall row whose cells hold one line
    per row. Cut such a row by the geometry of its text lines (geometry maps a row index to
    its cut rows); without it, split the row when every multi-line cell has the same number of
    lines, otherwise the lines are one wrapped cell."""
    out = []
    for n, row in enumerate(grid):
        cut = geometry.get(n) if geometry else None
        if cut:
            out += cut
            continue
        parts = [(c or "").split("\n") for c in row]
        sizes = [len(p) for p in parts if any(x.strip() for x in p)]
        k = max(sizes, default=1)
        if k > 1 and len(sizes) >= 2 and set(sizes) == {k} and not wrapped_prose(row):
            out += [[p[i] if len(p) == k else "" for p in parts] for i in range(k)]
        else:
            out.append([" ".join(p) for p in parts])
    return join_wrapped(out)


def mend_cuts(page, tb, grid, sups=()):
    """The finder reads a cell's text by character, so a column edge it puts through a word (the
    '98' and '.2' of a number set in two runs, a long header over two columns) cuts the word between two cells.
    A row with such a word is read again: every word goes whole to the cell that holds its centre."""
    box = pymupdf.Rect(tb.bbox)
    words = None
    out = list(grid)
    for n, row in enumerate(tb.rows):
        cells = [(i, c) for i, c in enumerate(row.cells) if c is not None]
        if n >= len(grid) or len(cells) < 2:
            continue
        rect = pymupdf.Rect(row.bbox)
        if words is None:
            words = whole_words(page, box, sups)
        mine = [w for w in words if rect.y0 <= (w[1] + w[3]) / 2 <= rect.y1]
        lo, hi = min(c[0] for _, c in cells), max(c[2] for _, c in cells)
        cut = any(sum(w[0] < c[2] - .5 and w[2] > c[0] + .5 for _, c in cells) >= 2 or w[0] < lo - .5 or w[2] > hi + .5
                  for w in mine)
        if not cut:
            continue
        turned = [t for _, t in side_labels(page, rect)]        # a label written sideways is not a cell's text
        by_cell = {}
        for w in sorted(mine, key=lambda w: (w[1] + w[3]) / 2):
            cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
            if any(t.contains(pymupdf.Point(cx, cy)) for t in turned):
                continue
            i = min(cells, key=lambda ic: max(ic[1][0] - cx, cx - ic[1][2], 0))[0]
            by_cell.setdefault(i, []).append(w)
        fixed = list(out[n])
        for i, _ in cells:
            lines, last = [], None
            for w in sorted(by_cell.get(i, []), key=lambda w: ((w[1] + w[3]) / 2, w[0])):
                cy = (w[1] + w[3]) / 2
                if last is None or cy - last > .5 * (w[3] - w[1]):
                    lines.append([])
                lines[-1].append(w)
                last = cy
            fixed[i] = "\n".join(" ".join(x[4] for x in sorted(ln, key=lambda x: x[0])) for ln in lines)
        out[n] = fixed
    return out


def header_rows_above(page, tb, lines, body, sups=()):
    """Header text sitting above the first ruling line is not part of the grid the finder returns.
    Collect the lines right above the table that line up with its columns, as rows of cells."""
    row = max(tb.rows, key=lambda r: sum(c is not None for c in r.cells))
    if any(c is None for c in row.cells):
        return [], None
    cols = [(c[0], c[2]) for c in row.cells]
    inside = [l for l in lines if tb.bbox[1] <= l.cy <= tb.bbox[3] and tb.bbox[0] - 2 <= l.cx <= tb.bbox[2] + 2]
    if not inside:
        return [], None
    size = sorted(l.size for l in inside)[len(inside) // 2]
    caption_groups = {l.b for l in lines if CAPTION.match(l.text)}
    top, taken = tb.bbox[1], []
    while len(taken) < 4:
        near = [l for l in lines if l.b not in caption_groups and l not in taken and l.y1 <= top + 1
                and top - l.y1 <= 1.5 * size and abs(l.size - size) <= 1.2
                and l.x0 >= tb.bbox[0] - 4 and l.x1 <= tb.bbox[2] + 4]
        if not near:
            break
        y = max(l.y1 for l in near)
        level = [l for l in near if abs(l.y1 - y) < 0.5 * size]
        taken += level
        top = min(l.y0 for l in level)
    if not taken:
        return [], None
    rows, y_rows = [], []
    for ln in sorted(taken, key=lambda l: l.y0):
        if y_rows and abs(ln.cy - y_rows[-1]) < 0.5 * size:
            continue
        y_rows.append(ln.cy)
    for cy in y_rows:
        cells = [[] for _ in cols]
        straddle = total = 0
        for x0, y0, x1, y1, w, *_ in marked_words(page.get_text("words", clip=pymupdf.Rect(0, cy - size / 2, upright(page).width, cy + size / 2)), sups):
            if x0 < tb.bbox[0] - 4 or x1 > tb.bbox[2] + 4:
                continue
            total += 1
            hit = [i for i, (a, b) in enumerate(cols) if x0 < b - 1 and x1 > a + 1]
            straddle += len(hit) > 1
            if hit:
                cells[hit[0]].append(w)
        if total >= 8 and straddle > .4 * total:     # long text crossing column edges: a paragraph, not a header
            return [], None
        rows.append([" ".join(c) for c in cells])
    rect = pymupdf.Rect(tb.bbox) | pymupdf.Rect(min(l.x0 for l in taken), top, max(l.x1 for l in taken), tb.bbox[1])
    return rows, rect


def rule_regions(drawings, lines, body):
    """Boxes around runs of long horizontal rules (top, header and bottom rule of a booktabs table).
    Rules are joined while they share their left and right ends and no caption or paragraph line
    sits between them."""
    rules = sorted((d["rect"].y0, d["rect"].x0, d["rect"].x1) for d in drawings
                   if d["rect"].height < 1.5 and d["rect"].width >= 80)
    groups = []
    for y, x0, x1 in rules:
        g = groups[-1] if groups else None
        if g and min(x1, g["x1"]) - max(x0, g["x0"]) >= .8 * min(x1 - x0, g["x1"] - g["x0"]) and not any(
                g["y1"] < l.cy < y and (CAPTION.match(l.text) or (l.size >= body - .5 and len(l.text.split()) >= 12))
                for l in lines):
            g["x0"], g["x1"], g["y1"], g["n"] = min(g["x0"], x0), max(g["x1"], x1), y, g["n"] + 1
        else:
            groups.append({"x0": x0, "x1": x1, "y0": y, "y1": y, "n": 1})
    return [pymupdf.Rect(g["x0"], g["y0"], g["x1"], g["y1"]) for g in groups if g["n"] >= 2 and g["y1"] - g["y0"] > 20]


def best_table(page, clip, strategy):
    """The fullest table the finder sees in clip, as (finder table, grid), or None."""
    try:
        found = page.find_tables(clip=clip, strategy=strategy).tables
    except (RuntimeError, ValueError):
        return None
    best = None
    for tb in found:
        grid = tb.extract()
        cells = [c for r in grid for c in r]
        filled = sum(bool(c and c.strip()) for c in cells) / len(cells) if cells else 0
        if tb.row_count >= 2 and tb.col_count >= 2 and filled >= .15 and (best is None or len(cells) > best[2]):
            best = (tb, grid, len(cells))
    return best[:2] if best else None


def find_tables(page, lines, drawings, body):
    """(rect, text, lost) per table. Ruled grids come from the ruling lines; a table drawn with
    horizontal rules only (booktabs style) is re-read by word alignment inside its rules. Looking
    costs about a tenth of a second a page, so pages with no table caption and few rules are skipped."""
    if len(drawings) < 6 and not any(re.match(r"table\b", l.text, re.I) for l in lines):
        return []
    try:
        found = page.find_tables().tables
    except (RuntimeError, ValueError):
        return []
    picked = []                                  # (finder table, grid) per table
    sups = exponents(page)
    for tb in found:
        grid = marked_grid(tb, tb.extract(), sups)
        cells = [c for r in grid for c in r]
        if tb.row_count >= 2 and tb.col_count >= 2 and cells:
            picked.append((tb, grid))
    for reg in rule_regions(drawings, lines, body):
        covered = [p for p in picked if inter_share(pymupdf.Rect(p[0].bbox), reg + (-3, -3, 3, 3)) > .5]
        if any(p[0].col_count >= 3 for p in covered):
            continue
        again = best_table(page, reg + (-2, -2, 2, 2), "text")
        # The ruled read already has the table when it finds about as many rows as the text read finds
        # row starts (a filled first cell) and no fewer columns; the text read would then cut each wrapped
        # cell into line rows.
        starts = sum(bool(r[0] and r[0].strip()) for r in again[1]) if again else 0
        if again and covered and max(p[0].row_count for p in covered) >= max(4, .8 * starts) \
                and max(p[0].col_count for p in covered) >= again[0].col_count:
            continue
        if again:
            again = (again[0], marked_grid(again[0], again[1], sups))
            picked = [p for p in picked if p not in covered] + [again]
    out = []
    for tb, grid in picked:
        cells = [c for r in grid for c in r]
        filled = sum(bool(c and c.strip()) for c in cells) / len(cells)
        grid = mend_cuts(page, tb, grid, sups)
        head, rect = header_rows_above(page, tb, lines, body, sups)
        out.append((rect or pymupdf.Rect(tb.bbox), table_text(head + expand_rows(grid, tall_rows(page, tb, grid, sups))), filled < .15))
    return out


# --- figures --------------------------------------------------------------

def graphic_regions(page, drawings, tables, min_img=18):
    """Rectangles of images and of clusters of vector drawings, each marked image-based or not;
    None for a page with more than MAX_REGIONS of them (a page of tiny pieces, not worth the time)."""
    rects = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & upright(page)
        if r.width >= min_img and r.height >= min_img:
            rects.append([r, True])
    if drawings:
        for r in page.cluster_drawings(drawings=drawings):
            r = pymupdf.Rect(r) & upright(page)
            if r.is_empty or (r.width < 6 and r.height < 6) or min(r.width, r.height) < 2.5:
                continue
            if any(inter_share(r, t) > .5 for t in tables):
                continue
            rects.append([r, False])
    if len(rects) > MAX_REGIONS:
        return None
    return merge_regions(rects)


def merge_regions(items, gap=8):
    """Touching pieces (closer than `gap` points) of one figure become one region, repeated until
    no two regions touch, since a merged region is larger and can now touch another. Each round
    is a sweep over x with union-find, so the cost is not cubic in the number of pieces."""
    items = [([r.x0, r.y0, r.x1, r.y1], img) for r, img in items]
    while True:
        n = len(items)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        active = []
        for i in sorted(range(n), key=lambda i: items[i][0][0]):
            x0, y0, x1, y1 = items[i][0]
            active = [j for j in active if items[j][0][2] + gap > x0]
            for j in active:
                b = items[j][0]
                if y0 - gap < b[3] and b[1] < y1 + gap:
                    parent[find(j)] = find(i)
            active.append(i)
        groups = {}
        for i in range(n):                       # in index order, so regions keep their first piece's place
            groups.setdefault(find(i), []).append(i)
        if len(groups) == n:
            return [[pymupdf.Rect(*box), img] for box, img in items]
        items = [([min(items[i][0][0] for i in g), min(items[i][0][1] for i in g),
                   max(items[i][0][2] for i in g), max(items[i][0][3] for i in g)],
                  any(items[i][1] for i in g)) for g in groups.values()]


PANEL_LABEL = re.compile(r"^\(([a-h])\)(?:\s|$)")


def caption_below(rect, blocks):
    """The nearest figure caption under rect, or None."""
    below = [b for b in blocks if b.type == "caption" and (b.label or "").startswith("Figure") and b.y0 >= rect.y1
             and min(b.x1, rect.x1) > max(b.x0, rect.x0)]
    return min(below, key=lambda b: b.y0).key if below else None


def join_panels(regions, lines, blocks, body, tables):
    """One region for the panels of a figure: two or more regions with "(a)", "(b)" ... right
    under them, the letters rising in reading order. Returns (regions, {index of a joined region:
    its panels}). Panels under different captions stay apart, as do panels that would enclose a
    table, a heading or running text."""
    found = []
    for i, (rect, _) in enumerate(regions):
        for l in lines:                   # lines: the labels of side by side panels may share a block
            m = PANEL_LABEL.match(l.text)
            if m and len(l.text.split()) <= 12 and rect.x0 <= l.cx <= rect.x1 and -4 <= l.y0 - rect.y1 < 3 * body:
                found.append((round(l.y0 / body), rect.x0, m.group(1), i, pymupdf.Rect(l.x0, l.y0, l.x1, l.y1)))
                break
    owner = {t[3]: caption_below(regions[t[3]][0], blocks) for t in found}
    if len(set(owner.values()) - {None}) == 1:    # the caption may sit beside one panel and under another
        owner = dict.fromkeys(owner, next(filter(None, owner.values())))
    groups = []
    for panel in sorted(found, key=lambda t: (owner[t[3]] or "",) + t[:2]):
        if groups and panel[2] > groups[-1][-1][2] and owner[panel[3]] == owner[groups[-1][-1][3]]:
            groups[-1].append(panel)
        else:
            groups.append([panel])
    joined, gone = {}, set()
    for group in groups:
        if len(group) < 2:
            continue
        whole = pymupdf.Rect(regions[group[0][3]][0])
        for *_, i, label in group:
            whole |= regions[i][0]
            whole |= label
        if any(whole.intersects(t) for t in tables) or any(
                b.type != "caption" and not PANEL_LABEL.match(b.text) and whole.intersects(b.rect)
                and b.size >= body - .4       # smaller type is the figure's own lettering
                and (b.words > 8 and b.math < .5 or heading_candidate(b, body) == "strong") for b in blocks):
            continue
        first = min(t[3] for t in group)
        joined[first] = [regions[t[3]][0] for t in group]
        gone.update(t[3] for t in group if t[3] != first)
        regions[first] = [whole, any(regions[t[3]][1] for t in group)]
    keep = [i for i in range(len(regions)) if i not in gone]
    return [regions[i] for i in keep], {keep.index(i): panels for i, panels in joined.items()}


def inter_share(a, b):
    i = a & b
    return 0 if i.is_empty or a.get_area() == 0 else i.get_area() / a.get_area()


# --- one page -------------------------------------------------------------

def gutter_of(blocks):
    """x of the gutter between two text columns, or None. The gutter is the x near the middle
    that the least text crosses; the page is two-column when little crosses it and both
    sides hold text."""
    solid = [b for b in blocks if b.nlines >= 2 or b.w > 120]
    if len(solid) < 4:
        return None
    x0, x1 = min(b.x0 for b in solid), max(b.x1 for b in solid)
    total = sum(b.y1 - b.y0 for b in solid)
    best = None
    for k in range(int((x1 - x0) * .35), int((x1 - x0) * .65) + 1, 2):
        x = x0 + k
        crossing = sum(b.y1 - b.y0 for b in solid if b.x0 < x - 1 and b.x1 > x + 1)
        if best is None or crossing < best[0]:
            best = (crossing, x)
    crossing, x = best
    left = sum(b.y1 - b.y0 for b in solid if b.x1 <= x + 1)
    right = sum(b.y1 - b.y0 for b in solid if b.x0 >= x - 1)
    return x if crossing <= .25 * total and left >= .25 * total and right >= .25 * total else None


def order_blocks(blocks, body=None, first_page=False):
    """Reading order: top to bottom; on a two-column page, whatever crosses the gutter
    (a full-width heading, a wide figure) separates stretches in which the left column is
    read before the right one. On the first page everything above the first body text of
    either column is read row by row first: the author and affiliation grid of the front matter
    spans both columns, and a column-wise reading would put its right-hand cells after the whole
    left column, long after the front matter has ended."""
    x = gutter_of(blocks)
    ordered = sorted(blocks, key=lambda b: (b.y0, b.x0, b.rest is None))   # a run-in title before the paragraph it was cut from
    if x is None:
        return ordered
    out = []
    if first_page and body:
        def top(side):
            ys = [b.y0 for b in blocks if b.nlines >= 2 and abs(b.size - body) <= 0.8 and side(b)]
            return min(ys) if ys else None
        is_left = lambda b: b.x1 <= x + 1 or (b.x0 + b.x1) / 2 < x
        l, r = top(is_left), top(lambda b: not is_left(b))
        if l is not None and r is not None:
            start = min(l, r)   # the max would drag a column that starts higher (the other has a heading) into row order
            out = [b for b in ordered if b.y0 < start]
            ordered = [b for b in ordered if b.y0 >= start]
    left, right = [], []
    for b in ordered:
        if b.x0 < x - 1 and b.x1 > x + 1:
            out += left + right + [b]
            left, right = [], []
        elif b.x1 <= x + 1 or (b.x0 + b.x1) / 2 < x:
            left.append(b)
        else:
            right.append(b)
    return out + left + right


LEAD_TOKEN = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)*\.?|[\u2022\u25aa\u25cf\u00b7*\-\u2013]|\(?[a-z0-9]{1,3}\))$")


def merge_same_row(blocks):
    """A run-in label ('1', a bold term, a bullet) can sit in its own block beside the text
    it belongs to; put them back together."""
    out = []
    for b in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        prev = next((a for a in reversed(out) if a.nlines == 1 and a.y1 > b.y0), None)
        if prev is not None:
            first = b.lines[0]
            reach = (2.0 if LEAD_TOKEN.match(prev.text) else 0.6) * prev.size
            overlap = min(prev.y1, first.y1) - max(prev.y0, first.y0)
            if -1 <= first.x0 - prev.x1 < reach and overlap > .5 * min(prev.y1 - prev.y0, first.y1 - first.y0):
                joined = Blk([join_row(prev.lines[0], first)] + b.lines[1:], prev.page)
                joined.step = prev.step
                out[out.index(prev)] = joined
                continue
        out.append(b)
    return out


def stack_equations(blocks, body):
    """The pieces of one displayed equation (numerator over denominator, a limit under a sum, the
    number at the right edge) arrive as separate small blocks. Join the pieces that touch or
    overlap vertically; a displayed equation made of three or more pieces, or of a stray symbol,
    is one the text layer has taken apart."""
    groups = []
    for b in sorted((b for b in blocks if b.type == "equation"), key=lambda b: (b.y0, b.x0)):
        g = groups[-1] if groups else None
        if g and b.y0 - g[0] < .8 * body and (EQNUM.fullmatch(b.text) or (b.x0 <= g[2] + 6 and b.x1 >= g[1] - 6)):
            g[0], g[1], g[2] = max(g[0], b.y1), min(g[1], b.x0), max(g[2], b.x1)
            g[3].append(b)
        else:
            groups.append([b.y1, b.x0, b.x1, [b]])
    keep = [b for b in blocks if b.type != "equation"]
    for _, _, _, members in groups:
        if len(members) == 1:
            keep.append(members[0])
            continue
        lines = sorted((l for m in members for l in m.lines), key=lambda l: (round(l.cy / (.6 * body)), l.x0))
        merged = Blk(lines, members[0].page)
        merged.type = "equation"
        merged.flags = [f for m in members for f in m.flags]
        if len(members) >= 3 or any(len(m.text) <= 2 for m in members) or equation_garbled(merged):
            merged.flags.append("garbled_math")
        keep.append(merged)
    return keep


def process_page(page, lines, ctx, rotated, number=None):
    """Blocks of one page in reading order, and the reasons the page needs a better parser.
    number is the page's place in the document when `page` is a turned copy of it."""
    number = page.number if number is None else number
    area = upright(page)
    W, H = area.width, area.height
    body = ctx["body"]
    reasons = set()
    drawings = page.get_drawings()
    if len(drawings) > 30000:       # a plot with a point per path: not worth clustering
        drawings = []
    tables = find_tables(page, lines, drawings, body)
    keep = [l for l in lines if not any(inter_share(pymupdf.Rect(l.x0, l.y0, l.x1, l.y1), t[0] + (-2, -2, 2, 2)) > .5
                                        for t in tables)]
    step = page_step(keep, body, ctx["spacing"], ctx["wider"])
    blocks = merge_same_row(make_blocks(keep, number + 1, step))
    for b in blocks:
        b.key = f"{b.page}:{id(b)}"
    caps = {}
    for b in blocks:
        c = caption_of(b)
        if c:
            b.type, b.label = "caption", (f"{c[0]} {c[1]}" if c[0] in ("Figure", "Table") else None)
            caps[b.key] = b

    for c in list(caps.values()):                # a caption set in two styles was cut after its first line
        while True:
            tail = next((n for n in blocks if n is not c and n.key not in caps and 0 <= n.y0 - c.y1 < .5 * c.size
                         and abs(n.x0 - c.x0) < 8 and abs(n.size - c.size) < 1.2 and n.nlines >= 1), None)
            if tail is None:
                break
            c.lines += tail.lines
            c.text = join_text([c.text, tail.text])
            c.y1, c.x1, c.words = max(c.y1, tail.y1), max(c.x1, tail.x1), len(c.text.split())
            blocks.remove(tail)

    def cap_for(rect, kind, panels=()):
        """Nearest unclaimed caption of this kind within reach above or below the rect, or set
        in the space the panels of a joined figure leave free."""
        best = None
        for c in caps.values():
            if not c.label or not c.label.startswith(kind) or c.cap_taken:
                continue
            if min(c.x1, rect.x1) - max(c.x0, rect.x0) < .4 * min(c.w, rect.width):
                continue
            gap = min(abs(c.y0 - rect.y1) if c.y0 >= rect.y1 - 2 else 1e9,
                      abs(rect.y0 - c.y1) if c.y1 <= rect.y0 + 2 else 1e9)
            if panels and c.rect in rect + (-4, -4, 4, 4) and not any(c.rect.intersects(p) for p in panels):
                gap = 0
            if gap <= 70 and (best is None or gap < best[0]):
                best = (gap, c)
        return best[1] if best else None

    special = []                                 # table and figure blocks built from regions

    def region_block(rect, kind, text, flags, panels=()):
        sb = Blk([line_of(rect, text)], number + 1)
        sb.x0, sb.y0, sb.x1, sb.y1 = rect.x0, rect.y0, rect.x1, rect.y1
        sb.type, sb.text, sb.flags, sb.crop = kind, text, flags, rect + (-3, -3, 3, 3)
        sb.key = f"{sb.page}:{id(sb)}"
        c = cap_for(rect, "Table" if kind == "table" else "Figure", panels)
        if c:
            c.cap_taken = True
            sb.cap_key, sb.label = c.key, c.label
        special.append(sb)
        return sb

    for rect, text, lost in tables:
        sb = region_block(rect, "table", text, ["table_lost"] if lost else [])
        if lost:
            reasons.add("table_lost")
        if not text and not lost:
            sb.flags.append("table_lost")
            reasons.add("table_lost")

    regions = graphic_regions(page, drawings, [t[0] for t in tables])
    if regions is None:
        regions = []
        reasons.add("too_many_graphics")
    page_area = W * H
    scan = any(img and r.get_area() > .85 * page_area for r, img in regions)
    regions = [x for x in regions if not (x[1] and x[0].get_area() > .85 * page_area)]
    regions, panels_of = join_panels(regions, keep, blocks, body, [t[0] for t in tables])
    absorbed = set()
    for i, (rect, is_img) in enumerate(regions):
        panels = panels_of.get(i, ())
        inside = [b for b in blocks if b.type != "caption" and b.key not in absorbed
                  and inter_share(b.rect, rect + (-4, -4, 4, 4)) > .85
                  and (b.size < body - 0.4 or b.words <= 8 or b.math > .5)]
        r2 = pymupdf.Rect(rect)
        for b in inside:
            r2 |= b.rect
        cap = cap_for(r2, "Figure", panels)
        if cap is None and not (is_img and rect.width >= 60 and rect.height >= 60):
            # vector art with no caption could be a callout box or a rule: leave its text alone
            capt = cap_for(r2, "Table")
            if capt is None or any(s.type == "table" for s in special):
                continue
            kind = "table"          # a ruled grid the table finder rejected: keep its picture
        else:
            kind = "figure"
        for b in inside:
            absorbed.add(b.key)
        labels = " ".join(clean(b.text) for b in sorted(inside, key=lambda b: (b.y0, b.x0)))
        labels = labels[:600 * max(1, len(panels))]
        sb = region_block(r2, kind, labels if kind == "figure" else "", [], panels)
        if kind == "table":
            sb.flags.append("table_lost")
            reasons.add("table_lost")
    blocks = [b for b in blocks if b.key not in absorbed]

    # A table caption whose table could not be found at all still gets a (cell-less) table block.
    for c in caps.values():
        if c.label and c.label.startswith("Table") and not c.cap_taken:
            sb = region_block(pymupdf.Rect(c.x0, c.y0, c.x1, c.y1), "table", "", ["table_lost"])
            sb.crop, sb.cap_key, sb.label, c.cap_taken = None, c.key, c.label, True
            reasons.add("table_lost")

    # Kinds that depend on the surroundings.
    extra = []
    wide = sorted(b.w for b in blocks if b.nlines >= 3)
    col_w = wide[len(wide) // 2] if wide else W
    for b in blocks:
        if b.type != "paragraph":
            continue
        if b.y0 > .62 * H and b.size <= body - 0.8 and FOOTNOTE.match(b.text) and b.words >= 3:
            b.type = "footnote"
        elif is_equation(b, body, col_w):
            b.type = "equation"
            if equation_garbled(b):
                b.flags.append("garbled_math")
                reasons.add("garbled_math")
        else:
            items = split_list(b)
            if items:
                b.type, b.text = "list", "\n".join(items)
            else:
                b.hc = heading_candidate(b, body)
                if b.hc is None:
                    runin = split_runin(b)
                    if runin:
                        extra.append(runin)
        if b.type != "equation" and any(l.bad for l in b.lines):
            b.flags.append("garbled_math")       # glyphs with no Unicode value: big brackets, radicals
            reasons.add("garbled_math")
    blocks = stack_equations(blocks + extra, body)
    reasons |= {"garbled_math" for b in blocks if "garbled_math" in b.flags}
    chars = sum(l.n for l in lines)
    if sum(l.bad for l in lines) >= max(10, .1 * chars) and chars >= 100:
        reasons.add("garbled_text")
    out = order_blocks(blocks + special, body, number == 0)
    sideways = rotated >= 200 and rotated >= .3 * (chars + rotated)
    for why, hit in (("low_text", scan and chars < 100), ("rotated_text", sideways)):
        if hit:
            # The page stays visible as a picture, for a better parser to read.
            reasons.add(why)
            sb = Blk([line_of(area, "")], number + 1)
            sb.x0, sb.y0, sb.x1, sb.y1 = area
            sb.type, sb.text, sb.flags, sb.crop = "figure", "", [why], area
            sb.key = f"{sb.page}:{id(sb)}"
            out.insert(0, sb)
    return out, sorted(reasons)


def line_of(rect, text):
    ln = Line()
    ln.x0, ln.y0, ln.x1, ln.y1 = rect
    ln.text, ln.size, ln.bold, ln.ital, ln.math, ln.bad, ln.n, ln.b = text, 0.0, 0.0, 0.0, 0.0, 0, 1, -1
    ln.lead = ln.ilead = ""
    ln.base = ln.y1
    return ln


# --- the whole document ---------------------------------------------------

def repair_block(d, page, body):
    """A block from a repair parser's plain dict: type, text, bbox; optional level, label, flags."""
    if d.get("type") not in TYPES:
        raise PdfError(f"repair parser returned unknown block type {d.get('type')!r} on page {page}")
    ln = line_of(pymupdf.Rect(d["bbox"]), "")
    b = Blk([ln], page)
    b.x0, b.y0, b.x1, b.y1 = d["bbox"]
    b.type, b.text, b.size = d["type"], d.get("text", ""), body
    b.label, b.flags, b.level = d.get("label"), list(d.get("flags", [])) + ["repaired"], d.get("level")
    b.words = len(b.text.split())
    b.key = f"{page}:r{id(b)}"
    b.hc = None
    return b


def assemble(pages, heights, body, metadata_title):
    """Zones, sections, joins and ids over all pages' blocks, in reading order."""
    flat = [b for p in pages for b in p]
    title_blocks = find_title(pages[0] if pages else [], heights[0], body)
    zone, numeric_seen, front = "front", False, True
    seq = {"roman": 0, "letter": 0}              # last roman numeral and last letter heading, as numbers
    dropped = set()
    item_last = 0                                # last "a)" or "1)" run-in title in this section, as a number
    ends = None                                  # (page, y) of the block that ended the front matter
    for b in flat:
        if b in title_blocks:
            b.zone = "front"
            continue
        if ends and ends[0] == 1 and b.page == 1 and b.y1 <= ends[1] and b.type == "paragraph":
            b.zone = "front"                     # wholly above where the front matter ended, however it was read
            b.hc = None
            continue
        if front and b.type == "paragraph" and (b.words >= 45 or re.match(r"abstract\b", b.text, re.I)):
            front, zone = False, "body"
            ends = (b.page, b.y0)
        heading = b.type == "heading" or (b.type == "paragraph" and b.hc is not None
                                          and accept_heading(b, front, zone, numeric_seen, body))
        if heading:
            b.kind, b.depth = numbering_of(b.text)
            fit = None
            n = ITEM_NUMBER.match(b.text) if b.hc == "runin" else None
            if n:
                nth = int(n.group(1)) if n.group(1) else ord(n.group(2)) - 96
                heading = item_last < nth <= item_last + (2 if item_last else 1)
                item_last = nth if heading else item_last
            elif b.type != "heading" and not numeric_seen and zone not in ("appendix", "references"):
                fit = sequence_kind(b.text, seq)
            if fit:
                b.kind, b.depth = fit
            elif ROMAN_TOKEN.match(b.text) and b.kind in ("roman", "letter") and b.type != "heading" and not numeric_seen:
                heading = False                  # a numeral or letter out of sequence: an initial, a list item
            elif b.kind == "letter" and not (numeric_seen or zone == "references") and b.type != "heading":
                heading = False                  # "A Study of ..." is a title, not appendix A
        if not heading and b.rest is not None:
            # a run-in title the document pass did not accept goes back into its paragraph
            b.rest.text = join_text([b.lead_text, b.rest.text])
            b.rest.words = len(b.rest.text.split())
            dropped.add(id(b))
            continue
        if heading:
            b.type = "heading"
            if not ITEM_NUMBER.match(b.text):
                item_last = 0
            title = heading_title(b.text)
            if front:
                ends = (b.page, b.y0)
            front = False
            numeric_seen = numeric_seen or b.kind == "num"
            if REFERENCES_WORD.match(title):
                zone = "references"
            elif APPENDIX_WORD.match(b.text) or APPENDIX_WORD.match(title) or b.kind == "letter":
                zone = "appendix"
            elif zone == "references":
                zone = "appendix"                # whatever follows the bibliography is extra material
            elif zone == "front":
                zone = "body"
        b.zone = "front" if front else zone
    flat = [b for b in flat if id(b) not in dropped]
    if front:                                    # no abstract, heading or long paragraph: not a paper's front matter
        for b in flat:
            if b not in title_blocks:
                b.zone = "body"

    assign_levels([b for b in flat if b.type == "heading" and b not in title_blocks])
    sections, stack, cur, out, base = [], [], None, [], 0
    for b in merge_continuations(flat):
        if b.type == "heading" and b not in title_blocks:
            if b.hc == "runin":
                # numbered ("1.1.") by its number, else one below the last full heading, so titles of one rank stay siblings
                b.level = min(b.depth, 5) if b.kind == "num" else min(base + 1, 5)
            else:
                base = b.level
            while stack and stack[-1]["level"] >= b.level:
                stack.pop()
            sec = {"id": f"s{len(sections) + 1}", "title": b.text, "level": b.level, "zone": b.zone,
                   "page": b.page, "parent": stack[-1]["id"] if stack else None}
            sections.append(sec)
            stack.append(sec)
            cur = sec["id"]
        b.section = None if b in title_blocks else cur
        if b.zone == "references" and b.type == "paragraph":
            out.extend(reference_entries(b, out[-1] if out else None))
        else:
            out.append(b)
    for b in title_blocks:
        b.type = "heading"
        b.flags.append("title")
    title = " ".join(b.text for b in title_blocks) or metadata_title
    return merge_lists(out), sections, clean(title)


def accept_heading(b, front, zone, numeric_seen, body):
    """The document pass decides whether a heading-looking block is one: inside the front
    matter and the bibliography only the clear cases count (affiliation lines and author
    names are bold too)."""
    if b.hc == "runin":
        return not front and zone != "references"
    if front:
        kind, _ = numbering_of(b.text)
        return b.hc == "strong" and kind != "letter" and (b.bold >= .7 or b.size > body + 0.5)
    if zone == "references":                     # a bold short line after the entries starts extra material
        return b.hc == "strong" or (b.nlines == 1 and b.words <= 8 and (b.bold >= .8 or b.size >= body + 0.8))
    return True


def find_title(first_page, height, body):
    """The largest-type block(s) in the upper half of page 1, when clearly larger than the body."""
    cand = [b for b in first_page if b.type == "paragraph" and b.size >= 1.25 * body and b.words <= 40
            and b.y0 < .55 * height]
    if not cand:
        return []
    size = max(b.size for b in cand)
    top = [b for b in cand if abs(b.size - size) <= 0.5]
    return top


def assign_levels(heads):
    heads = [b for b in heads if b.hc != "runin"]
    by_depth = {}
    for b in heads:
        if b.kind:
            by_depth.setdefault(min(b.depth, 4), []).append(b.size)
    size_of = {d: sorted(v)[len(v) // 2] for d, v in by_depth.items()}
    ranks = sorted({round(b.size * 2) / 2 for b in heads}, reverse=True)
    for b in heads:
        name = heading_title(b.text)
        if b.level is not None:
            continue
        if b.kind:
            b.level = min(b.depth, 4)
        elif GENERIC_HEADING.match(name):
            b.level = 1
        elif size_of:
            b.level = min(size_of, key=lambda d: (abs(size_of[d] - b.size), d))
        else:
            b.level = min(ranks.index(round(b.size * 2) / 2) + 1, 4)


def stacked(prev, b):
    """b sits right under prev in the same column and starts mid-sentence (the extractor cut
    one paragraph in two)."""
    return 0 <= b.y0 - prev.y1 < .5 * b.size and abs(b.x0 - prev.x0) < 8 and b.text[:1].islower()


def merge_continuations(flat):
    """Join a paragraph to the one before it when the text clearly runs on across a column or page break."""
    out, prev, last = [], None, None          # last: the latest part of prev, where its text now ends
    for b in flat:
        if b.type in ("figure", "table", "caption", "footnote"):
            out.append(b)
            continue
        # Spaced-out text is mostly joined before it gets here, so two things matter more: the page of the
        # latest part (not the first) and a footnote number set after the full stop.
        end = last if prev is not None and prev.step else prev
        # text set solid in a spaced-out paper (notes under a table) does not run on into more with a new sentence
        solid = bool(prev is not None and prev.step and len(end.lines) > 1
                     and end.lines[-1].base - end.lines[-2].base <= LOOSE * end.size)
        ending = re.sub(r"(?<=[^\d\s][.?!])\d{1,3}$", "", prev.text) if prev is not None and prev.step else prev and prev.text
        if (prev is not None and b.type == "paragraph" and prev.type == "paragraph" and b.zone == prev.zone
                and b.hc is None and prev.hc is None and b.zone not in ("references", "front")
                and abs(b.size - prev.size) < .6
                # in spaced-out text one full line at the foot of a page is often all that is on it
                and (prev.nlines >= 2 or prev.step and prev.w > .8 * b.w)
                and (b.page != end.page or b.y0 < end.y0 - 2 or stacked(prev, b))
                and (not (solid or re.search(r"[.?!:;”\")]$", ending)) or b.text[:1].islower())):
            if b.page == prev.page and b.y0 > prev.y0:
                prev.y1 = b.y1
            prev.text = join_text([prev.text, b.text])
            prev.words = len(prev.text.split())
            last = b
            continue
        out.append(b)
        prev = last = b
    return out


def reference_entries(b, prev):
    """Split a bibliography block into one block per entry. Entries start at a [n] / n. marker,
    else at a line flush left when the others hang indented, else after a vertical gap or a short
    line ending in a period. Leading lines with no start of their own continue the entry before."""
    ls = b.lines
    left, right = min(l.x0 for l in ls), max(l.x1 for l in ls)
    marks = [i for i, l in enumerate(ls) if REF_START.match(l.text)]
    if marks:
        starts = marks
    elif any(l.x0 > left + 4 for l in ls) and sum(l.x0 <= left + 2 for l in ls) >= (
            # spaced out, a block can be one entry's tail and the next one's first line, the only flush one
            1 if b.step and prev is not None and prev.type == "reference" and prev.lines[0].x0 <= left + 2 else 2):
        starts = [i for i, l in enumerate(ls) if l.x0 <= left + 2]
    else:
        # spaced-out entries have a gap under every line; only one wider than the entry's own counts
        own = min((z.base - a.base for a, z in zip(ls, ls[1:]) if z.base - a.base > .8 * z.size), default=0)
        apart = lambda a, z: (z.base - a.base > own + .3 * z.size if b.step and own
                              else z.y0 - a.y1 > .3 * z.size)
        starts = [i for i in range(len(ls)) if i == 0 or apart(ls[i - 1], ls[i])
                  or (ls[i - 1].x1 < right - 12 and ls[i - 1].text.endswith("."))]
    cuts = ([0] if starts[0] != 0 else []) + starts + [len(ls)]
    entries = []
    for a, z in zip(cuts, cuts[1:]):
        e = Blk(ls[a:z], b.page)
        e.type, e.zone, e.section = "reference", b.zone, b.section
        entries.append(e)
    if prev is not None and prev.type == "reference":
        first = entries[0]
        glued = bool(REF_START.match(prev.text)) and not REF_START.match(first.text)
        glued = glued or (not REF_START.match(prev.text) and first.lines[0].x0 > prev.lines[0].x0 + 4)
        if glued:
            prev.text = join_text([prev.text, first.text])
            entries = entries[1:]
    return entries


def merge_lists(flat):
    """Consecutive one-item blocks that begin with the same kind of marker are one list."""
    out = []
    for b in flat:
        marker = None
        if b.type == "paragraph" and b.hc is None:
            m, e = BULLET.match(b.text), ENUM.match(b.text)
            marker = ("b", m.group().strip()) if m else ("e", None) if e else None
        prev = out[-1] if out else None
        if (marker and prev is not None and prev.marker and prev.marker[0] == marker[0]
                and (marker[0] == "e" or prev.marker[1] == marker[1])
                and prev.zone == b.zone and prev.page == b.page and 0 <= b.y0 - prev.y1 < 1.2 * b.size + 4):
            prev.type, prev.text = "list", prev.text + "\n" + b.text
            prev.y1 = max(prev.y1, b.y1)
            continue
        b.marker = marker
        out.append(b)
    return out


# --- writing --------------------------------------------------------------

def render_crops(doc, blocks, figures_dir, back):
    """Write each figure/table crop and release the pixmap before the next one. back maps the
    crops of sideways pages from their reading frame to the page's own."""
    want = sorted((b for b in blocks if b.crop is not None), key=lambda b: b.page)
    for b in want:
        page = doc[b.page - 1]
        crop = b.crop * back[b.page - 1] if b.page - 1 in back else b.crop
        clip = (crop & upright(page)) * page.rotation_matrix       # get_pixmap clips in the displayed frame
        if clip.is_empty:
            b.crop_path = None
            continue
        zoom = min(MAX_ZOOM, CROP_PX / max(clip.width, clip.height))   # no floor: a huge page gets a small zoom
        if clip.width * zoom * clip.height * zoom > MAX_CROP_PIXELS:
            b.crop_path = None
            b.flags.append("crop_too_large")
            continue
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
        path = figures_dir / f"{b.id}.png"
        pix.save(path)
        b.crop_path = f"figures/{b.id}.png"
        pix = None


def open_pdf(pdf_path):
    try:
        doc = pymupdf.open(pdf_path)
    except pymupdf.EmptyFileError:
        raise PdfError("the file is empty") from None
    except pymupdf.FileNotFoundError:
        raise PdfError(f"no such file: {pdf_path}") from None
    except (RuntimeError, ValueError):
        raise PdfError("the file is not a readable PDF (malformed or not a PDF)") from None
    if doc.needs_pass:
        doc.close()
        raise PdfError("the PDF is password-protected; remove the password and try again")
    if doc.page_count == 0:
        doc.close()
        raise PdfError("the PDF has no pages")
    if doc.page_count > MAX_PAGES:
        n = doc.page_count
        doc.close()
        raise PdfError(f"the PDF has {n} pages; the limit is {MAX_PAGES}")
    for i in range(doc.page_count):
        drop_typed(doc, i)
        r = doc[i].rect
        if max(r.width, r.height) > MAX_PAGE_PT:
            doc.close()
            raise PdfError(f"page {i + 1} is {r.width:.0f} x {r.height:.0f} points; the limit is {MAX_PAGE_PT} on a side")
    return doc


def drop_typed(doc, i):
    """What a reader typed onto page `i` or into a form is not the paper: left out of the text and the pictures by
    dropping the page's annotations (form fields are annotations too) from the copy in memory, never the file."""
    doc.xref_set_key(doc.page_xref(i), "Annots", "null")


def parse_pdf(pdf_path, out_dir, paper_id, progress=None, repair=None):
    """Parse pdf_path into out_dir/blocks.json and out_dir/figures/*.png; return the blocks.json dict.

    progress(page_done, page_total) is called once per page.
    repair(pdf_path, page_numbers) -> {page: [block dict]} is the hook for a second parser: it is
    called once with the pages the fast parser flagged, and the blocks it returns replace the fast
    parser's blocks for those pages (dicts carry type, text, bbox and optionally level, label, flags).
    """
    pymupdf.TOOLS.mupdf_display_errors(False)
    doc = open_pdf(pdf_path)
    try:
        return _parse(doc, pdf_path, Path(out_dir), paper_id, progress, repair)
    except PdfError:
        raise
    except (RuntimeError, ValueError) as e:
        raise PdfError(f"the PDF could not be read: {str(e).splitlines()[0] if str(e) else type(e).__name__}") from None
    finally:
        doc.close()


def _parse(doc, pdf_path, out, paper_id, progress, repair):
    n = doc.page_count
    rects = [p.rect for p in doc]
    mats = [p.rotation_matrix for p in doc]
    lines, rotated, turns = [], [], {}
    for i in range(n):
        try:
            ls, rot, vertical = read_lines(doc[i])
        except RuntimeError:
            ls, rot, vertical = [], 0, {"up": 0, "down": 0}
        turn = sideways_turn(ls, vertical)
        if turn:
            turns[i] = (turn, ls)
        lines.append(ls)
        rotated.append(rot)
    drop = repeated_margins(lines, [r.height for r in rects])
    lines = [[l for j, l in enumerate(ls) if j not in d] for ls, d in zip(lines, drop)]
    heights = [r.height for r in rects]
    back = {}                                    # sideways page -> matrix from its reading frame to its own frame
    sideways = {}
    for i, (turn, upright_lines) in turns.items():
        # The text of a sideways page is read in its turned copy; the few upright lines it also
        # holds (a caption, a page number) are carried over to the same frame.
        try:
            scratch, turned, matrix = turned_page(doc, i, turn)
            tl, trot, _ = read_lines(turned)
        except RuntimeError:
            continue
        sideways[i] = (tl, matrix, trot - sum(len(l.text) for l in upright_lines))
    if sideways:
        order = sorted(sideways)
        tdrop = repeated_margins([sideways[i][0] for i in order], [upright(doc[i]).width for i in order])
        for i, d in zip(order, tdrop):
            tl, matrix, rot = sideways[i]
            kept = [l for j, l in enumerate(tl) if j not in d]
            for l in lines[i]:
                r = pymupdf.Rect(l.x0, l.y0, l.x1, l.y1) * matrix
                l.x0, l.y0, l.x1, l.y1 = r.normalize()
                l.base = l.y1
                l.b += 1 << 20                   # its block number must not collide with the turned page's
            lines[i] = kept + lines[i]
            rotated[i] = max(0, rot)
            back[i] = ~matrix
            mats[i] = back[i] * mats[i]
            heights[i] = upright(doc[i]).width
    sizes = Counter()
    for ls in lines:
        for l in ls:
            sizes[round(l.size * 2) / 2] += l.n
    # at least 1: a hidden text layer in tiny type can outweigh the page, and sizes are divided by it
    body = max(1.0, max(sizes.items(), key=lambda t: (t[1], t[0]))[0]) if sizes else 10.0
    ctx = {"body": body, "spacing": usual_spacing([l for ls in lines for l in ls], body)[0],
           "wider": [r for r in (clear_spacing(ls, body) for ls in lines) if r > LOOSE]}

    pages, flagged = [], {}
    for i in range(n):
        try:
            if i in back:
                scratch, turned, _ = turned_page(doc, i, turns[i][0])
                blocks, reasons = process_page(turned, lines[i], ctx, rotated[i], number=i)
            else:
                blocks, reasons = process_page(doc[i], lines[i], ctx, rotated[i])
        except RuntimeError:
            blocks, reasons = [], ["unreadable"]
        pages.append(blocks)
        pymupdf.TOOLS.store_shrink(100)         # MuPDF's cache of decoded images would otherwise grow with the document
        if reasons:
            flagged[i + 1] = reasons
        if progress:
            progress(i + 1, n)

    repaired = set()
    if repair and flagged:
        got = repair(str(pdf_path), sorted(flagged)) or {}
        for pno, blocks in got.items():
            if pno in flagged and 1 <= pno <= n:
                pages[pno - 1] = [repair_block(d, pno, body) for d in blocks]
                repaired.add(pno)

    meta = (doc.metadata or {}).get("title") or ""
    meta = meta if len(meta) > 8 and not re.search(r"\.(tex|dvi|pdf|docx?)$|^untitled|^microsoft", meta, re.I) else ""
    blocks, sections, title = assemble(pages, [r.height for r in rects], body, meta)
    for k, b in enumerate(blocks, 1):
        b.id = f"b{k}"
    by_key = {b.key: b for b in blocks}
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for old in figures.glob("b*.png"):
        old.unlink()
    render_crops(doc, blocks, figures, back)

    low = sum("low_text" in r for r in flagged.values())
    garbled = sum("garbled_text" in r for r in flagged.values())
    data = {
        "schema": SCHEMA,
        "paper_id": paper_id,
        "title": title,
        "parser": dict(PARSER),
        "pages": [{"page": i + 1, "width": round(r.width, 1), "height": round(r.height, 1)} for i, r in enumerate(rects)],
        "sections": sections,
        "blocks": [{
            "id": b.id, "type": b.type, "zone": b.zone, "section": b.section, "page": b.page,
            "bbox": bbox(b, rects[b.page - 1], mats[b.page - 1]),
            "text": b.text, "label": b.label,
            "caption": by_key[b.cap_key].id if b.cap_key and b.cap_key in by_key else None,
            "crop": getattr(b, "crop_path", None), "flags": sorted(set(b.flags)),
        } for b in blocks],
        "quality": {
            "flagged_pages": [dict({"page": p, "reasons": r}, **({"repaired": True} if p in repaired else {}))
                              for p, r in sorted(flagged.items())],
            "low_quality": bool(n and (low / n >= .5 or garbled / n >= .5)),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "blocks.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, out / "blocks.json")
    return data


def bbox(b, page_rect, matrix):
    r = pymupdf.Rect(b.x0, b.y0, b.x1, b.y1) * matrix
    r = r.normalize()
    return [round(max(0.0, min(v, lim)), 1) for v, lim in
            zip((r.x0, r.y0, r.x1, r.y1), (page_rect.width, page_rect.height) * 2)]


def summary(data, seconds):
    types = Counter(b["type"] for b in data["blocks"])
    flagged = ", ".join(f"p{f['page']}:{'+'.join(f['reasons'])}" for f in data["quality"]["flagged_pages"]) or "none"
    return (f"{data['paper_id']}: {len(data['pages'])} pages, {len(data['blocks'])} blocks "
            f"({', '.join(f'{k} {v}' for k, v in sorted(types.items()))}), {len(data['sections'])} sections, "
            f"flagged pages: {flagged}, low_quality={data['quality']['low_quality']}, {seconds:.1f}s")


def main(argv):
    args = argv[1:]
    show = "--progress" in args
    if show:
        args.remove("--progress")
    pid = None
    if "--id" in args:
        i = args.index("--id")
        pid = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    if len(args) != 2 or pid == "":
        print("usage: python pdfparse.py <pdf> <out_dir> [--id ID] [--progress]", file=sys.stderr)
        return 2
    pdf, out = args

    def progress(done, total):   # library.py reads these lines from the child's stdout
        print(f"progress {done} {total}", flush=True)
    t = time.time()
    try:
        data = parse_pdf(pdf, out, pid or Path(pdf).stem, progress=progress if show else None)
    except PdfError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:   # one line for the parent to show; the type tells what went wrong
        print(f"error: parsing failed: {type(e).__name__}: {' '.join(str(e).split())[:200]}", file=sys.stderr)
        return 1
    print(summary(data, time.time() - t))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
