"""Tables read from pictures: the pure pieces of the table reader (no server, no threads).

A queue (later) cuts every table of a paper out of the PDF as a picture (`table_jobs`, `render`), has a
small local vision model transcribe it (`request_body`, `parse_reading`), checks every number of the
reading against the PDF's own text layer under the crop (`check_numbers`), decides what text the table
keeps (`decide`) and caches the outcome in SQLite (`Store`). `read_one` glues the steps for one table; the
model call itself is injected, so nothing here needs a model.

The box rules and the prompt come from a scratch trial on development papers; the numbers behind each
threshold are in the comments next to it. Boxes are in the page's displayed frame, in PDF points, as
blocks.json holds them (a page set sideways is already mapped back to that frame).
"""
import base64
import hashlib
import itertools
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from pdfparse import ROW, cell_text, drop_typed, is_number, table_text   # the reading is written in the parser's own row shape

DB_NAME = "tables.db"
RULES_VERSION = 10         # bump when the box rules, the number check or decide's thresholds change
MARGIN = 4.0               # pt added around the parser's table box (the trial's v1)
SHARED_OVERLAP = 0.8       # two crops on a page that overlap by more than this share of the smaller one are one picture
MAX_UNION = 1.5            # ...and the union of a chain of them is at most this many times the largest crop (see _shared)
# Trial: every crop was sent at 300 dpi; the largest table crop it read well was 3.9 Mpx (2.7k tokens of
# context at most for one table), so a bigger crop is rendered at a lower dpi.
DPI = 300
MAX_PIXELS = 4_000_000
MAX_SIDE = 4000
# Trial: tables needed at most ~2.7k tokens in all (in 8192-token slots), so the ceiling is 4096: a runaway stops early.
MAX_TOKENS = 4096
# What a table costs to write out, from the text-layer words under the crop. The model's tokenizer spends about one
# token on each digit and each punctuation or symbol character, and one to two on a run of letters (a common word
# one, a longer or rarer one two), and every cell adds its separator and spacing. So a wide numeric table is dear
# per word and a table of ordinary words cheap: a word count alone tells them apart badly. Live run, 54 tables:
# the large readings that finished used 0.83 to 0.93 of their estimate; the four tables that reached the ceiling
# after about two minutes are estimated 12 to 21% over it.
TOKEN_OVERHEAD = 300       # the table's header and separator lines, and the markdown around the cells
CELL_TOKENS = 2            # a cell's separator and spacing
SYMBOL_TOKENS = 1          # per digit, punctuation or symbol character
LETTER_RUN_TOKENS = 1.5    # per run of letters
CAP_HEADROOM = 2.0         # the request's own cap, as a multiple of the estimate: stops a runaway, never a table read well
# Trial, 14 tables read: no number of a right reading was absent from the text layer. So not even one is
# allowed. The share of the layer's numbers a reading may lose is set in decide (MAX_LOST).
MAX_LOST = 0.10
# Live run: two readings went on with rows of empty cells (`| | | |`) until the ceiling, 20 to 90 s after the
# last real row. A real table never has eight empty rows in a row, nor a dozen identical ones.
EMPTY_ROWS = 8
REPEAT_ROWS = 12
MAX_RAW = 20_000           # characters of a reading kept in the cache (a runaway can be 6k tokens)

PROMPT = ("Transcribe the table in this image to a markdown pipe table. Output only the table. "
          "Copy every number exactly as printed.")

ID_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")    # as library.ID_RX
BLOCK_RX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")  # as chats.BLOCK_RX
VERSION_RX = re.compile(r"^[0-9a-f]{16}$")
STATUSES = ("same", "replaced", "kept", "unchecked", "merged")
REJECTIONS = ("length", "degenerate", "empty", "not_a_table", "ragged")


# ---- boxes -------------------------------------------------------------------
def _area(r):
    return max(0, r[2] - r[0]) * max(0, r[3] - r[1])


def _inter(a, b):
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def page_words(page):
    """(x0, y0, x1, y1, text) of the text layer in the displayed frame (get_text gives the unrotated one)."""
    out = []
    for w in page.get_text("words"):
        q = (pymupdf.Rect(w[:4]) * page.rotation_matrix).normalize()
        out.append((q.x0, q.y0, q.x1, q.y1, w[4]))
    return out


def _snap(words, box):
    """Grow the box to the whole words it cuts (a table box a few points narrower than its text cuts
    letters): a word at least half inside is taken whole, then a word touching the left or right edge on
    a line inside the box is taken whole whatever its share (trial: a right edge cut a cell with a trailing
    bracketed mark down to its bare number)."""
    x0, y0, x1, y1 = box
    for _ in range(3):
        grew = False
        for w in words:
            wa = _area(w[:4])
            if wa > 0 and 0.5 <= _area(_inter(w[:4], (x0, y0, x1, y1))) / wa < 1.0:
                n = (min(x0, w[0] - 1), min(y0, w[1] - 1), max(x1, w[2] + 1), max(y1, w[3] + 1))
                if n != (x0, y0, x1, y1):
                    x0, y0, x1, y1, grew = *n, True
        if not grew:
            break
    for _ in range(3):
        grew = False
        for w in words:
            h = w[3] - w[1]
            if h <= 0:
                continue
            on_line = min(y1, w[3]) - max(y0, w[1]) >= 0.5 * h
            if on_line and w[0] < x1 and w[2] > x0 and (w[0] < x0 or w[2] > x1):
                n = (min(x0, w[0] - 1), y0, max(x1, w[2] + 1), y1)
                if n != (x0, y0, x1, y1):
                    x0, y0, x1, y1, grew = *n, True
        if not grew:
            break
    return [x0, y0, x1, y1]


def cut_words(words, box):
    """The words a box cuts through (part of the word inside); the final boxes must have none."""
    return [w[4] for w in words if _area(w[:4]) > 0 and 0.02 < _area(_inter(w[:4], box)) / _area(w[:4]) < 0.98]


def _table_box(tb, cap):
    """The parser's table box plus a margin, never reaching into its caption block."""
    r = tb["bbox"]
    out = [r[0] - MARGIN, r[1] - MARGIN, r[2] + MARGIN, r[3] + MARGIN]
    if cap:
        c = cap["bbox"]
        if c[3] <= r[1] + 2:
            out[1] = max(out[1], c[3] + 0.5)
        elif c[1] >= r[3] - 2:
            out[3] = min(out[3], c[1] - 0.5)
    return out


def _convention(blocks, by_id):
    """+1 when the tables the parser found have their captions above, -1 below."""
    v = 0
    for b in blocks:
        cap = by_id.get(b.get("caption")) if b["type"] == "table" and b.get("text") else None
        if cap:
            c, t = cap["bbox"], b["bbox"]
            v += 1 if c[3] <= t[1] + 2 else -1 if c[1] >= t[3] - 2 else 0
    return 1 if v >= 0 else -1


def _ordinary(b):
    return b["type"] in ("heading", "footnote", "list", "equation") or (
        b["type"] == "paragraph" and len((b.get("text") or "").split()) >= 12)


def _stops(b, cap):
    """What ends the area under or over a caption: ordinary text, another caption, a figure, another table."""
    if _ordinary(b) or b["type"] in ("caption", "figure"):
        return True
    return b["type"] == "table" and b.get("caption") != cap["id"] and (b.get("text") or "") != ""


def _caption_box(blocks, cap, above, page_h):
    """Area between a caption that has no table block and the next ordinary text in its column."""
    c = cap["bbox"]
    cols = [b for b in blocks if b["page"] == cap["page"] and b is not cap and _stops(b, cap)
            and min(b["bbox"][2], c[2]) - max(b["bbox"][0], c[0]) > 0.5 * min(b["bbox"][2] - b["bbox"][0], c[2] - c[0])]
    if above:
        nxt = min([b["bbox"][1] for b in cols if b["bbox"][1] >= c[3] - 1] + [page_h - 40])
        return [c[0] - MARGIN, c[3] + 0.5, c[2] + MARGIN, nxt - 1]
    prv = max([b["bbox"][3] for b in cols if b["bbox"][3] <= c[1] + 1] + [40])
    return [c[0] - MARGIN, prv + 1, c[2] + MARGIN, c[1] - 0.5]


def block_hash(b):
    """Short hash of what a reading was made for: the parser's text of the block, its page and its box (rounded
    to a tenth of a point). A re-parse that changes any of them makes the stored reading stale. Library and
    queue both compute it from blocks.json's own block, so neither needs the PDF."""
    box = [round(float(v), 1) for v in b.get("bbox") or []]
    return hashlib.sha256(json.dumps([b.get("text") or "", b.get("page"), box]).encode()).hexdigest()[:12]


def table_jobs(pdf_path, blocks):
    """One job per table block, plus a fallback job for each "Table N" caption the parser left without a
    table block. `blocks` is blocks.json's dict (or just its block list). A job:
    {block, page, box, words (text-layer words inside the box), text (the parser's rows), fallback, hash
    (block_hash of the block the job was made for, followed by ":" and a tag of the group when the block shares a
    picture, as the first of the group or as one of the others), shares (the block id of the earlier job whose picture this one
    shares, None for a job that is read; the box of that earlier job covers both)}."""
    blocks = blocks["blocks"] if isinstance(blocks, dict) else blocks
    by_id = {b["id"]: b for b in blocks}
    taken, capof = set(), {}
    for i, b in enumerate(blocks):
        if b["type"] != "table":
            continue
        cap = b.get("caption")
        if cap not in by_id:   # unlinked: a neighbouring caption with the same label (as library.paper_from_blocks)
            cap = next((blocks[k]["id"] for k in (i - 1, i + 1) if 0 <= k < len(blocks)
                        and blocks[k]["type"] == "caption" and b.get("label")
                        and blocks[k].get("label") == b["label"]), None)
        if cap:
            taken.add(cap)
            capof[b["id"]] = by_id[cap]
    above = _convention(blocks, by_id) > 0
    jobs, cache, planned = [], {}, []
    with pymupdf.open(str(pdf_path)) as doc:
        for i in range(doc.page_count):
            drop_typed(doc, i)
        for b in blocks:
            fallback = False
            if b["type"] == "table":
                if _area(b["bbox"]) <= 0:
                    continue
                box = _table_box(b, capof.get(b["id"]))
            elif (b["type"] == "caption" and b["id"] not in taken
                  and re.match(r"table\b", str(b.get("label") or ""), re.I)):
                if not 1 <= b["page"] <= len(doc):
                    continue
                fallback = True
                box = _caption_box(blocks, b, above, doc[b["page"] - 1].rect.height)
                if box[3] - box[1] < 15 or box[2] - box[0] < 50:
                    continue
            else:
                continue
            if not 1 <= b["page"] <= len(doc):
                continue
            page = doc[b["page"] - 1]
            if b["page"] not in cache:
                cache[b["page"]] = page_words(page)
            box = _fit(page, cache[b["page"]], box)
            if box:
                planned.append((b, fallback, box))
        # The parser sometimes splits one printed table into two table blocks whose crops cover the same area: the
        # picture is read once, for the first of them, and the others share it (their jobs say so in `shares`).
        shares = _shared([(b["page"], box) for b, _, box in planned])
        for k in set(shares.values()):
            page = doc[planned[k][0]["page"] - 1]
            both = [planned[k][2]] + [planned[i][2] for i, r in shares.items() if r == k]
            planned[k] = (*planned[k][:2], _fit(page, cache[planned[k][0]["page"]], [min(v[0] for v in both), min(v[1] for v in both),
                                                                                   max(v[2] for v in both), max(v[3] for v in both)]))
        # The first block's reading holds the rows of every block that shares its picture, and the others' records are
        # made from it, so a change of the link (a block that joins, leaves, or moves its box) makes every reading of
        # the group stale, the first block's too: the group's identity goes into each member's hash.
        link = {}
        for k in set(shares.values()):
            members = [k] + [i for i, r in shares.items() if r == k]
            tag = hashlib.sha256(json.dumps(sorted(block_hash(planned[m][0]) for m in members)).encode()).hexdigest()[:8]
            link.update({m: tag for m in members})
        for i, (b, fallback, box) in enumerate(planned):
            page, words = doc[b["page"] - 1], cache[b["page"]]
            ins = [w for w in words if box[0] <= (w[0] + w[2]) / 2 <= box[2] and box[1] <= (w[1] + w[3]) / 2 <= box[3]]
            turn = _text_dir(page, pymupdf.Rect(*box) & page.rect) if ins else (1, 0)
            jobs.append({"block": b["id"], "page": b["page"], "box": [round(v, 2) for v in box], "words": [w[4] for w in ins],
                         "spans": [_upright(w[:4], turn) for w in ins],
                         "text": "" if fallback else b.get("text") or "", "fallback": fallback,
                         "hash": block_hash(b) + (f":{link[i]}" if i in link else ""),
                         "shares": planned[shares[i]][0]["id"] if i in shares else None})
    return jobs


def _fit(page, words, box):
    """The box grown to whole words and cut to the page; None when nothing is left of it."""
    box = _snap(words, box)
    box = [max(box[0], page.rect.x0), max(box[1], page.rect.y0), min(box[2], page.rect.x1), min(box[3], page.rect.y1)]
    return None if box[2] <= box[0] or box[3] <= box[1] else box


def _shared(boxes):
    """{index: index of the first box of its picture} for [(page, box)]: a box joins the first earlier group on its page
    whose union (the bounding box of everything in it so far) it overlaps by more than SHARED_OVERLAP of the smaller of
    the two, so a chain (B over A, C over B and not over A) is one picture. The union may not grow past MAX_UNION times
    the largest box in the group: each link alone passes the rule, so without a bound a column of stacked tables, each
    shifted a little from the last, would grow into one crop. Two boxes that pass the rule never union to more than
    1.25 times the larger (searched at random), so a pair is never refused by the bound; a chain of boxes that each
    overlap the last by 85% reaches 1.5 at the fifth, so a printed table cut into up to four pieces is one picture."""
    groups, out = [], {}   # a group: [index of its first box, page, union box, area of its largest box]
    for i, (page, box) in enumerate(boxes):
        for g in groups:
            if g[1] != page:
                continue
            small = min(_area(box), _area(g[2]))
            union = [min(box[0], g[2][0]), min(box[1], g[2][1]), max(box[2], g[2][2]), max(box[3], g[2][3])]
            if (small > 0 and _area(_inter(box, g[2])) > SHARED_OVERLAP * small
                    and _area(union) <= MAX_UNION * max(g[3], _area(box))):
                out[i] = g[0]
                g[2], g[3] = union, max(g[3], _area(box))
                break
        else:
            groups.append([i, page, list(box), _area(box)])
    return out


def _upright(r, direction):
    """A word's box [x0, y0, x1, y1] turned like the picture is (see render), so that the table's rows run left to
    right whichever way the page is set: the column check only ever looks at x."""
    x0, y0, x1, y1 = r
    box = {(0, -1): (-y1, x0, -y0, x1), (0, 1): (y0, -x1, y1, -x0), (-1, 0): (-x1, -y1, -x0, -y0)}.get(tuple(direction), (x0, y0, x1, y1))
    return [round(v, 1) for v in box]


# ---- the picture -------------------------------------------------------------
def _text_dir(page, rect):
    """Dominant direction (dx, dy) of the text lines in rect, in the displayed frame; (1, 0) is upright."""
    r = (pymupdf.Rect(*rect) * page.derotation_matrix).normalize()
    count = {}
    for blk in page.get_text("dict", clip=r)["blocks"]:
        for line in blk.get("lines", []):
            n = sum(len(s["text"]) for s in line["spans"])
            m = page.rotation_matrix
            v = pymupdf.Point(*line["dir"]) * m - pymupdf.Point(0, 0) * m
            k = (round(v.x), round(v.y))
            count[k] = count.get(k, 0) + n
    return max(count, key=count.get) if count else (1, 0)


def render(pdf_path, job, dpi=DPI):
    """PNG bytes of the job's box, turned so its text runs left to right, at most MAX_PIXELS pixels."""
    with pymupdf.open(str(pdf_path)) as doc:
        drop_typed(doc, job["page"] - 1)
        page = doc[job["page"] - 1]
        r = pymupdf.Rect(*job["box"]) & page.rect
        dx, dy = _text_dir(page, r)
        scale = dpi / 72
        scale = min(scale, 0.99 * math.sqrt(MAX_PIXELS / max(r.width * r.height, 1)), MAX_SIDE / max(r.width, r.height, 1))
        # text running up needs a clockwise quarter turn, down a counter-clockwise one, upside down a half
        turn = {(0, -1): 90, (0, 1): 270, (-1, 0): 180}.get((dx, dy), 0)
        m = pymupdf.Matrix(scale, scale).prerotate(turn)
        return page.get_pixmap(matrix=m, clip=r, alpha=False).tobytes("png")


# ---- the model call ----------------------------------------------------------
_LETTERS = re.compile(r"[^\W\d_]+")


def estimate_tokens(words):
    """Tokens the model needs to write out a table with these text-layer words (strings), by the constants above."""
    total = TOKEN_OVERHEAD
    for w in words:
        runs = _LETTERS.findall(w)
        total += CELL_TOKENS + SYMBOL_TOKENS * (len(w) - sum(map(len, runs))) + LETTER_RUN_TOKENS * len(runs)
    return total


def fits(words):
    """Whether a table with these text-layer words can be written out within MAX_TOKENS."""
    return estimate_tokens(words) <= MAX_TOKENS


def request_body(png, words=None):
    """Chat-completions request for one crop. words (the crop's text-layer words) size max_tokens. It is streamed
    so that a runaway reading can be cut off (degenerate) instead of waited for until the ceiling."""
    # no words at all (a scanned table) says nothing about its size: the estimate would be the bare overhead
    cap = MAX_TOKENS if not words else min(MAX_TOKENS, round(CAP_HEADROOM * estimate_tokens(words)))
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": PROMPT}]}],
            "temperature": 0, "max_tokens": cap, "stream": True}


TAGS = re.compile(r"</?(?:u|b|i|sub|sup)>", re.I)   # emphasis a reader puts on a cell; the content stays
_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def degenerate(text):
    """Whether a reading that is still being written has run away: its last complete rows are all empty (no
    letter or digit in them) or are one and the same line. The queue cuts the request when this turns true."""
    lines = [l.strip() for l in text.split("\n")[:-1] if l.strip()]   # the last piece may be half a row
    tail = lines[-EMPTY_ROWS:]
    if len(tail) == EMPTY_ROWS and not any(re.search(r"[^\W_]", l) for l in tail):
        return True
    tail = lines[-REPEAT_ROWS:]
    return len(tail) == REPEAT_ROWS and len(set(tail)) == 1


def reading_text(reply):
    try:
        text = reply["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return ""
    return text if isinstance(text, str) else ""


class Rows(list):
    """The rows of a reading. `head` is how many of them sit above the separator line (`|---|---|`): the model's own
    word for what the header is. None when it wrote no usable separator."""
    head = None


def parse_reading(reply):
    """-> (rows, None) with rows a list of cell lists (header first, separator line dropped; a `Rows`, which
    remembers how many rows were above the separator), or (None, reason) with reason one of REJECTIONS.
    ragged: the rows must all have the modal cell count, except that at most one row in ten may be one
    cell off (a model that drops a trailing empty cell); the trial's readings that were right were all
    rectangular, and a shifted row ties its numbers to the wrong column names."""
    try:
        choice = reply["choices"][0]
    except (KeyError, IndexError, TypeError):
        return None, "empty"
    if choice.get("finish_reason") in ("length", "degenerate"):   # the second is the queue's own cut, see degenerate()
        return None, choice["finish_reason"]
    text = reading_text(reply)
    if not text.strip():
        return None, "empty"
    rows, head = [], None
    for line in text.split("\n"):
        line = line.strip()
        if not line.startswith("|"):
            continue
        if _SEP.match(line):
            if head is None:
                head = len(rows)
            continue
        cells = [re.sub(r"\s+", " ", TAGS.sub("", c.replace("**", "").replace("<br>", " "))).strip() for c in line.strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None, "not_a_table"
    modal = Counter(len(r) for r in rows).most_common(1)[0][0]
    off = [r for r in rows if len(r) != modal]
    if any(abs(len(r) - modal) > 1 for r in off) or len(off) * 10 > len(rows):
        return None, "ragged"
    out = Rows(r + [""] * (modal - len(r)) for r in rows)
    out.head = head if head and head < len(rows) else None   # a separator first, or last, says nothing
    return out, None


# ---- the number check --------------------------------------------------------
# One normalisation, applied to BOTH sides (the reading, with its LaTeX, and the text layer, with its flattened
# superscripts and glued marks), then one extraction; the check compares what comes out as counts. The digits
# themselves are never touched: a digit more, less or different, a moved decimal point, a dropped or added sign
# (where one is clearly attached), a number copied or lost, is a different number.
#   _normalise: unicode super- and subscript digits become '^{..}' / '_{..}' (a '⁻' inside keeps its minus), minus
#     look-alikes (U+2212, hyphens, dashes) become '-', '\,' or '{,}' between digits becomes ',', and LaTeX markup
#     ('$', braces, '_', '\command') becomes a boundary mark that separates numbers and is looked through when a sign
#     is attached to its number ('$-$26.4', '-\frac{1}{2}'); '^' becomes a mark that makes a following sign a real one.
#     '$' and '{}' between two digits with no space are dropped ('$1$$2$' and '1{}2' display 12). '\frac{a}{b}' is written
#     a/b first, and a slash glued between two numbers makes one key ('1/2'; '2/1' is another), so the order of a
#     fraction counts when the layer prints it as one word.
#   _items: a number is a digit run with an optional decimal point (and an exponent 'e-4'), wherever it sits: a letter,
#     a relation or a bracket next to it neither hides it nor merges two ('D1', 't=27', '>.99', '[50,100)', '1′′').
#     A '+' or '-' is part of the number unless a digit, '.', ')' or ']' precedes it ('10-13', '1.2-0.5', '2+18' are
#     separate unsigned numbers, a range; '-3', '(-3)', 'x=-3', 'a-0.5', '10^{-13}' carry their sign: a sign glued to a
#     letter is one, so a reading that drops it is refused). A leading dot is a zero ('.5'), unless a letter or digit
#     precedes it ('Fig.5' is a 5). '%' is not part of a number. Thousands separators merge ('1,234' is 1234).
# The few forms that cannot be told apart by looking at one side are settled by `_settle`, on counts, and only when
# the plain reading would leave both sides with a number the other lacks: a comma list inside brackets written without
# spaces ('[50,100)', '(3,4)'; a comma between decimals outside brackets, '12.2,32.3', is no list: two cells glued
# together), a thousands group the reading writes with a space or LaTeX gap inside one cell ('1 234' against the layer's
# '1,234'; two cells '1' and '234' are not that, and a reading's '1,234' is never split to fit separate words, since
# the check cannot see that the words are neighbours), a fraction written with spaces ('1 / 2' against '1/2'), and an
# exponent the PDF flattened ('10^{22}' against the word '1022', '10^{-13}' against '10-13'; the pairs come from the
# reading's own '^'). The column check takes the numbers of a cell and of a word from the same settled view.
# One count rule is relaxed, for numbers glued to letters in the reading ('K@5', 'Model3', '$M=10$': a label, not a
# value): a column header the PDF prints once over several columns is written over each of them, so a word with a
# number in it ('K@5') may be written more often than the layer prints that very word, as often as it is written
# beyond that and no more; a plain value, and a word the layer does not print, are counted exactly.
_SUPER = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789"))
_SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
_SUPER_RUN = re.compile("([⁺⁻]?)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)")
_SUB_RUN = re.compile("([₊₋]?)([₀₁₂₃₄₅₆₇₈₉]+)")
_MINUS = str.maketrans({c: "-" for c in "−‐‑‒–⁃﹣－"})
_THIN = re.compile(r"(?<=\d)(?:\\[,;:]|\\ |\{,\})(?=\d)")     # LaTeX spacing between digit groups
_MARK = re.compile(r"\\[a-zA-Z]+|\\[^\w]|[${}_\\]")      # a backslash never takes a digit or letter with it
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_GLUE = re.compile(r"(?<=\d)(?:\$|\{\})+(?=\d)")                 # markup that sits between two digits shows nothing
_NUM = re.compile(r"(?:([-+])\x00*)?(\.\d+|\d+(?:[.,]\d+)*)([eE][-+]?\d+)?(?:/(\d+(?:\.\d+)?))?")
_EXPONENT = re.compile(r"(\d+(?:\.\d+)?)\s*\x01\x00*\s*([-+]?)\x00*\s*(\d+)")
MARKUP = re.compile(r"\\[a-zA-Z]+|[${}^_]")
THOUSANDS = re.compile(r"^(\d{1,3})((?:,\d{3})+)(\.\d+)?$")


def _normalise(text):
    t = _FRAC.sub(lambda m: m.group(1).strip() + "/" + m.group(2).strip(), text.replace("\\%", "%"))
    t = _SUPER_RUN.sub(lambda m: "^{" + {"⁺": "+", "⁻": "-"}.get(m.group(1), "") + "".join(_SUPER[c] for c in m.group(2)) + "}", t)
    t = _SUB_RUN.sub(lambda m: "_{" + {"₊": "+", "₋": "-"}.get(m.group(1), "") + "".join(_SUB[c] for c in m.group(2)) + "}", t)
    t = _THIN.sub(",", t.translate(_MINUS))
    return _MARK.sub("\x00", _GLUE.sub("", t)).replace("^", "\x01")


def _tokens(t):
    """[(key, alt, start, end, label)] of a normalised string. alt is the other way to count a comma list inside
    brackets or a fraction glued between two numbers (None otherwise); label is (the word the number sits in,
    whether it is the word's first number) when the word has a letter, None for a plain value."""
    out, last = [], None
    for m in _NUM.finditer(t):
        sign, num, exp, den = m.group(1) or "", m.group(2), m.group(3) or "", m.group(4)
        before = t[:m.start()].rstrip("\x00")
        if sign and before and before[-1] != "\x01" and (before[-1].isdigit() or before[-1] in ".)]"):
            sign = ""                                     # a range dash between two numbers, not a sign
        if num[0] == ".":
            if not m.group(1) and m.start() and t[m.start() - 1].isalnum():
                num = num[1:]                              # 'Fig.5': the dot is a stop
            else:
                num = "0" + num
        parts, alt = num.split(","), None
        if len(parts) > 1:
            if t[m.end():].lstrip("\x00")[:1] in (")", "]") and before[-1:] in ("(", "["):
                alt = [sign + parts[0]] + parts[1:]
            th = THOUSANDS.match(num)
            if th:
                num = th.group(1) + th.group(2).replace(",", "") + (th.group(3) or "")
        key = sign + num + exp
        if den:
            alt, key = [key, den], key + "/" + den
        a, b = m.start(), m.end()
        while a and not t[a - 1].isspace():
            a -= 1
        while b < len(t) and not t[b].isspace():
            b += 1
        label = (t[a:b].replace("\x00", "").replace("\x01", ""), a != last) if any(c.isalpha() for c in t[a:b]) else None
        out.append((key, None if exp and not den else alt, m.start(), m.end(), label))
        last = a
    return out


def _spaced_group(t, toks, i):
    """How many numbers from toks[i] on form one thousands-grouped number written with single spaces ('1 234',
    '12 345 678'): 0 for none. Only inside one string, so two cells '1' and '234' are never one number."""
    if not re.fullmatch(r"[-+]?\d{1,3}", toks[i][0]) or toks[i][1] or toks[i][4]:
        return 0
    n = 1
    while (i + n < len(toks) and re.fullmatch(r"\d{3}", toks[i + n][0]) and not toks[i + n][4]
           and t[toks[i + n - 1][3]:toks[i + n][2]] == " "):
        n += 1
    return n if n > 1 else 0


def _items(text, exponents=()):
    """[(numbers, alt, label)] of a string: the numbers it prints (normally one), the other count it may have, and
    the word it sits in when that has a letter (a label number, see above; None for a value). With
    `exponents` ((base, sign, exponent) of the other side's '^') a flattened exponent is such a case too: the word
    '1022' against base 10, exponent 22; '10-13' against base 10, exponent -13."""
    t = _normalise(text)
    toks = _tokens(t)
    items, i = [], 0
    while i < len(toks):
        key, alt, _, end, label = toks[i]
        run = _spaced_group(t, toks, i)
        if run:   # '1 234' in one string: the PDF may print it '1,234'
            keys = [toks[k][0] for k in range(i, i + run)]
            items.append((keys, ["".join(keys)], None))
            i += run
            continue
        for base, sign, exp in exponents:
            if not sign and key == base + exp and not alt:
                items.append(([key], [base, exp], None))
                break
            if (sign == "-" and key == base and i + 1 < len(toks) and toks[i + 1][0] == exp
                    and t[end:toks[i + 1][2] + 1] == "-"):    # the next number's own match starts at the hyphen
                items.append(([key, exp], [base, "-" + exp], None))
                i += 1
                break
        else:
            items.append(([key], alt, label))
        i += 1
    return items


def numbers(text):
    """The numbers a string prints, one key each, by the normalisation above. Tolerated, because they are not
    different numbers: how a sign, a relation, a letter or a bracket is written around the digits, unicode and
    LaTeX forms of a minus, an exponent, a fraction or a thousands gap, a percent sign, thousands separators, a
    range written 'a-b' (both ends are numbers). Anything else, a digit more or less, is a different number."""
    return [n for nums, _, _ in _items(text) for n in nums]


def _exponents(text):
    """(base, sign, exponent) of every 'base^exponent' the string writes."""
    return [(b, s if s == "-" else "", e) for b, s, e in _EXPONENT.findall(_normalise(text))]


def _within(a, b):
    return not (a - b)


def _settle(read_items, layer_items):
    """(read, layer, read_use, layer_use): the two Counters of numbers once each ambiguous item is counted the way
    that fits the other side, and the numbers each item stands for in that view (parallel to the item lists). An item
    is switched to its alternative only when its plain numbers are ones the other side lacks and the alternative's are
    ones that side has and this one lacks, so a switch only ever pairs off leftovers, one for one."""
    read = Counter(n for nums, _, _ in read_items for n in nums)
    layer = Counter(n for nums, _, _ in layer_items for n in nums)
    read_use, layer_use = [nums for nums, _, _ in read_items], [nums for nums, _, _ in layer_items]
    for items, use, mine, other in ((layer_items, layer_use, layer, read), (read_items, read_use, read, layer)):
        for k, (nums, alt, _) in enumerate(items):
            if alt is None:
                continue
            lose, gain = Counter(nums) - Counter(alt), Counter(alt) - Counter(nums)
            if gain and _within(lose, mine - other) and _within(gain, other - mine):
                mine.subtract(lose)
                mine.update(gain)
                mine += Counter()
                use[k] = alt
    return read, layer, read_use, layer_use


def _all_items(rows, words):
    """(read_at, read_items, layer_at, layer_items): the items of every cell of the reading and of every word of the
    layer, with the (row, column) and the word index each came from. The one place both checks take their numbers from."""
    exponents = [e for r in rows for c in r for e in _exponents(c)]
    read_at, read_items, layer_at, layer_items = [], [], [], []
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            for item in _items(cell):
                read_at.append((ri, ci))
                read_items.append(item)
    for wi, word in enumerate(words):
        for item in _items(word, exponents):
            layer_at.append(wi)
            layer_items.append(item)
    return read_at, read_items, layer_at, layer_items


def check_numbers(rows, words):
    """Compare the reading's numbers with the crop's text layer.
    {"checked": False} when the crop has no text layer (a table that is a picture); else
    {"checked": True, "unverified": numbers of the reading found more often than the layer prints them,
     "missing": numbers of the layer (as often as printed) the reading does not have, "layer": count}."""
    if not words:
        return {"checked": False, "unverified": [], "missing": [], "layer": 0}
    _, read_items, _, layer_items = _all_items(rows, words)
    read, layer, _, _ = _settle(read_items, layer_items)
    written, printed, inside = Counter(), Counter(), {}
    for items, count in ((read_items, written), (layer_items, printed)):
        for nums, _, label in items:
            if label:
                count[label[0]] += label[1]
                if count is written:
                    inside.setdefault(label[0], Counter()).update(nums)
    excused = Counter()
    for word, k in written.items():
        if printed[word] and k > printed[word]:   # the layer prints this very word, the reading writes it more often
            for n, m in inside[word].items():
                excused[n] += (k - printed[word]) * (m // k)
    extra = read - layer
    for n in extra:
        extra[n] -= min(extra[n], excused[n])
    return {"checked": True,
            "unverified": sorted((+extra).elements()),
            "missing": sorted((layer - read).elements()),
            "layer": sum(layer.values())}


# ---- the column check --------------------------------------------------------
# A reading can have every number right and still put some under the wrong column name: a value the PDF prints
# across two columns written into the first of them, or four numbers from four columns written into one cell.
# The words of the text layer have positions, so each number of the reading is matched to its word (the reading is
# in row order, so is the layer) and the columns of the reading are compared with where the numbers really sit.
MIN_SHIFTED = 2     # cells out of place before the reading is rejected: one can be a word matched to its twin
MIN_COLUMN = 3      # cells a reading column needs to count as a reference for where its numbers sit
MAX_ALIGN = 4_000_000   # reading numbers times layer numbers; a bigger table is not checked (no evidence, not a rejection)
MAX_TWINS = 6           # equal words a cell's number may have and still be tried against the other places
MAX_CELL_WORK = 1000    # steps of the twin search one cell may take: every candidate looked at counts, taken or not
MAX_WORK = 50_000       # steps of all the twin searches of one reading; the rest of check_columns is bounded by MAX_ALIGN
_LETTER = re.compile(r"[^\W\d_]")


class _Work:
    """The steps the twin search may still take (`left`) and has taken (`spent`) in one check_columns call."""
    def __init__(self, left):
        self.left, self.spent = left, 0


def _layer_numbers(words, spans, nums):
    """[(number, span, line)] for every number of the layer in reading order: the lines top to bottom (words whose
    centres are within half a text height share a line), each line left to right. nums[i] is the numbers of word i."""
    heights = sorted(s[3] - s[1] for s in spans)
    half = heights[len(heights) // 2] / 2
    lines = []
    for i in sorted(range(len(spans)), key=lambda i: spans[i][1] + spans[i][3]):
        y = (spans[i][1] + spans[i][3]) / 2
        if lines and abs(y - lines[-1][0]) <= half:
            lines[-1][1].append(i)
        else:
            lines.append((y, [i]))
    return [(n, spans[i], k) for k, (_, line) in enumerate(lines) for i in sorted(line, key=lambda i: spans[i][0]) for n in nums[i]]


def _align(read, layer):
    """{index in read: index in layer} for the longest run of equal numbers the two share in the same order."""
    n, m = len(read), len(layer)
    if n * m > MAX_ALIGN:
        return {}
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = best[i + 1][j + 1] + 1 if read[i] == layer[j] else max(best[i + 1][j], best[i][j + 1])
    out, i, j = {}, 0, 0
    while i < n and j < m:
        if read[i] == layer[j]:
            out[i] = j
            i, j = i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def _median(v):
    v = sorted(v)
    return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2


def _out_of_place(sp, ci, typical):
    """Whether a cell whose numbers sit at the spans `sp` is out of place in column ci (see check_columns)."""
    left, right = min(s[0] for s in sp), max(s[2] for s in sp)
    own = typical[ci]
    others = {cj: t for cj, t in typical.items() if cj != ci}
    if others:
        dist = lambda t: abs((left + right - t[0] - t[1]) / 2)   # noqa: E731
        if min(map(dist, others.values())) <= dist(own) and min(right, own[1]) - max(left, own[0]) <= 0:
            return True
    return len(sp) > 1 and any(min(s[2], t[1]) - max(s[0], t[0]) > 0.5 * (s[2] - s[0]) for s in sp for t in others.values())


def _could_be_in_place(idx, ri, ci, al, read, where, layer, typical, trusted, work):
    """Whether the cell's numbers (reading indexes idx) have an equal twin in the layer that would put the cell in place.
    The twins looked at are only those the reading's order allows (between the matches of the numbers before and after
    the cell, leaving out the numbers of cells that are themselves out of place: they may be twin-matched too) and,
    when the other numbers of the cell's row sit on known lines, on those lines. A cell that two equal words could be
    matched to is not evidence of a shift. Too many twins to try, or more steps than `work` allows: not excused."""
    matched = sorted(i for i in al if i in trusted)
    lo = max([al[i] for i in matched if i < idx[0]], default=-1)
    hi = min([al[i] for i in matched if i > idx[-1]], default=len(layer))
    lines = {layer[al[i]][2] for i in matched if where[i][0] == ri and where[i][1] != ci}
    options = []
    for i in idx:
        options.append([j for j in range(lo + 1, hi) if layer[j][0] == read[i] and (not lines or layer[j][2] in lines)])
        if not options[-1] or len(options[-1]) > MAX_TWINS:
            return False
    # Depth-first over the picks that increase (the reading's order); every candidate looked at is a step, so the
    # search ends after `limit` steps whatever the cell holds (the product of the options is never built).
    limit = min(work.left, MAX_CELL_WORK)
    steps, pick, walk = 0, [], [iter(options[0])]
    found = False
    while walk and not found:
        for j in walk[-1]:
            steps += 1
            if steps > limit:
                walk = []
                break
            if pick and j <= pick[-1]:
                continue
            pick.append(j)
            if len(pick) < len(options):
                walk.append(iter(options[len(pick)]))
                break
            found = not _out_of_place([layer[k][1] for k in pick], ci, typical)
            if found:
                break
            pick.pop()
        else:
            walk.pop()
            if pick:
                pick.pop()
    work.left -= min(steps, limit)
    work.spent += min(steps, limit)
    return found


def _matched(rows, words, spans):
    """(read, where, layer, al): the numbers of the reading's plain-value cells in row order (`where` the (row, column) of
    each), the numbers of the layer with their word's box and line (`_layer_numbers`), and which layer number each reading
    number is matched to (`_align`: {index in read: index in layer})."""
    read_at, read_items, layer_at, layer_items = _all_items(rows, words)
    _, _, read_use, layer_use = _settle(read_items, layer_items)
    in_word = [[] for _ in words]
    for wi, nums in zip(layer_at, layer_use):
        in_word[wi].extend(nums)
    layer = _layer_numbers(words, spans, in_word)
    plain = {}
    read, where = [], []
    for (ri, ci), nums in zip(read_at, read_use):
        if plain.setdefault((ri, ci), not _LETTER.search(MARKUP.sub(" ", rows[ri][ci]))):
            read.extend(nums)
            where.extend([(ri, ci)] * len(nums))
    return read, where, layer, _align(read, [n for n, _, _ in layer])


def check_columns(rows, words, spans, work=None):
    """The cells (row, column) of the reading whose numbers sit where the PDF keeps another column's numbers.
    Only cells of plain values count (no letters in them: a header's words say nothing about where its numbers are).
    Each column of the reading gets a typical place, the median of its cells' left and right edges; then
    - a cell is out of place when its centre is no nearer to its own typical centre than to another column's, and it
      does not overlap its own typical place at all (a value printed across two columns, put in one of them);
    - a cell with several numbers is out of place when one of them sits over another column's typical place (the
      numbers of one cell must not come from separate columns; a value with its error or interval does not, it
      sits in its own column's place in every row);
    - a cell is never out of place when an equal number of the layer, in the order the reading allows and on the
      row's own lines, would put it in place: with many repeated small numbers the match to a word is a guess.
    The numbers are the ones the number check settles on (`_settle`: a cell the check counts as two numbers is two
    here), so the two cannot disagree about what a cell holds. The gap between columns is the tolerance, nothing is
    set per table. [] when the layer has no positions. The work is bounded: the alignment by MAX_ALIGN, the twin
    searches by MAX_CELL_WORK each and MAX_WORK together (`work`, a _Work, lets a test read the count)."""
    if not words or len(spans) != len(words):
        return []
    work = work or _Work(MAX_WORK)
    read, where, layer, al = _matched(rows, words, spans)
    cells = {}
    for i in sorted(al):
        cells.setdefault(where[i], []).append(i)
    column = {}
    for (ri, ci), idx in cells.items():
        sp = [layer[al[i]][1] for i in idx]
        column.setdefault(ci, []).append((min(s[0] for s in sp), max(s[2] for s in sp)))
    typical = {ci: (_median(a for a, _ in v), _median(b for _, b in v)) for ci, v in column.items() if len(v) >= MIN_COLUMN}
    off = [(ri, ci) for (ri, ci), idx in cells.items() if ci in typical and _out_of_place([layer[al[i]][1] for i in idx], ci, typical)]
    trusted = {i for cell, idx in cells.items() if cell not in off for i in idx}
    return sorted(c for c in off if not _could_be_in_place(cells[c], *c, al, read, where, layer, typical, trusted, work))


# ---- the header check --------------------------------------------------------
# A reading can have every number right and still drop the words above them: two column groups with the same
# sub-column names come out with two columns of one name when the group names are left out, where the parser kept
# the group in the name. The text layer has the words of the header area (above the first row the reading's first
# data row is matched to, by the numbers: `_matched`); a word of three letters or more of that area that the
# reading's rows above that row do not have is a lost header word. Both sides are written in one plain form: NFKC (a
# ligature is its letters), lower case, split at everything that is not a letter or digit, a word hyphenated at the
# end of a line joined with its continuation. Allowed for, and no more: a word the layer garbled (more than half of
# its letters not ASCII) and a word the reading has with a character or two different (HEADER_EDITS). Switched off by
# CHECK_LOST_HEADER, which is off by default.
# Not bounded yet: `_present` runs `_differ` (the product of two word lengths) for every word of the header area against
# every word of the reading, and `_header_units` looks through the whole area for each hyphenated word, so the work
# grows with the square of the words and a crop full of text has no limit (the column check's twin search has
# MAX_WORK). A work bound must be added before this is switched on, because it would run under the question lock.
CHECK_LOST_HEADER = False   # off: measured on unseen papers it rejected 4 bad and 10 good readings (see DECISIONS.md)
HEADER_MIN_LETTERS = 3
HEADER_EDITS = ((8, 2), (4, 1))    # a word of at least this many letters may differ by this many characters
HYPHENS = "-\u2010\u2011\u00ad"


def _pieces(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _differ(a, b, limit):
    """Whether a and b are within `limit` single-character edits (insert, delete, change) of each other."""
    if abs(len(a) - len(b)) > limit:
        return False
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1] <= limit


def _present(piece, tokens, stem=False):
    if piece in tokens or (stem and any(t.startswith(piece) for t in tokens)):
        return True
    limit = next((n for size, n in HEADER_EDITS if len(piece) >= size), 0)
    return bool(limit) and any(_differ(piece, t, limit) for t in tokens)


def _header_units(words, spans, area):
    """The words of the header area as text, a word hyphenated at the end of a line joined with the word of the next
    line under it; [(text, stem)] where stem says no continuation was found (only its start can be looked for)."""
    used, out = set(), []
    for k in sorted(area, key=lambda k: (spans[k][1], spans[k][0])):
        if k in used:
            continue
        text = words[k].strip()
        if text[-1:] in HYPHENS and len(text) > 1:
            h = spans[k][3] - spans[k][1]
            below = [c for c in area if c not in used and c != k and 0.5 * h < (spans[c][1] + spans[c][3]) / 2 - (spans[k][1] + spans[k][3]) / 2 < 2 * h
                     and spans[c][0] < spans[k][2] and spans[c][2] > spans[k][0]]
            if below:
                nxt = min(below, key=lambda c: spans[c][1])
                used.add(nxt)
                out.append((text[:-1] + words[nxt].strip(), False))
            else:
                out.append((text[:-1], True))
        else:
            out.append((text, False))
    return out


def lost_header(rows, words, spans, anywhere=False):
    """The header-area words of the layer (see above) that the reading lacks: [] when it has them all, and when there is
    no evidence (no positions, or no number of the reading's data rows found in the layer to say where the header ends).
    The reading's words are those of the rows above the first matched data row, or of every row with `anywhere`."""
    if not words or len(spans) != len(words):
        return []
    read, where, layer, al = _matched(rows, words, spans)
    head = getattr(rows, "head", None) or 1
    first = [i for i in al if where[i][0] >= head]
    if not first:
        return []
    row = min(where[i][0] for i in first)
    top = min(layer[al[i]][1][1] for i in first if where[i][0] == row)
    area = [k for k in range(len(words)) if (spans[k][1] + spans[k][3]) / 2 < top]
    tokens = {p for r in (rows if anywhere else rows[:row]) for c in r for p in _pieces(c)}
    missing = []
    for text, stem in _header_units(words, spans, area):
        for piece in _pieces(text):
            letters = [c for c in piece if c.isalpha()]
            if (len(letters) >= HEADER_MIN_LETTERS and sum(c.isascii() for c in letters) * 2 >= len(letters)
                    and not _present(piece, tokens, stem)):
                missing.append(piece)
    return sorted(set(missing))


# ---- the decision ------------------------------------------------------------
# A cell that wraps over several lines is sometimes written by the model as a row of its own under the row it belongs
# to. Such a continuation row has no label (its first cell is empty), only a few cells (at most CONTINUATION_SHARE of
# the others, and at least one), each of them under a cell of the row above that has text (a wrapped cell's first line
# is never empty) and is not a value under a value (two series, not two lines of one cell: a cell that starts with a
# digit, a sign or a decimal point under one that does is a value of its own, whatever follows it, '13.1 ± 0.2' under
# '12.5 ± 0.3' included). A group heading (its label filled, the others empty) is never one, nor is a row under a
# group heading or the header.
CONTINUATION_SHARE = 1 / 3
_VALUE_START = re.compile(r"[\d+\-\u2212.]")


def _continues(above, row):
    cells = [c for c in range(1, len(row)) if row[c].strip()]
    if row[0].strip() or not cells or len(cells) > max(1, int(CONTINUATION_SHARE * (len(row) - 1))):
        return False
    if sum(1 for c in above if c.strip()) < 2:    # the row above is a group heading (or empty), not a row of values
        return False
    return all(above[c].strip() and not (_VALUE_START.match(row[c].strip()) and _VALUE_START.match(above[c].strip()))
               for c in cells)


def _merge_continuations(rows, first=0):
    """The rows with every continuation row folded into the row above it, cell by cell, joined with a space. The first
    `first` rows are never folded (when the header is not known, the second row may be a second header row). The rows
    are padded to the longest first: a reading may have one row a cell longer than the rest, and `_continues` reads
    the row above at every cell the row fills."""
    width = max((len(r) for r in rows), default=0)
    out = []
    for i, row in enumerate(rows):
        row = [c.strip() for c in row] + [""] * (width - len(row))
        if i >= first and out and _continues(out[-1], row):
            out[-1] = [f"{a} {b}" if b else a for a, b in zip(out[-1], row)]
        else:
            out.append(row)
    return out


MAX_HEADER_ROWS = 4    # as the parser's own guess: a header is never taller than this


def _repeated_groups(head):
    """The column runs of a group header written with the group's name repeated over each column it spans (the same
    non-empty value in neighbouring cells after the first), instead of left empty."""
    runs = []
    for row in head:
        run = []
        for c in range(1, len(row) + 1):
            if run and c < len(row) and row[c] and row[c] == row[run[-1]]:
                run.append(c)
                continue
            if len(run) > 1:
                runs.append(run)
            run = [c] if c < len(row) and row[c] else []
    return runs


def _below_separator(head, data, grouped):
    """How many rows at the top of `data` are really header rows. A markdown table has one header line above its
    separator, so a table with two header rows (groups of columns over their sub-columns) is written with the second
    below it. Those rows are the ones between the separator and the first row with a number in a column after the
    first, and only when the reading has such a row at all: an all-text table has nothing to say where its header
    ends, so its header is what is above the separator. A row with one value only is a group heading, data.
    A row with text in its label cell is a second header row only when the header above is a group header (`grouped`:
    a cell after the first is empty, a group spanning its columns or a title over the whole table) and does not name
    the label column yet: the column's name is written once, so a second label is a row's name, and the first data
    rows of a table of words (flags, yes and no) are not column names. A row with no label (a sub-header, a row of
    units) is a header row as before. A header that repeats a group's name over its columns (`_repeated_groups`) is
    a group header too, and there a labelled row is a header row even though the header names the label column, when
    its cells under every repeated group are all filled and differ from each other: sub-column names tell the columns
    of a group apart, a row of yes and no does not."""
    first = next((i for i, r in enumerate(data) if any(is_number(c) for c in r[1:])), None)
    named = any(r[0] and any(r[1:]) for r in head)
    runs = _repeated_groups(head)
    n = 0
    while (first is not None and n < first and len(head) + n < MAX_HEADER_ROWS and n < len(data) - 1
           and len({c for c in data[n] if c}) > 1):
        if data[n][0]:
            sub = runs and all(len({data[n][c] for c in run}) == len(run) and all(data[n][c] for c in run)
                               for run in runs)
            if not (sub or (grouped and not named)):
                break
            named = True
        n += 1
    return n


def _written(head_rows, data_rows):
    """The parser's table text (pdfparse.table_text) for a table whose header rows are known: the rows above the
    separator are the header, and so are the text-only rows right below it (`_below_separator`); the rest is data.
    table_text has to guess where the header ends, which a reading mostly does not need (it took data rows of an
    all-text table for column names, and a second header row for data), so its second half is written out here with the
    header given; the row shape is the same, a lone value is a '[group]' of the rows below it. Unlike table_text, no
    cell of the reading is dropped: a lone value in a row with no label that starts like a number is a value, so a row
    is written for it; group rows that follow each other are all kept (joined with ' / '); a group row with no row
    after it is written as a row. None when either part is empty (the caller then lets table_text decide)."""
    head = [r for r in ([cell_text(c) for c in row] for row in head_rows) if any(r)]
    data = [r for r in ([cell_text(c) for c in row] for row in data_rows) if any(r)]
    if not head or not data:
        return None
    grouped = any(not c for r in head for c in r[1:])
    width = max(len(r) for r in head + data)
    head = [r + [""] * (width - len(r)) for r in head]
    data = _merge_continuations([r + [""] * (width - len(r)) for r in data])
    extra = _below_separator(head, data, grouped)
    head, data = head + data[:extra], data[extra:]
    for row in head[:-1]:                          # a group header spans the columns to its right
        for c in range(2, width):
            if not row[c] and row[c - 1]:
                row[c] = row[c - 1]
    names = [" / ".join(dict.fromkeys(row[c] for row in head if row[c])) for c in range(width)]
    lines, group, waiting = [], "", []
    for row in data:
        filled = [(h, v) for h, v in zip(names, row) if v]
        pairs = "; ".join(f"{h} = {v}" if h else v for h, v in filled)
        lone = len({v for _, v in filled}) == 1 and not (not row[0] and _VALUE_START.match(filled[0][1]))
        if lone:                                   # a lone value is a group label such as "Trained"
            if waiting:                            # right after another one: both stay, the group is "A / B"
                group = f"{group} / {filled[0][1]}"
            else:
                group = filled[0][1]
            waiting.append(f"{ROW}{pairs}")
            continue
        waiting = []
        lines.append(f"{ROW}[{group}] {pairs}" if group else f"{ROW}{pairs}")
    return "\n".join(lines + waiting)


def to_block_text(rows):
    """The reading as the parser writes a table block: '- Col = value; Col = value' lines, a lone value
    row as the '[group]' of the rows after it, a continuation row (see `_continues`) part of the row above it. A reading that has its separator line has its header rows
    (those above it) and is written by `_written`; one without it goes through the parser's own function,
    which finds the header rows itself. Either way nothing downstream sees a difference in shape."""
    head = getattr(rows, "head", None)
    if head:
        text = _written(rows[:head], rows[head:])
        if text is not None:
            return text
    return table_text(_merge_continuations(rows, 2))


def _norm(text):
    return [" ".join(l.split()) for l in (text or "").split("\n") if l.strip()]


def decide(parser_block, rows, check, rejected=None):
    """-> {"status", "text", "reason", "unverified", "missing"}; the text is what the table block keeps.
    rows/check are None when the reading was rejected (`rejected` = its reason).
    kept: parser text stays. replaced: reading used, every number in it is in the text layer, it loses
    at most MAX_LOST of the layer's numbers (trial: right readings lost none; a cut crop lost its last
    row's numbers, which this catches) and its values are under the right names (shifted_columns). same: they agree line for line. unchecked: no text layer, reading
    used and flagged."""
    old = (parser_block or {}).get("text") or ""
    out = {"status": "kept", "text": old, "reason": rejected, "unverified": [], "missing": []}
    if rows is None:
        out["reason"] = rejected or "empty"
        return out
    new = to_block_text(rows)
    if not new:
        out["reason"] = "empty"
        return out
    out["unverified"], out["missing"] = check["unverified"], check["missing"]
    if not check["checked"]:
        same = _norm(new) == _norm(old)
        return {**out, "status": "same" if same else "unchecked", "text": old if same else new, "reason": None if same else "no_text_layer"}
    if check["unverified"]:
        out["reason"] = "unverified_numbers"
        return out
    if check["layer"] and len(check["missing"]) / check["layer"] > MAX_LOST:
        out["reason"] = "lost_numbers"
        return out
    if _norm(new) == _norm(old):
        return {**out, "status": "same", "reason": None}
    # Values under the wrong names: the columns of the reading are not the PDF's (check_columns).
    if len(check.get("shifted") or ()) >= MIN_SHIFTED:
        out["reason"] = "shifted_columns"
        return out
    if CHECK_LOST_HEADER and check.get("lost_header"):   # words of the header area that the reading left out (lost_header)
        out["reason"] = "lost_header"
        return out
    return {**out, "status": "replaced", "text": new, "reason": None}


SHARED_ROWS = "(the rows of this table are in the table above)"


def shared_record(job, root):
    """The record of a table block that shares its picture with an earlier one (job["shares"]), made from the record of
    that earlier block, which holds the reading of the whole picture. When that reading is in the paper's text
    (replaced, same or unchecked) the rows are there once and this block says so: status `merged`, a one-line pointer
    for its text. Otherwise the reading was not accepted, and this block keeps the parser's text as the other one does."""
    base = {"block": job["block"], "raw": "", "fallback": job["fallback"], "seconds": 0, "unverified": [], "missing": []}
    if root["status"] in ("replaced", "same", "unchecked"):
        return {**base, "status": "merged", "text": SHARED_ROWS, "reason": "shared_picture"}
    return {**base, "status": "kept", "text": job["text"], "reason": root["reason"]}


def read_one(job, png, post):
    """One table: ask, parse, check, decide. post(body) -> reply json; its exceptions propagate (the queue
    decides about retries) and nothing is recorded. Returns the record the Store keeps."""
    t = time.monotonic()
    reply = post(request_body(png, job["words"]))
    seconds = round(time.monotonic() - t, 1)
    rows, rejected = parse_reading(reply)
    check = check_numbers(rows, job["words"]) if rows else None
    if check and check["checked"]:
        check["shifted"] = check_columns(rows, job["words"], job.get("spans") or [])
        if CHECK_LOST_HEADER:
            check["lost_header"] = lost_header(rows, job["words"], job.get("spans") or [])
    d = decide({"text": job["text"]}, rows, check, rejected)
    return {**d, "block": job["block"], "raw": reading_text(reply)[:MAX_RAW], "fallback": job["fallback"], "seconds": seconds}


# ---- the cache ---------------------------------------------------------------
def reader_version(model_identity):
    """Short id of everything a stored reading depends on: prompt, rules, and the model."""
    h = hashlib.sha256()
    for part in (PROMPT, str(RULES_VERSION), str(model_identity)):
        h.update(part.encode() + b"\0")
    return h.hexdigest()[:16]


def _v1(db):
    db.execute("""CREATE TABLE readings (
        paper TEXT NOT NULL,
        block TEXT NOT NULL,
        version TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('same', 'replaced', 'kept', 'unchecked')),
        text TEXT NOT NULL,
        raw TEXT NOT NULL,
        reason TEXT,
        unverified TEXT NOT NULL DEFAULT '[]',
        missing TEXT NOT NULL DEFAULT '[]',
        fallback INTEGER NOT NULL DEFAULT 0,
        seconds REAL NOT NULL DEFAULT 0,
        created TEXT NOT NULL,
        PRIMARY KEY (paper, block, version)
    )""")


def _v2(db):
    # the hash of the block a reading was made for (block_hash); a row from before has '' and never matches
    db.execute("ALTER TABLE readings ADD COLUMN jobhash TEXT NOT NULL DEFAULT ''")


def _v3(db):
    # a new status, `merged` (a table block that shares its picture with an earlier one): the CHECK has to change, so the table is rebuilt
    cols = "paper, block, version, status, text, raw, reason, unverified, missing, fallback, seconds, created, jobhash"
    db.execute("""CREATE TABLE readings_new (
        paper TEXT NOT NULL,
        block TEXT NOT NULL,
        version TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('same', 'replaced', 'kept', 'unchecked', 'merged')),
        text TEXT NOT NULL,
        raw TEXT NOT NULL,
        reason TEXT,
        unverified TEXT NOT NULL DEFAULT '[]',
        missing TEXT NOT NULL DEFAULT '[]',
        fallback INTEGER NOT NULL DEFAULT 0,
        seconds REAL NOT NULL DEFAULT 0,
        created TEXT NOT NULL,
        jobhash TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (paper, block, version)
    )""")
    db.execute(f"INSERT INTO readings_new ({cols}) SELECT {cols} FROM readings")
    db.execute("DROP TABLE readings")
    db.execute("ALTER TABLE readings_new RENAME TO readings")


MIGRATIONS = [_v1, _v2, _v3]


def _ids(pid, blocks=(), version=None):
    if not isinstance(pid, str) or not ID_RX.fullmatch(pid) or ".." in pid:
        raise ValueError("bad paper id")
    if any(not isinstance(b, str) or not BLOCK_RX.fullmatch(b) for b in blocks):
        raise ValueError("bad block id")
    if version is not None and not (isinstance(version, str) and VERSION_RX.fullmatch(version)):
        raise ValueError("bad reader version")


class Store:
    """Readings of tables, one row per (paper, block, reader version). Only a cache: a file that cannot be
    read, or was written by a newer version, is moved aside (tables.db.corrupt) and started again."""

    def __init__(self, path):
        self.path = Path(path)
        self.recovered = None
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.db = self._open()
        except sqlite3.DatabaseError as e:
            if not self.path.exists():
                raise
            self.recovered = str(e)
            self._move_aside()
            self.db = self._open()

    def _open(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)   # never readable by others, not even briefly
        os.close(fd)
        os.chmod(self.path, 0o600)
        db = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            have = db.execute("PRAGMA user_version").fetchone()[0]
            if have > len(MIGRATIONS):
                raise sqlite3.DatabaseError("file written by a newer version")
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("the database failed its integrity check")
            db.execute("PRAGMA journal_mode = WAL")
            for step in range(have, len(MIGRATIONS)):
                db.execute("BEGIN IMMEDIATE")
                try:
                    MIGRATIONS[step](db)
                    db.execute(f"PRAGMA user_version = {step + 1}")
                except BaseException:
                    db.execute("ROLLBACK")
                    raise
                db.execute("COMMIT")
        except BaseException:
            db.close()
            raise
        return db

    def _move_aside(self):
        os.replace(self.path, self.path.with_name(self.path.name + ".corrupt"))   # one copy; a cache is rebuilt
        for suffix in ("-wal", "-shm"):
            side = self.path.with_name(self.path.name + suffix)
            if side.exists():
                side.unlink()

    def close(self):
        with self._lock:
            self.db.close()

    def put(self, pid, version, record):
        """Store the record read_one returned (replaces the same paper, block and version)."""
        _ids(pid, [record["block"]], version)
        with self._lock:
            self.db.execute(
                "INSERT OR REPLACE INTO readings (paper, block, version, status, text, raw, reason, unverified, missing,"
                " fallback, seconds, created, jobhash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pid, record["block"], version, record["status"], record["text"], record.get("raw") or "",
                 record.get("reason"), json.dumps(record.get("unverified") or []), json.dumps(record.get("missing") or []),
                 1 if record.get("fallback") else 0, float(record.get("seconds") or 0),
                 datetime.now(timezone.utc).isoformat(timespec="seconds"), record.get("jobhash") or ""))

    def get(self, pid, version, hashes=None, plain=False):
        """{block id: record} for a paper. With `hashes` ({block id: block_hash of the block now}) only the readings
        made for that very block are returned: a stale one (its block's text, page or box changed) is left out. A job's
        hash ends with the tag of its group of blocks over one picture (table_jobs); a caller that has only the
        blocks (`plain`: the library) cannot know the tag and compares the block's part alone, the queue (which does)
        compares the whole and so also sees a change of the link."""
        _ids(pid, (), version)
        with self._lock:
            rows = self.db.execute("SELECT * FROM readings WHERE paper = ? AND version = ?", (pid, version)).fetchall()
        return {r["block"]: {"block": r["block"], "status": r["status"], "text": r["text"], "raw": r["raw"],
                             "reason": r["reason"], "unverified": json.loads(r["unverified"]),
                             "missing": json.loads(r["missing"]), "fallback": bool(r["fallback"]),
                             "seconds": r["seconds"], "created": r["created"], "jobhash": r["jobhash"]}
                for r in rows if hashes is None or (r["jobhash"] and (r["jobhash"] == hashes.get(r["block"])
                                                                      or plain and r["jobhash"].split(":")[0] == hashes.get(r["block"])))}

    def pending(self, pid, block_ids, version, hashes=None):
        """The block ids (in order) that have no reading yet for this reader version (and, with `hashes`, none
        made for the block as it is now: a stale reading is read again)."""
        block_ids = list(block_ids)
        _ids(pid, block_ids, version)
        with self._lock:
            rows = self.db.execute("SELECT block, jobhash FROM readings WHERE paper = ? AND version = ?", (pid, version)).fetchall()
        done = {r[0] for r in rows if hashes is None or (r[1] and r[1] == hashes.get(r[0]))}
        return [b for b in block_ids if b not in done]

    def kept_reasons(self, pid, version, hashes=None):
        """{reason: number of tables} of the readings whose table kept the parser's text."""
        _ids(pid, (), version)
        with self._lock:
            rows = self.db.execute("SELECT reason, block, jobhash FROM readings WHERE paper = ? AND version = ? AND status = 'kept'",
                                   (pid, version)).fetchall()
        out = Counter(r[0] or "unknown" for r in rows if hashes is None or (r[2] and r[2] == hashes.get(r[1])))
        return dict(out)

    def rekey(self, pid, hashes):
        """After a paper was parsed again its blocks may have new ids: move each reading to the block ({block id:
        block_hash} of the new parse) whose text, page and box it was made for, so an unchanged table is not read
        again. A reading that matches no block keeps its id unless a moved one needs it."""
        _ids(pid, hashes)
        now_at = {h: b for b, h in hashes.items()}
        with self._lock:
            rows = [dict(r) for r in self.db.execute("SELECT * FROM readings WHERE paper = ?", (pid,)).fetchall()]
            moves = [(r, now_at.get(r["jobhash"].split(":")[0])) for r in rows]
            if all(b is None or b == r["block"] or hashes.get(r["block"]) == r["jobhash"].split(":")[0] for r, b in moves):
                return
            out = {(r["block"], r["version"]): r for r, b in moves if b is None}
            for r, b in moves:
                if b is not None:
                    keep = r["block"] if hashes.get(r["block"]) == r["jobhash"].split(":")[0] else b
                    out[keep, r["version"]] = {**r, "block": keep}
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute("DELETE FROM readings WHERE paper = ?", (pid,))
                for r in out.values():
                    self.db.execute(f"INSERT INTO readings ({', '.join(r)}) VALUES ({', '.join('?' * len(r))})", list(r.values()))
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def delete_paper(self, pid):
        _ids(pid)
        with self._lock:
            self.db.execute("DELETE FROM readings WHERE paper = ?", (pid,))

    def counts(self, pid, version, hashes=None):
        """{status: number of tables}, every status present."""
        _ids(pid, (), version)
        with self._lock:
            rows = self.db.execute("SELECT status, block, jobhash FROM readings WHERE paper = ? AND version = ?", (pid, version)).fetchall()
        got = Counter(r[0] for r in rows if hashes is None or (r[2] and r[2] == hashes.get(r[1])))
        return {s: got.get(s, 0) for s in STATUSES}


# ---- the command line: how the app runs the PDF work (tablequeue.py runs it in a child with a time limit) ----
def main(argv):
    """`jobs <pdf> <blocks.json>`: the jobs as JSON on stdout. `render <pdf> <out.png> <page> <x0> <y0> <x1> <y1>`:
    the picture of one box written to out.png. The paths come from the library, the numbers from table_jobs."""
    try:
        if argv[:1] == ["jobs"] and len(argv) == 3:
            json.dump(table_jobs(argv[1], json.loads(Path(argv[2]).read_text(encoding="utf-8"))), sys.stdout)
            return 0
        if argv[:1] == ["render"] and len(argv) == 8:
            job = {"page": int(argv[3]), "box": [float(v) for v in argv[4:8]]}
            Path(argv[2]).write_bytes(render(argv[1], job))
            return 0
    except Exception as e:   # one line for the parent's log, whatever MuPDF raised
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("usage: tableread.py jobs PDF BLOCKS.JSON | render PDF OUT.PNG PAGE X0 Y0 X1 Y1", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
