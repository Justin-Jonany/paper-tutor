#!/usr/bin/env python3
"""Map the goldens' gold quotes (arXiv-HTML text) onto the blocks of a PDF-parsed paper.

    python3 evals/map_gold.py --goldens evals/goldens/data/<id>.json --blocks <blocks.json> --out <map.json>

For every gold location it looks for the block id(s) that hold the quote, in this order:
  exact  the quote is inside one block after normalisation (case, whitespace, hyphens, ligatures,
         quote characters). A table-row quote ("- Col = v; Col = v") also counts as exact when every
         cell of one table row matches by value and column name (numbers compared as numbers).
  cross  the quote is split over two adjacent blocks (a column or page break).
  fuzzy  the best window of a block (or of two adjacent blocks) is at least FUZZY_THRESHOLD similar
         (difflib ratio); table rows count when at least ROW_THRESHOLD of their cells match.
  none   nothing reaches the threshold. Math is expected to dominate: HTML keeps LaTeX, the PDF does not.
         The report labels each unmatched quote "table row", else "math", else "text".
The printed report gives ids and counts only, never quote text.

blocks.json follows schema 1: {"schema": 1, "sections": [{"id", "title", ...}],
"blocks": [{"id", "type", "section", "page", "text", "label", ...}], ...}; blocks are in reading order.
"""
import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FUZZY_THRESHOLD = 0.85
ROW_THRESHOLD = 0.75
MIN_DISTINCT = 2     # a whole-table match needs this many distinctive numbers among its matched cells
PAIR_MARGIN = 0.02   # a pair of blocks must beat the best single block by this much to be preferred
MAX_ALT = 5

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                         "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
                         "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                         "­": ""})


def norm(s):
    """Readable normal form: NFKC (ligatures), straight quotes, one dash, line-end hyphenation
    undone, lower case, single spaces."""
    s = unicodedata.normalize("NFKC", s).translate(_QUOTES)
    s = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def squash(s):
    """Normal form without spaces and hyphens: whether a hyphen at a line break was part of the
    word ("state-of-the-art") or only a break cannot be told from the PDF text."""
    return re.sub(r"[\s-]+", "", norm(s))


def words(s):
    return set(re.findall(r"\w+", s))


# ---------------------------------------------------------------- table rows

CELL_RX = re.compile(r"(.*?) =(?: (.*))?$", re.S)
CELL_SPLIT = re.compile(r"; (?=[^;]*? =(?: |$))")   # a "; " inside a value is not a boundary: the next cell has a name and " ="


def parse_row(line, lenient=False):
    """[(column, value)] of a 'Col = v; Col = v' line, with or without the leading '- ', else None.
    Without the dash at least two cells are needed, so a plain 'x = 3' sentence is not taken for a row.
    Lenient (for the lines of a parsed table): a part with no " =" is a cell whose column name the parser lost
    (merged or sideways headers), kept with an empty name so its numbers still count for a whole-table match."""
    line = line.strip()
    dash = line.startswith("- ")
    parts = CELL_SPLIT.split(line[2:] if dash else line)
    if len(parts) < (1 if dash else 2):
        return None
    cells = []
    for part in parts:
        m = CELL_RX.match(part)
        if not m:
            if not lenient:
                return None
            cells.append(("", part.strip()))
            continue
        cells.append((norm(unmath(m[1])), (m[2] or "").strip()))
    return cells


def unmath(s):
    """Column names with LaTeX markup lose the markup, so $\\alpha_{1}$ and a PDF's "alpha1" meet."""
    return re.sub(r"[$\\{}_^]", "", s)


def same_value(a, b):
    if norm(a) == norm(b):
        return True
    na, nb = common.number_set(a), common.number_set(b)
    return bool(na) and na == nb and len(re.findall(r"[A-Za-z]{3,}", a + b)) == 0


def same_column(a, b):
    """Equal, or the words of one name are all in the other (headers get reworded and merged between the HTML
    and the PDF). Sharing only some words is not enough: "train acc" and "test acc" are different columns."""
    if a == b or (a and b and (a in b or b in a)):
        return True
    wa, wb = set(a.split()) - {"/"}, set(b.split()) - {"/"}
    return bool(wa and wb) and (wa <= wb or wb <= wa)


def distinctive(value):
    """A value a wrong table is unlikely to share by chance: a decimal or a number of three digits or more."""
    return any("." in n or len(n.lstrip("-")) >= 3 for n in re.findall(r"-?\d+(?:\.\d+)?", value))


def value_in(a, b):
    """The value `a` is the value `b`, or its numbers are among those of `b`: the parser may merge neighbouring
    columns into one cell. Text values count when they appear whole inside `b`."""
    na = common.number_set(a)
    if same_value(a, b) or (bool(na) and na <= common.number_set(b) and not re.search(r"[A-Za-z]{3,}", a)):
        return True
    # a row label merged into a neighbouring cell ("Name; 1.2 3.4"): the words of the label sit inside it
    return bool(re.search(r"[A-Za-z]{3,}", a)) and re.search(r"(?<!\w)" + re.escape(norm(a)) + r"(?!\w)", norm(b)) is not None


def table_score(quote_cells, rows):
    """Fraction of the quote's cells whose value is in some cell of the table, in any row or column, and how many
    of the matched ones are distinctive. For a quote read along the other axis of the table than the PDF's rows,
    or one whose cells the parser merged."""
    vals = [v for row in rows for _, v in row]
    hits = [v for _, v in quote_cells if any(value_in(v, o) for o in vals)]
    return len(hits) / len(quote_cells), sum(distinctive(v) for v in hits)


def row_score(quote_cells, row_cells):
    hit = sum(any(same_column(qc, rc) and same_value(qv, rv) for rc, rv in row_cells) for qc, qv in quote_cells)
    return hit / len(quote_cells)


# ------------------------------------------------------------------- search

def window_ratio(q, text, floor=0.0):
    """Best difflib ratio of the quote against windows of the text. Windows start and end on word
    boundaries and are a little shorter and longer than the quote, so the same words always give
    the same score wherever the block happens to start. A result at or under `floor` only says that no window
    beats it: the windows that cannot are not compared in full, which is most of the time taken."""
    if not text:
        return 0.0
    n_words = len(q.split())
    ws = text.split()
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(q)
    best = floor
    for size in sorted({max(1, n_words + d) for d in (-2, -1, 0, 1, 2)}):
        for start in range(0, max(1, len(ws) - size + 1)):
            sm.set_seq1(" ".join(ws[start:start + size]))
            if sm.real_quick_ratio() > best and sm.quick_ratio() > best:
                best = max(best, sm.ratio())
    return best


class Paper:
    def __init__(self, blocks_json):
        self.sections = {s["id"]: s.get("title", "") for s in blocks_json.get("sections", [])}
        self.blocks = [b for b in blocks_json["blocks"] if isinstance(b.get("text"), str)]
        self.sq = [squash(b["text"]) for b in self.blocks]
        self.nm = [norm(b["text"]) for b in self.blocks]
        # only a table block's lines are rows: a sentence with two "name = value" parts is prose
        self.rows = [[r for r in (parse_row(l, lenient=True) for l in b["text"].split("\n")) if r] if b.get("type") == "table" else []
                     for b in self.blocks]

    def section_key(self, b):
        t = norm(self.sections.get(b.get("section"), ""))
        return re.sub(r"^(appendix\s+)?[a-z]?\d*(\.\d+)*\.?\s+", "", t)


def title_key(title):
    return re.sub(r"^(appendix\s+)?[a-z]?\d*(\.\d+)*\.?\s+", "", norm(title))


def rank(paper, idxs, loc):
    """Order candidate block indexes: right section title, right table label, then reading order."""
    want_t, want_tab = title_key(loc["section_title"]), loc.get("table")

    def k(i):
        b = paper.blocks[i[0] if isinstance(i, tuple) else i]
        return (paper.section_key(b) != want_t, bool(want_tab) and b.get("label") != want_tab,
                i if not isinstance(i, tuple) else i[0])
    return sorted(idxs, key=k)


def is_row_quote(quote, loc):
    """A quote is a table row when it has the "- " marker or the golden names a table; otherwise a sentence with
    two "name = value" parts would be taken for one."""
    return quote.lstrip().startswith("- ") or bool(loc.get("table"))


def find_location(paper, loc):
    """-> dict(method, via, score, idxs, alt) for one gold location."""
    quote = loc["quote"]
    q_sq, q_nm = squash(quote), norm(quote)
    exact = [i for i, s in enumerate(paper.sq) if q_sq in s]
    if exact:
        r = rank(paper, exact, loc)
        return {"method": "exact", "via": "text", "score": 1.0, "idxs": [r[0]], "alt": r[1:]}
    qrow = parse_row(quote) if is_row_quote(quote, loc) else None
    best_row = None
    if qrow:
        scored = [(row_score(qrow, row), i) for i, rows in enumerate(paper.rows) for row in rows]
        full = [i for s, i in scored if s == 1.0]
        if full:
            r = rank(paper, sorted(set(full)), loc)
            return {"method": "exact", "via": "cells", "score": 1.0, "idxs": [r[0]], "alt": r[1:]}
        part = [(s, i) for s, i in scored if s >= ROW_THRESHOLD]
        if part:
            # every row with the top score is a candidate; the right table label and section decide, as for exact matches
            top = max(sc for sc, _ in part)
            r = rank(paper, sorted({i for sc, i in part if sc == top}), loc)
            best_row = (top, r[0], r[1:], "cells")
        else:
            # The quote's cells may be a column of the PDF's table, not a row: look at the whole table.
            tab = [(sc, i) for i, rows in enumerate(paper.rows) if rows
                   for sc, nd in [table_score(qrow, rows)] if sc >= ROW_THRESHOLD and nd >= MIN_DISTINCT]
            # a table of the right label that clears the bar beats a better score in another table: appendix
            # tables repeat the numbers of the main ones; when the named table exists but misses the bar, another
            # table is not a stand-in for it
            if loc.get("table"):
                named = [t for t in tab if paper.blocks[t[1]].get("label") == loc["table"]]
                tab = named if named or any(b.get("label") == loc["table"] for b in paper.blocks) else tab
            if tab:
                top = max(sc for sc, _ in tab)
                r = rank(paper, sorted({i for sc, i in tab if sc == top}), loc)
                best_row = (top, r[0], r[1:], "table")
    cross = [i for i in range(len(paper.sq) - 1) if q_sq in paper.sq[i] + paper.sq[i + 1]]
    if cross:
        r = rank(paper, [(i, i + 1) for i in cross], loc)
        return {"method": "cross", "via": "text", "score": 1.0, "idxs": list(r[0]), "alt": [t[0] for t in r[1:]]}
    qw = words(q_nm)
    best = (0.0, None)   # (ratio, idxs)
    # A row with one wrong number is another row, however alike the text looks, so a row quote is
    # only compared cell by cell when the paper has parsed rows at all.
    skip_text = bool(qrow) and any(paper.rows)
    if qw and not skip_text:
        def consider(idxs, text, margin):
            nonlocal best
            if len(qw & words(text)) / len(qw) < 0.5:   # cheap filter: too few of the quote's words
                return
            ratio = window_ratio(q_nm, text, best[0] + margin)   # under this it is not used
            if ratio > best[0] + margin:
                best = (ratio, idxs)
        for i, text in enumerate(paper.nm):
            consider((i,), text, 0.0)
        single = best[0]
        # a pair only wins when it beats the best single block by PAIR_MARGIN, so a quote inside one block
        # is not reported as split just because a pair's windows happened to line up better; among
        # pairs the bar is the best so far, so a later, better pair still wins
        for i in range(len(paper.nm) - 1):
            consider((i, i + 1), paper.nm[i] + " " + paper.nm[i + 1], max(0.0, single + PAIR_MARGIN - best[0]))
    if best_row and best_row[0] >= best[0]:
        return {"method": "fuzzy", "via": best_row[3], "score": round(best_row[0], 3), "idxs": [best_row[1]], "alt": best_row[2]}
    if best[0] >= FUZZY_THRESHOLD:
        return {"method": "fuzzy", "via": "text", "score": round(best[0], 3), "idxs": list(best[1]), "alt": []}
    return {"method": "none", "via": "", "score": round(best[0], 3), "idxs": [], "alt": []}


def has_math(quote):
    return bool(re.search(r"\$|\\[a-zA-Z]+|[∀-⋿]|[Α-ω]|\^|_\{", quote))


# --------------------------------------------------------------------- main

def map_goldens(goldens, blocks_json):
    paper = Paper(blocks_json)
    entries = []
    units = [(q["id"], q["gold_locations"]) for q in goldens["questions"]]
    units += [(f["id"], f["turn2"]["gold_locations"]) for f in goldens["followups"]]
    for item, locs in units:
        for n, loc in enumerate(locs):
            m = find_location(paper, loc)
            blocks = [paper.blocks[i] for i in m["idxs"]]
            e = {"item": item, "loc": n, "role": loc["role"], "section_index": loc["section_index"],
                 "table": loc.get("table"), "method": m["method"], "via": m["via"], "score": m["score"],
                 "blocks": [b["id"] for b in blocks], "pages": sorted({b.get("page") for b in blocks if b.get("page")}),
                 "alternatives": [paper.blocks[i]["id"] for i in m["alt"][:MAX_ALT]], "math": has_math(loc["quote"]),
                 "row": is_row_quote(loc["quote"], loc) and parse_row(loc["quote"]) is not None}
            if "part" in loc:
                e["part"] = loc["part"]
            entries.append(e)
    return entries


def count(entries):
    c = {"exact": 0, "cross": 0, "fuzzy": 0, "none": 0}
    for e in entries:
        c[e["method"]] += 1
    c["table_row"] = sum(e["method"] == "exact" and e["via"] == "cells" for e in entries)   # part of "exact"
    # what the unmatched quotes are, one label each: a table row, else math markup, else plain text
    c["none_by"] = {"table row": 0, "math": 0, "text": 0}
    for e in entries:
        if e["method"] == "none":
            c["none_by"]["table row" if e.get("row") else "math" if e["math"] else "text"] += 1
    c["total"] = len(entries)
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goldens", required=True)
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-run", action="store_true", help="required for a held-out paper's goldens")
    a = ap.parse_args(argv)
    refusal = "refusing: these are a held-out paper's goldens; --final-run maps them, once, at the very end"
    # by file name first, so a held-out file is not even opened
    if not a.final_run and common.split_of(Path(a.goldens).stem) == "heldout":
        print(refusal, file=sys.stderr)
        return 2
    try:
        goldens = json.loads(Path(a.goldens).read_text(encoding="utf-8"))
        blocks = json.loads(Path(a.blocks).read_text(encoding="utf-8"))
        goldens["questions"], goldens["followups"]
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot read the input files: {type(e).__name__}", file=sys.stderr)
        return 2
    if not a.final_run and common.split_of(str(goldens.get("paper"))) == "heldout":
        print(refusal, file=sys.stderr)
        return 2
    if not isinstance(blocks, dict) or blocks.get("schema") != 1 or not isinstance(blocks.get("blocks"), list):
        print("blocks.json is not schema 1 (needs \"schema\": 1 and a \"blocks\" list)", file=sys.stderr)
        return 2
    # a library package's paper_id is its library id, not the arXiv id: only another arXiv id is a real mismatch.
    # Same pattern as library.ARXIV_RX, not imported: that would load the PDF parser into this script.
    pid = blocks.get("paper_id")
    if pid not in (None, goldens.get("paper")) and re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}(?:v[0-9]{1,3})?", str(pid)):
        print("note: blocks.json is for a different paper id than the goldens file", file=sys.stderr)
    entries = map_goldens(goldens, blocks)
    c = count(entries)
    out = {"schema": 1, "paper": goldens.get("paper"), "blocks_file": Path(a.blocks).name,
           "parser": blocks.get("parser"), "fuzzy_threshold": FUZZY_THRESHOLD, "row_threshold": ROW_THRESHOLD,
           "counts": c, "locations": entries}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"paper {goldens.get('paper')}: {c['total']} gold locations")
    print(f"  matched exactly:       {c['exact']}  (of which table rows by cell: {c['table_row']})")
    print(f"  matched across blocks: {c['cross']}")
    print(f"  fuzzy (>= {FUZZY_THRESHOLD}):       {c['fuzzy']}")
    print(f"  unmatched:             {c['none']}  (table row {c['none_by']['table row']}, math {c['none_by']['math']}, "
          f"text {c['none_by']['text']})")
    miss = [f"{e['item']}[{e['loc']}]" for e in entries if e["method"] == "none"]
    if miss:
        print("  unmatched ids: " + ", ".join(miss))
    return 0


if __name__ == "__main__":
    sys.exit(main())
