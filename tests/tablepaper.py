"""A synthetic paper with several tables for the table-reading tests: a real PDF (words and ruled cells, made-up items
and numbers), parsed by the real parser, stored as a library package. Table k has the rows ITEMS[k]."""
import json
from pathlib import Path

import pymupdf

from conftest import make_package
from pdfparse import parse_pdf

W, H = 612, 792
PROSE = ("Entries were sorted into sets before any measurement was taken and the sorting was repeated "
         "by a second person so that the two lists could be compared line by line afterwards.")
HEAD = ["Item", "Group 1", "Group 2"]


def rows_of(k):
    """The cells of table k: distinct numbers per table, so a reading of one cannot pass for another."""
    return [[f"Item {chr(65 + 3 * k + r)}", f"{10 * (k + 1) + r}.5", f"{k + 1}{r}0"] for r in range(3)]


def markdown(rows, head=HEAD):
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def make_pdf(path, n_tables, base=0):
    doc = pymupdf.open()
    for k in range(base, base + n_tables):
        page = doc.new_page(width=W, height=H)
        page.insert_textbox(pymupdf.Rect(72, 60, 540, 100), f"{k + 1} Results", fontsize=12, fontname="hebo")
        page.insert_textbox(pymupdf.Rect(72, 110, 540, 130), f"Table {k + 1}: Items per group, set {k + 1}.", fontsize=9, fontname="helv")
        for r, row in enumerate([HEAD] + rows_of(k)):
            for c, cell in enumerate(row):
                rect = pymupdf.Rect(72 + c * 90, 135 + r * 18, 72 + (c + 1) * 90, 135 + (r + 1) * 18)
                page.draw_rect(rect, width=0.8)
                page.insert_text((rect.x0 + 4, rect.y1 - 5), cell, fontsize=9, fontname="helv")
        page.insert_textbox(pymupdf.Rect(72, 240, 540, 300), PROSE * 2, fontsize=10, fontname="tiro")
    doc.save(path)
    doc.close()
    return Path(path)


TWIN_TEXT = "- Item = Item X; Group 1 = 99.5"


def make_table_paper(library_root, pid, n_tables, tmp, base=0, twins=(), **meta):
    """Package `pid` under library_root with n_tables tables (numbered from `base`, so two papers can differ);
    returns (blocks.json dict, [table block ids]). `twins`: positions of tables the parser "split in two": a second
    table block with the same box follows the table's block (its id is the table's id with a "t" in front), so both
    crops are one picture."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    pdf = make_pdf(tmp / f"{pid}.pdf", n_tables, base)
    data = parse_pdf(pdf, tmp / f"{pid}-pkg", pid)
    tables = [b["id"] for b in data["blocks"] if b["type"] == "table"]
    assert len(tables) == n_tables, (len(tables), n_tables)
    for k in twins:
        at = next(i for i, b in enumerate(data["blocks"]) if b["id"] == tables[k])
        first = data["blocks"][at]
        data["blocks"].insert(at + 1, {**first, "id": "t" + first["id"], "text": TWIN_TEXT, "label": None, "caption": None})
    make_package(library_root, pid, json.loads(json.dumps(data)), pdf=pdf.read_bytes(), **meta)
    return data, tables
