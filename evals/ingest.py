# /// script
# requires-python = ">=3.10"
# dependencies = ["beautifulsoup4==4.12.3"]
# ///
"""Convert papers/<arxiv id>.html into papers/<arxiv id>.json.

    uv run evals/ingest.py                 convert every HTML file in papers/
    uv run evals/ingest.py 2608.26762      download that paper from arXiv first

The JSON is the reference evals/parse_quality.py measures a parser against; the app does not read it.
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

PAPERS = Path(os.environ.get("PAPERS_DIR") or Path(__file__).resolve().parent.parent / "papers")
CHUNK_WORDS = 220   # target when packing small paragraphs together
MAX_WORDS = 350     # hard ceiling for any chunk
ROW = "- "          # table rows are the lines of a block that start with this


def download(pid):
    if not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", pid):
        sys.exit(f"not an arXiv id: {pid}")
    PAPERS.mkdir(parents=True, exist_ok=True)   # PAPERS_DIR may point at a folder that does not exist yet
    for kind, suffix in (("html", "html"), ("pdf", "pdf")):
        with urllib.request.urlopen(f"https://arxiv.org/{kind}/{pid}", timeout=60) as r:
            (PAPERS / f"{pid}.{suffix}").write_bytes(r.read())


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def cell_text(cell):
    return clean(cell.get_text(" "))


def table_rows(table):
    """Expand row/col spans so every cell can be paired with its full header."""
    grid, is_head, spans, carry = [], [], [], {}
    for tr in table.select(".ltx_tr"):
        row, cells = [], tr.select(".ltx_td, .ltx_th")
        queue = list(cells)
        col = 0
        while queue or col in carry:
            if col in carry:
                text, left = carry.pop(col)
                row.append(text)
                if left > 1:
                    carry[col] = (text, left - 1)
                col += 1
                continue
            cell = queue.pop(0)
            text = cell_text(cell)
            span = int(cell.get("colspan", 1) or 1)
            down = int(cell.get("rowspan", 1) or 1)
            for _ in range(span):
                row.append(text)
                if down > 1:
                    carry[col] = (text, down - 1)
                col += 1
        grid.append(row)
        widths = [int(c.get("colspan", 1) or 1) for c in cells]
        spans.append(len(cells) > 1 and max(widths, default=1) > 1)
        in_head = tr.find_parent(class_="ltx_thead") is not None
        is_head.append(in_head or bool(cells) and all(
            "ltx_th_column" in c.get("class", []) for c in cells))
    return grid, is_head, spans


def is_number(text):
    return bool(re.match(r"^[\\$\s{}+\-−±~≈<>]*\d", text))


def table_to_text(table):
    grid, is_head, spans = table_rows(table)
    if not grid:
        return ""
    n_head = 0
    while n_head < len(is_head) and is_head[n_head]:
        n_head += 1
    if n_head == 0 and len(grid) > 1:
        n_head = 1
    # arXiv often marks only the first header row, or none: a row under a
    # spanning header that holds no numbers is the next header level.
    while 0 < n_head < len(grid) - 1 and spans[n_head - 1]:
        filled = [v for v in grid[n_head] if v]
        if any(is_number(v) for v in filled) or len(set(filled)) < 2:
            break
        n_head += 1
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]
    heads = []
    for c in range(width):
        parts = []
        for r in range(n_head):
            if grid[r][c] and grid[r][c] not in parts:
                parts.append(grid[r][c])
        heads.append(" / ".join(parts))
    lines, group = [], ""
    for row in grid[n_head:]:
        filled = [(h, v) for h, v in zip(heads, row) if v]
        if not filled:
            continue
        # A row with one distinct value is a group label such as "Trained".
        if len({v for _, v in filled}) == 1:
            group = filled[0][1]
            continue
        pairs = "; ".join(f"{h} = {v}" if h else v for h, v in filled)
        lines.append(f"- [{group}] {pairs}" if group else f"- {pairs}")
    return "\n".join(lines)


def prepare(root):
    for tag in root.select("script, style, nav, .ltx_role_footnotemark"):
        tag.decompose()
    for m in root.find_all("math"):
        tex = clean(m.get("alttext", "")) or clean(m.get_text())
        block = m.get("display") == "block"
        m.replace_with(NavigableString(f" $${tex}$$ " if block else f"${tex}$"))
    # Innermost first, so a table nested for layout is not flattened twice.
    for t in reversed(root.select(".ltx_tabular")):
        if t.parent is None:
            continue
        text = table_to_text(t)
        t.replace_with(NavigableString(f"\n@@TABLE@@{text}@@END@@\n"))


def node_text(node):
    raw = node.get_text()
    out = []
    for i, part in enumerate(re.split(r"@@TABLE@@|@@END@@", raw)):
        out.append(part.strip() if i % 2 else clean(part))
    return "\n".join(p for p in out if p)


def paragraphs(section):
    """Blocks owned by this section, not by a nested subsection."""
    blocks = []
    for el in section.select(".ltx_para, figure, .ltx_theorem"):
        if el.find_parent("section") is not section:
            continue
        if el.find_parent("figure") or el.find_parent(class_="ltx_para"):
            continue
        text = node_text(el)
        if text:
            blocks.append(text)
    return blocks


ABBREV = re.compile(r"(?:\bet al|\bFig|\bEq|\bSec|\bApp|\bvs|\be\.g|\bi\.e|\bcf|\bNo|\bTab|\bApprox)\.$")


def split_words(text, limit):
    """Last resort for a run with no usable boundary: cut on whitespace."""
    words = text.split()
    return [" ".join(words[i:i + limit]) for i in range(0, len(words), limit)]


def split_sentences(text, limit=MAX_WORDS):
    """Break prose on sentence ends into near-equal pieces of at most `limit` words."""
    if len(text.split()) <= limit:
        return [text]
    sents, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z$\\(\[])", text):
        if not ABBREV.search(text[start:m.start()]):
            sents.append(text[start:m.start()])
            start = m.end()
    sents.append(text[start:])
    pieces = [x for s in sents for x in (split_words(s, limit) if len(s.split()) > limit else [s])]
    total = len(text.split())
    target = total / -(-total // limit)   # balanced, so no tiny tail piece
    out, buf, count = [], [], 0
    for p in pieces:
        w = len(p.split())
        if buf and count + w > limit or buf and count >= target:
            out.append(" ".join(buf))
            buf, count = [], 0
        buf.append(p)
        count += w
    if buf:
        out.append(" ".join(buf))
    return out


def split_table(block, limit=MAX_WORDS):
    """Split a caption + rows block by row, repeating the caption on every piece."""
    lines = block.split("\n")
    first = next(i for i, l in enumerate(lines) if l.startswith(ROW))
    caption = "\n".join(lines[:first])
    rows = []
    for l in lines[first:]:
        if l.startswith(ROW) or not rows:
            rows.append(l)
        else:
            rows[-1] += "\n" + l          # wrapped row text stays with its row
    room = max(limit - len(caption.split()), 40)
    flat = []
    for r in rows:                         # one row can itself be too long
        if len(r.split()) <= room:
            flat.append(r)
        else:
            parts = r[len(ROW):].split("; ")
            cur = []
            for part in parts:
                if cur and len(" ".join(cur + [part]).split()) > room:
                    flat.append(ROW + "; ".join(cur))
                    cur = []
                cur.append(part)
            flat.append(ROW + "; ".join(cur))
    out, cur, count = [], [], 0
    for r in flat:
        w = len(r.split())
        if cur and count + w > room:
            out.append(cur)
            cur, count = [], 0
        cur.append(r)
        count += w
    out.append(cur)
    return ["\n".join(([caption] if caption else []) + g) for g in out]


def units(text):
    """Paragraph-sized pieces of a section, none over MAX_WORDS words."""
    for block in text.split("\n\n"):
        if len(block.split()) <= MAX_WORDS:
            yield block
        elif sum(l.startswith(ROW) for l in block.split("\n")) >= 2:
            yield from split_table(block)
        else:
            yield from (x for line in block.split("\n") for x in split_sentences(line))


def convert(pid):
    soup = BeautifulSoup((PAPERS / f"{pid}.html").read_text(errors="ignore"), "html.parser")
    root = soup.select_one("article") or soup
    prepare(root)
    title = clean(root.select_one(".ltx_title_document").get_text())
    sections = []
    abstract = root.select_one(".ltx_abstract")
    if abstract:
        text = re.sub(r"^Abstract\s*", "", clean(abstract.get_text(" ")))
        sections.append({"title": "Abstract", "text": text, "appendix": False})
    for sec in root.find_all("section"):
        head = sec.find(re.compile(r"^h[1-6]$"), recursive=False)
        name = clean(head.get_text()) if head else ""
        blocks = paragraphs(sec)
        if not name or not blocks:
            continue
        appendix = any("ltx_appendix" in s.get("class", []) for s in [sec, *sec.find_parents("section")])
        sections.append({"title": name, "text": "\n\n".join(blocks), "appendix": appendix})
    # Blocks outside any <section> (an opening figure, for example).
    loose = [node_text(f) for f in root.select("figure")
             if not f.find_parent("section") and not f.find_parent("figure")]
    if loose:
        sections.insert(1, {"title": "Opening figures", "text": "\n\n".join(loose), "appendix": False})

    chunks = []
    for s in sections:
        buf, count = [], 0
        for unit in units(s["text"]):
            words = len(unit.split())
            if buf and count + words > CHUNK_WORDS:
                chunks.append({"section": s["title"], "text": "\n\n".join(buf)})
                buf, count = [], 0
            buf.append(unit)
            count += words
        if buf:
            chunks.append({"section": s["title"], "text": "\n\n".join(buf)})
    data = {"id": pid, "title": title, "sections": sections, "chunks": chunks}
    # Other processes read these files: write aside, then rename into place.
    tmp = PAPERS / f"{pid}.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(PAPERS / f"{pid}.json")
    main = sum(len(s["text"].split()) for s in sections if not s["appendix"])
    print(f"{pid}  {len(sections)} sections, {len(chunks)} chunks, {main} main-text words  {title}")


if __name__ == "__main__":
    ids = sys.argv[1:]
    for pid in ids:
        download(pid)
    for pid in ids or sorted(p.stem for p in PAPERS.glob("*.html")):
        convert(pid)
