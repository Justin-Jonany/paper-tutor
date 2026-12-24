"""How well does a PDF parser reproduce the text of papers that also have an arXiv-HTML reference?

    uv run python evals/parse_quality.py [--papers papers] [--parser fast] [--out numbers.json] [--ids a b]

For every <papers>/<id>.pdf that has a <papers>/<id>.json (made by evals/ingest.py from the arXiv HTML),
the PDF is parsed into a temporary folder and compared with the reference. The report is ids and
numbers only: no titles and no text from the papers, so it can be shared and kept in the repo.

Measures (all in percent unless noted):
  lost main / lost app   reference sentences with no close match in the parsed blocks
  order                  consecutive matched sentences that appear in the same order
  sections               reference section titles found as parsed headings (found/total)
  zone                   matched sections whose appendix flag agrees with the parsed zone
  tables                 reference tables found by label (found/total)
  rows                   reference table rows recovered inside the matching parsed table
  rows exact             reference table rows (those with numbers) for which one parsed row holds
                         exactly that row's numbers, in order, and no other row's; stricter than
                         "rows", which accepts a row whose words only appear inside a longer one
  math sent              reference sentences containing math markup that still match around the math
  eq blocks / garbled    parsed equation blocks, and how many are flagged garbled_math
  flagged                pages the parser flagged as needing a better parser
"""
import argparse
import difflib
import json
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pdfparse  # noqa: E402

MATCH = 0.5          # share of a sentence's word trigrams that must occur in the parsed text;
                     # citations print differently in HTML and PDF, so a stricter bar counts them as loss
ROW_MATCH = 0.8      # share of a reference table row's words found in one parsed row
MATH = re.compile(r"\$\$.+?\$\$|\$.+?\$", re.S)


def parse_fast(pdf, out_dir, pid):
    return pdfparse.parse_pdf(pdf, out_dir, pid)


PARSERS = {"fast": parse_fast}


def words(text):
    text = unicodedata.normalize("NFKD", text).lower()
    return re.findall(r"[a-z0-9]+", text)


def trigrams(toks):
    return [tuple(toks[i:i + 3]) for i in range(len(toks) - 2)]


def sentences(text):
    """Sentences of a reference section, without math, table rows and short fragments."""
    out = []
    for line in text.split("\n"):
        if line.startswith("- "):
            continue
        masked = MATH.sub(" MATH ", line)
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", masked):
            toks = [w for w in words(s) if w != "math"]
            if len(toks) >= 5:
                out.append((toks, bool(MATH.search(line)) and "MATH" in s))
    return out


def parsed_stream(data):
    """Word list of the parsed document in reading order, without the bibliography."""
    toks = []
    for b in data["blocks"]:
        if b["type"] != "reference" and b["zone"] != "references":
            toks += words(b["text"])
    return toks


def match_sentences(ref_sents, tri_pos):
    """(matched?, position in the parsed stream) for each reference sentence."""
    out = []
    for toks, _ in ref_sents:
        grams = trigrams(toks)
        hits = [tri_pos[g] for g in grams if g in tri_pos]
        ok = len(hits) >= MATCH * len(grams)
        pos = None
        if ok:
            firsts = sorted(h[0] for h in hits if len(h) == 1)
            pos = firsts[len(firsts) // 2] if firsts else None
        out.append((ok, pos))
    return out


# A section number as the reference or the PDF prints it: "2", "2.1.", "A.", "IV.1", "II-A", "B)"; the
# parts are digits, a roman numeral or one capital letter, joined by a dot or a dash. Case matters
# (a lower-case word after a dash is not a part), so "U-bend" keeps its start. An appendix title may
# come with the dash left over from "Appendix -A".
SECTION_NUMBER = re.compile(r"^(?:(?i:appendix)\s+)?[\-\u2013]?(?:\d+|[IVX]+|[A-Z])(?:[.\-\u2013](?:\d+|[IVX]+|[A-Z])(?![a-z]))*[.)]?\s+")


def norm_title(t):
    return " ".join(words(SECTION_NUMBER.sub("", t.strip(), count=1)))


def ref_tables(ref):
    """Reference tables: the runs of consecutive '- ' lines. The caption sits in another block
    in some papers, so tables are not matched by label; see measure()."""
    out = []
    for s in ref["sections"]:
        for block in s["text"].split("\n\n"):
            rows = [l for l in block.split("\n") if l.startswith("- ")]
            if rows:
                out.append(rows)
    return out


def cell_words(row):
    """Words of a row's values, not its column names or math markup. A value never holds ' = ' but a column
    name can (the reference keeps 'B = 1'), so the value is what follows the last one."""
    vals = [part.rsplit(" = ", 1)[-1] for part in re.sub(r"^- (\[[^\]]*\] )?", "", row).split("; ")]
    return Counter(w for v in vals for w in words(MATH.sub(" ", v)))


def row_hit_pool(ref_row, pool):
    want = cell_words(ref_row)
    if not want:
        return True
    n = sum(want.values())
    return any(sum(min(c, have[w]) for w, c in want.items()) / n >= ROW_MATCH for have in pool)


NUMBER = re.compile(r"^[+\-]?\d+(?:[.,]\d+)*%?$")
MARKUP = re.compile(r"\\[a-zA-Z]+|[${}^_]")


# Marks a table sets against a number without a space: brackets, daggers and asterisks, arrows,
# plus-minus and comparison signs (a reference writes them as LaTeX commands, which become spaces),
# a dash between two numbers (a range), a parenthesis around a number only (not the "(i)" of a
# label such as "118(b)"). A comma is one only when no digit follows it ("1,000" is one number).
GLUE = re.compile(r"[\[\]{};\u2020\u2021*\u2217\u22c6\u00a7\u00b6\u00b1\u2191\u2193\u2192\u2190\u00d7\u2265\u2264\u2248~<>=]|\((?=[+\-]?\d)|(?<=\d)\)|,(?!\d)|(?<=\d)[\u2013\u2014](?=\d)")


def number_tokens(text):
    """The purely numeric words of a cell text, in order. Marks glued to a number are split off
    first, the same way for the reference and the parsed text, so `[+0.2176,` and `77.3\u2020` count as
    the numbers they hold. Words that merely contain digits ("A2", "v3") are left out, so label
    formatting cannot break a match."""
    text = text.replace("\\%", "%").replace("\u2212", "-")
    # LaTeX leftovers of the reference: a minus set as math, thousands set as "2{,}718".
    text = re.sub(r"\$\s*([+\-])\s*\$\s*(?=\d)", r"\1", text).replace("{,}", ",")
    toks = GLUE.sub(" ", MARKUP.sub(" ", text)).split()
    return tuple(t for t in toks if NUMBER.match(t))


def row_numbers(row):
    """The numbers of a row's values, in order (see number_tokens)."""
    vals = [part.rsplit(" = ", 1)[-1] for part in re.sub(r"^- (\[[^\]]*\] )?", "", row).split("; ")]
    return number_tokens(" ".join(vals))


def pct(n, d):
    return None if not d else round(100 * n / d, 1)


def measure(data, ref, seconds):
    toks = parsed_stream(data)
    tri_pos = {}
    for i, g in enumerate(trigrams(toks)):
        tri_pos.setdefault(g, []).append(i)

    res = {"pages": len(data["pages"]), "seconds": round(seconds, 1)}
    for key, appendix in (("main", False), ("app", True)):
        sents = [s for sec in ref["sections"] if sec["appendix"] == appendix for s in sentences(sec["text"])]
        matched = match_sentences(sents, tri_pos)
        res[f"sentences_{key}"] = len(sents)
        res[f"lost_{key}"] = pct(sum(not ok for ok, _ in matched), len(sents))
        if key == "main":
            math = [m for (_, has), m in zip(sents, matched) if has]
            res["math_sentences"] = len(math)
            res["math_sentence_match"] = pct(sum(ok for ok, _ in math), len(math))
    # Reading order over the whole document, main text then appendix, as the reference lists them.
    ordered = [s for sec in ref["sections"] for s in sentences(sec["text"])]
    pos = [p for ok, p in match_sentences(ordered, tri_pos) if ok and p is not None]
    res["order"] = pct(sum(a < b for a, b in zip(pos, pos[1:])), max(len(pos) - 1, 0))

    heads = {}
    for b in data["blocks"]:
        if b["type"] == "heading":
            heads.setdefault(norm_title(b["text"]), b["zone"])
    titles = [(norm_title(s["title"]), s["appendix"]) for s in ref["sections"] if s["title"] != "Opening figures"]
    found, zone_ok = 0, 0
    for t, app in titles:
        hit = t if t in heads else next((h for h in heads if t and difflib.SequenceMatcher(None, t, h).ratio() >= .9), None)
        if hit is not None:
            found += 1
            zone_ok += (heads[hit] == "appendix") == app
    res["sections_found"], res["sections_total"] = found, len(titles)
    res["zone_agree"] = pct(zone_ok, found)

    parsed_rows = [l for b in data["blocks"] if b["type"] == "table" for l in b["text"].split("\n") if l.startswith("- ")]
    pool = [Counter(words(r)) for r in parsed_rows]
    parsed_nums = {row_numbers(r) for r in parsed_rows}
    tables = ref_tables(ref)
    rows_ok = rows_total = found = exact_ok = exact_total = 0
    for rows in tables:
        ok = sum(row_hit_pool(r, pool) for r in rows)
        rows_ok, rows_total = rows_ok + ok, rows_total + len(rows)
        found += ok >= .5 * len(rows)
        nums = [n for n in map(row_numbers, rows) if n]
        exact_ok, exact_total = exact_ok + sum(n in parsed_nums for n in nums), exact_total + len(nums)
    res["rows_exact"] = pct(exact_ok, exact_total)
    res["tables_found"], res["tables_total"] = found, len(tables)
    res["rows_recovered"] = pct(rows_ok, rows_total)

    eq = [b for b in data["blocks"] if b["type"] == "equation"]
    res["equation_blocks"] = len(eq)
    res["garbled_blocks"] = sum("garbled_math" in b["flags"] for b in data["blocks"])
    flagged = data["quality"]["flagged_pages"]
    res["flagged_pages"] = len(flagged)
    res["flagged_reasons"] = dict(Counter(r for f in flagged for r in f["reasons"]))
    res["low_quality"] = data["quality"]["low_quality"]
    return res


COLUMNS = [("id", None), ("pages", "pages"), ("s", "seconds"), ("lost main %", "lost_main"),
           ("lost app %", "lost_app"), ("order %", "order"), ("sections", None), ("zone %", "zone_agree"),
           ("tables", None), ("rows %", "rows_recovered"), ("rows exact %", "rows_exact"), ("math sent %", "math_sentence_match"),
           ("eq blocks", "equation_blocks"), ("garbled", "garbled_blocks"), ("flagged pages", "flagged_pages")]


def table(results):
    lines = ["| " + " | ".join(c for c, _ in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for pid, r in results.items():
        cells = []
        for name, key in COLUMNS:
            if name == "id":
                cells.append(pid)
            elif name == "sections":
                cells.append(f"{r['sections_found']}/{r['sections_total']}")
            elif name == "tables":
                cells.append(f"{r['tables_found']}/{r['tables_total']}")
            else:
                v = r[key]
                cells.append("-" if v is None else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--papers", default="papers", help="folder with <id>.pdf and <id>.json")
    ap.add_argument("--parser", default="fast", choices=sorted(PARSERS))
    ap.add_argument("--out", help="write the raw numbers here as JSON")
    ap.add_argument("--ids", nargs="*", help="only these paper ids")
    args = ap.parse_args()
    folder = Path(args.papers)
    ids = sorted(p.stem for p in folder.glob("*.pdf") if (folder / f"{p.stem}.json").exists())
    if args.ids:
        ids = [i for i in ids if i in args.ids]
    if not ids:
        sys.exit(f"no <id>.pdf with a matching <id>.json in {folder}")
    results = {}
    for pid in ids:
        ref = json.loads((folder / f"{pid}.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            t = time.time()
            data = PARSERS[args.parser](str(folder / f"{pid}.pdf"), tmp, pid)
            results[pid] = measure(data, ref, time.time() - t)
    print(table(results))
    if args.out:
        Path(args.out).write_text(json.dumps({"parser": args.parser, "papers": results}, indent=1))


if __name__ == "__main__":
    main()
