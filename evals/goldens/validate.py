#!/usr/bin/env python3
"""Validate one paper's goldens file against that paper's JSON.

    python3 -I validate.py --paper paper.json goldens.json

Prints one line per problem ("ERROR <where>: ..." / "WARN <where>: ...") and
exits 1 if there is any ERROR. Warnings never change the exit code.
Stdlib only; see SPEC.md for the rules this enforces.
"""
import argparse
import json
import re
import sys

SPLITS = {
    "2611.32917": "dev",
    "2610.34887": "dev",
    "2608.12875": "heldout",
    "2610.12083": "heldout",
    "2611.20423": "heldout",
}
CATEGORIES = ["table_lookup", "single_fact", "method_why", "appendix_only",
              "cross_section", "not_in_paper", "false_premise", "vague_user",
              "critique"]
COUNTS = {"table_lookup": 5, "single_fact": 4, "method_why": 4,
          "appendix_only": 3, "cross_section": 3, "not_in_paper": 3,
          "false_premise": 1, "vague_user": 1, "critique": 1}
# Paper with no appendix: method_why absorbs the appendix_only slots.
COUNTS_NO_APPENDIX = dict(COUNTS, method_why=7, appendix_only=0)
N_QUESTIONS = 25
N_FOLLOWUPS = 3
MIN_PARAPHRASED = 6
MIN_PARAPHRASED_CATEGORIES = 3
# The "long" set: one set of questions for a long paper, with its own categories and counts.
LONG_SPLITS = {
    "2607.27584": "dev",
    "2608.09064": "heldout",
}
LONG_COUNTS = {"single_fact": 2, "table_lookup": 2, "method_why": 2, "cross_section": 2,
               "appendix_only": 1, "not_in_paper": 1, "figure": 2, "explain": 2, "multi": 1}
LONG_N_QUESTIONS = 15
LONG_MIN_PARAPHRASED = 4
# Categories whose answer is assembled from 'part' locations instead of one 'primary'.
PART_CATEGORIES = ("cross_section", "explain", "multi")
QUOTE_MIN, QUOTE_MAX = 20, 400
ROLES = ("primary", "equivalent", "part")
PARA_OVERLAP_WARN = 0.5
DUP_JACCARD_WARN = 0.7

QUESTION_FIELDS = {
    "id": str, "paper": str, "split": str, "category": str, "question": str,
    "answer_key": str, "required": list, "forbidden": list,
    "gold_locations": list, "partial_credit": str, "cited_single": bool,
    "paraphrased": bool,
}
QUESTION_OPTIONAL = {"note": str}
TURN1_FIELDS = {"question": str, "answer_key": str}
TURN2_FIELDS = {
    "question": str, "answer_key": str, "required": list, "forbidden": list,
    "gold_locations": list, "partial_credit": str, "cited_single": bool,
}
TURN2_OPTIONAL = {"note": str}
LOC_FIELDS = {"section_index": int, "section_title": str, "table": (str, type(None)),
              "quote": str, "role": str}
LOC_OPTIONAL = {"part": int}

STOP = set("""a an the and or but if of to in on at by for from with without as is are was were be been being
do does did done have has had having it its this that these those there here what which who whom whose when where
why how can could would should will shall may might must than then so such not no nor only own same too very
about above after again against all also any because before below between both during each few further into
more most other out over some through under until up we our they their them he she his her you your i me my
per via vs using used use paper authors author""".split())


# ---------------------------------------------------------------- sections

NAMED_TOP = {
    "abstract", "acknowledgments", "acknowledgements", "limitations",
    "conclusion", "conclusions", "references", "ethics", "ethics statement",
    "reproducibility", "reproducibility statement", "appendix contents",
    "broader impact", "broader impacts", "related work", "related works",
}


def top_level_keys(sections):
    """One key per section; equal keys mean the same top-level section.

    Numbered headings key on their first integer ("3.2" -> 3, "B.1"/"Appendix B"
    -> B). Unnumbered headings are sub-headings and inherit the preceding key,
    except well-known top-level names (Abstract, Limitations, ...) and the
    switch from main text to appendix, which both start a new group.
    """
    keys, prev_key, prev_app = [], None, None
    for i, s in enumerate(sections):
        title = s["title"].strip()
        app = bool(s.get("appendix"))
        m = re.match(r"Appendix\s+([A-Z])\b", title) or re.match(r"([A-Z])\.\d+", title)
        if m:
            key = "A:" + m.group(1)
        else:
            m = re.match(r"(\d+)(?:\.\d+)*\.?(?:\s|$)", title)
            if m:
                key = "N:" + m.group(1)
            elif title.lower() in NAMED_TOP:  # a trailing '.' marks a run-in sub-heading
                key = "T:" + title.lower()
            elif prev_key is None or app != prev_app:
                key = "U:%d" % i
            else:
                key = prev_key
        keys.append(key)
        prev_key, prev_app = key, app
    return keys


# ------------------------------------------------------------------ numbers

# A sign must touch the digits and must not follow a word char, '.', '%' or a closing
# bracket ("75%-5", "(a)-3", "Sensor-5.4" and "10-20" are not negatives). Thousands
# groups must be exactly 3 digits and end the digit run: "1,2345" and "12,5" are
# split into separate numbers, never merged.
_NUM_RE = re.compile(
    r"(?P<sign>(?<![\w.%)\]])[-+](?=\.?\d))?"
    r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")


def normalize_math(s):
    s = s.replace("\u2212", "-").replace("\u2010", "-").replace("\u2011", "-")
    s = re.sub(r"\\(?:text|textbf|textit|textrm|mathrm|mathbf|mathit)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\$", "$").replace("{,}", ",")
    s = s.replace("\\,", "").replace("\\;", " ").replace("\\ ", " ").replace("\\times", " x ")
    # explicit LaTeX signs "$-$ 4.2" and "$+$3.7" are signs wherever they sit
    s = re.sub(r"\$\s*([-+])\s*\$\s*(?=\.?\d)", r" \1", s)
    # plus-minus is not a sign of either kind
    s = s.replace("\u00b1", " pm ").replace("+/-", " pm ").replace("+-", " pm ").replace("\\pm", " pm ")
    s = s.replace("$", "")
    s = re.sub(r"[{}]", "", s)
    # an en dash glued to digits after a space/bracket/start is a minus (same rule as '-'); in
    # "67.5\u201381.8" it follows a digit and stays a range separator
    s = re.sub(r"(?<![\w.%)\]])\u2013(?=\.?\d)", "-", s)
    return s


def extract_numbers(s):
    """Set of canonical number strings: sign only if '-', commas removed."""
    out = set()
    for m in _NUM_RE.finditer(normalize_math(s)):
        num = m.group("num").replace(",", "")
        if num.startswith("."):
            num = "0" + num
        out.add(("-" if m.group("sign") == "-" else "") + num)
    return out


def distinctive(n):
    """Skip bare 1-2 digit integers (counts, ranks) when hunting collisions."""
    digits = n.lstrip("-")
    if "." not in digits and len(digits) == 4 and 1900 <= int(digits) <= 2099:
        return False  # a bare year
    return "." in digits or len(digits) >= 3


_MODEL_NAME = re.compile(r"\b[A-Za-z][A-Za-z0-9]*-?\d[\w.]*|\b[A-Za-z]+-\d[\w.]*")


def collision_numbers(fact):
    """Distinctive numbers of a required fact, ignoring digits inside model names (Sensor-5.5, Zeta3)."""
    return {n for n in extract_numbers(_MODEL_NAME.sub(" ", fact)) if distinctive(n)}


# -------------------------------------------------------------------- words

def content_words(s):
    out = set()
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if len(w) < 3 or w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


_ABBR = re.compile(r"\b(?:e\.g|i\.e|vs|et al|Fig|Figs|Eq|Eqs|No|Sec|approx|cf|etc)\.$")


def count_sentences(s):
    s = s.strip()
    if not s:
        return 0
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"\u201c(\[])", s)
    merged = []
    for p in parts:
        if merged and _ABBR.search(merged[-1]):
            merged[-1] += " " + p
        else:
            merged.append(p)
    return len(merged)


# ---------------------------------------------------------------- reporting

class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, where, msg):
        self.errors.append("ERROR %s: %s" % (where, msg))

    def warn(self, where, msg):
        self.warnings.append("WARN %s: %s" % (where, msg))


def check_fields(r, where, obj, required, optional=None):
    """Type-check a dict against a field map. Returns True if usable."""
    optional = optional or {}
    if not isinstance(obj, dict):
        r.err(where, "expected an object, got %s" % type(obj).__name__)
        return False
    ok = True
    for k, t in required.items():
        if k not in obj:
            r.err(where, "missing field '%s'" % k)
            ok = False
        elif not _typeok(obj[k], t):
            r.err(where, "field '%s' has wrong type (%s)" % (k, type(obj[k]).__name__))
            ok = False
    for k, t in optional.items():
        if k in obj and not _typeok(obj[k], t):
            r.err(where, "field '%s' has wrong type (%s)" % (k, type(obj[k]).__name__))
            ok = False
    for k in obj:
        if k not in required and k not in optional:
            r.err(where, "unknown field '%s'" % k)
            ok = False
    return ok


def _typeok(v, t):
    if t is int or (isinstance(t, tuple) and int in t):
        if isinstance(v, bool):
            return False
    if t is bool:
        return isinstance(v, bool)
    return isinstance(v, t)


# ----------------------------------------------------------------- the paper

class Paper:
    def __init__(self, d):
        self.id = d["id"]
        self.sections = d["sections"]
        self.keys = top_level_keys(self.sections)
        self.has_appendix = any(s.get("appendix") for s in self.sections)
        self.texts = [s["text"] for s in self.sections]
        self.table_style = table_style(self.texts)


def load_paper(d):
    if not isinstance(d, dict) or not isinstance(d.get("id"), str) \
            or not isinstance(d.get("sections"), list) or not d["sections"]:
        raise ValueError("paper JSON needs string 'id' and non-empty list 'sections'")
    for i, s in enumerate(d["sections"]):
        if not (isinstance(s, dict) and isinstance(s.get("title"), str)
                and isinstance(s.get("text"), str)):
            raise ValueError("sections[%d] needs string 'title' and 'text'" % i)
    return Paper(d)


def table_blocks(text):
    """(row_blocks, captions) for a section text.

    row_blocks: list of (first_line, last_line) runs of '- ' rows.
    captions: {N: [line index, ...]} for lines starting 'Table N:' or 'Table N.'.
    Line numbers index text.split('\\n').
    """
    lines = text.split("\n")
    blocks, start = [], None
    for i, l in enumerate(lines):
        if l.startswith("- "):
            if start is None:
                start = i
        elif start is not None:
            blocks.append((start, i - 1))
            start = None
    if start is not None:
        blocks.append((start, len(lines) - 1))
    caps = {}
    for i, l in enumerate(lines):
        m = re.match(r"\s*Table\s+(\d+)\s*[:.]", l)
        if m:
            caps.setdefault(int(m.group(1)), []).append(i)
    return lines, blocks, caps


def adjacent_blocks(lines, blocks, cap, style="before"):
    """Row block(s) belonging to a caption line (only blank lines between).

    When a caption sits between two blocks (consecutive tables), the paper's
    dominant layout decides: captions after their rows ("before") or before
    their rows ("after").
    """
    out = {}
    for a, b in blocks:
        if b < cap and all(not g.strip() for g in lines[b + 1:cap]):
            out["before"] = (a, b)
        elif a > cap and all(not g.strip() for g in lines[cap + 1:a]):
            out["after"] = (a, b)
    if len(out) == 2:
        return [out[style]]
    return list(out.values())


def table_style(texts):
    """'before' if captions usually follow their rows, else 'after'."""
    tally = {"before": 0, "after": 0}
    for t in texts:
        lines, blocks, caps = table_blocks(t)
        for cs in caps.values():
            for cap in cs:
                found = set()
                for a, b in blocks:
                    if b < cap and all(not g.strip() for g in lines[b + 1:cap]):
                        found.add("before")
                    elif a > cap and all(not g.strip() for g in lines[cap + 1:a]):
                        found.add("after")
                if len(found) == 1:
                    tally[found.pop()] += 1
    return "before" if tally["before"] >= tally["after"] else "after"


def occurrences(text, quote):
    pos, out = text.find(quote), []
    while pos != -1:
        out.append(pos)
        pos = text.find(quote, pos + 1)
    return out


def check_location(r, where, loc, paper):
    """Validate one gold location. Returns normalized info dict or None."""
    if not check_fields(r, where, loc, LOC_FIELDS, LOC_OPTIONAL):
        return None
    idx, title, table, quote, role = (loc[k] for k in
                                      ("section_index", "section_title", "table", "quote", "role"))
    if role not in ROLES:
        r.err(where, "role '%s' not in %s" % (role, "/".join(ROLES)))
    if not 0 <= idx < len(paper.sections):
        r.err(where, "section_index %d out of range 0..%d" % (idx, len(paper.sections) - 1))
        return None
    sec = paper.sections[idx]
    if title != sec["title"]:
        r.err(where, "section_title %r does not match sections[%d].title %r" % (title, idx, sec["title"]))
    if quote != quote.strip():
        r.err(where, "quote has leading/trailing whitespace")
    if not QUOTE_MIN <= len(quote) <= QUOTE_MAX:
        r.err(where, "quote length %d outside %d-%d chars" % (len(quote), QUOTE_MIN, QUOTE_MAX))
    text = sec["text"]
    occ = occurrences(text, quote) if quote else []
    if not occ:
        r.err(where, "quote is not an exact substring of sections[%d].text" % idx)
    else:
        lines, blocks, caps = table_blocks(text)
        row_lines = {i for a, b in blocks for i in range(a, b + 1)}

        def line_span(p):
            first = text.count("\n", 0, p)
            return range(first, first + quote.count("\n") + 1)
        if table is None:
            if any(all(i in row_lines for i in line_span(p)) for p in occ):
                r.warn(where, "quote lies inside a table row but table is null; set table to 'Table N'")
        else:
            m = re.fullmatch(r"Table (\d+)", table)
            if not m:
                r.err(where, "table must be null or 'Table N', got %r" % table)
            elif int(m.group(1)) not in caps:
                r.err(where, "sections[%d] has no caption line 'Table %s:' (is the table in another section?)"
                      % (idx, m.group(1)))
            else:
                n = int(m.group(1))
                allowed = set()
                for cap in caps[n]:
                    allowed.add(cap)
                    for a, b in adjacent_blocks(lines, blocks, cap, paper.table_style):
                        allowed.update(range(a, b + 1))
                if not any(all(i in allowed for i in line_span(p)) for p in occ):
                    r.err(where, "quote is not in the rows or caption of Table %d in sections[%d]" % (n, idx))
    return {"index": idx, "role": role, "table": table, "quote": quote, "part": loc.get("part"),
            "appendix": bool(sec.get("appendix")), "key": paper.keys[idx]}


# --------------------------------------------------------- shared qa checks

def check_str_list(r, where, name, v, nonempty=True):
    if not isinstance(v, list):
        return []
    if nonempty and not v:
        r.err(where, "'%s' must not be empty" % name)
    out = []
    for i, x in enumerate(v):
        if not isinstance(x, str) or not x.strip():
            r.err(where, "%s[%d] must be a non-empty string" % (name, i))
        else:
            out.append(x)
    return out


def check_common(r, where, q, paper, category, followup=False):
    """Checks shared by questions and follow-up turn2. Returns (locs, required)."""
    if not q["question"].strip():
        r.err(where, "question is empty")
    n = count_sentences(q["answer_key"])
    if n < 1 or n > 4:
        r.err(where, "answer_key must be 1-4 sentences (counted %d)" % n)
    required = check_str_list(r, where, "required", q["required"])
    forbidden = check_str_list(r, where, "forbidden", q["forbidden"])
    for fb in forbidden:
        fn = extract_numbers(fb)
        for fact in required:
            rn = extract_numbers(fact)
            if rn and rn <= fn:
                r.warn(where, "forbidden entry %r contains all numbers of required fact %r; "
                       "a correct answer could trip it" % (fb[:60], fact[:60]))
    pc = q["partial_credit"].strip()
    if not pc:
        r.err(where, "partial_credit must be 'none' or a rule")
    elif pc != "none" and len(pc) < 10:
        r.err(where, "partial_credit must be exactly 'none' or a rule sentence, got %r" % pc)

    locs = []
    raw = q["gold_locations"]
    for i, loc in enumerate(raw):
        info = check_location(r, "%s.gold_locations[%d]" % (where, i), loc, paper)
        if info:
            locs.append(info)
    seen = set()
    for l in locs:
        k = (l["index"], l["quote"])
        if k in seen:
            r.err(where, "duplicate gold location (section %d, same quote)" % l["index"])
        seen.add(k)

    roles = [l["role"] for l in locs]
    nprim, npart = roles.count("primary"), roles.count("part")
    cat = category
    if cat == "not_in_paper":
        if raw:
            r.err(where, "not_in_paper must have gold_locations []")
        if q["cited_single"]:
            r.err(where, "not_in_paper must have cited_single false")
        return locs, required
    if cat in PART_CATEGORIES:
        # only cross_section needs its parts apart; an explanation or a double question may sit in one section
        check_parts(r, where, locs, raw, cat, apart=cat == "cross_section")
        if nprim:
            r.err(where, "%s must not have a 'primary' location; use role 'part' (and 'equivalent' with the part number)" % cat)
        if q["cited_single"]:
            r.err(where, "%s must have cited_single false" % cat)
    else:
        if npart:
            r.err(where, "role 'part' is only for cross_section")
        if any(l["part"] is not None for l in locs):
            r.err(where, "field 'part' is only for cross_section locations")
        if nprim != 1 and len(locs) == len(raw):
            r.err(where, "exactly one 'primary' location required (got %d)" % nprim)
        if q["cited_single"] != (nprim == 1):
            r.err(where, "cited_single must be %s (true iff one primary location answers alone)"
                  % str(nprim == 1).lower())
    return locs, required


def check_parts(r, where, locs, raw, cat, apart):
    parts = [l for l in locs if l["role"] == "part"]
    if len(parts) < 2:
        r.err(where, "%s needs 2+ 'part' locations (got %d)" % (cat, len(parts)))
    elif apart and len({l["key"] for l in parts}) < 2:
        r.err(where, "cross_section parts must come from different top-level sections")
    if len(locs) != len(raw):
        return
    for l in locs:
        if l["part"] is None:
            r.err(where, "every %s location needs an integer 'part' (section %d has none)" % (cat, l["index"]))
    nums = [l["part"] for l in parts]
    if None not in nums and sorted(nums) != list(range(1, len(parts) + 1)):
        r.err(where, "role 'part' items must have distinct part numbers 1..%d (got %s)" % (len(parts), nums))
    for l in locs:
        if l["role"] == "equivalent" and l["part"] is not None and l["part"] not in nums:
            r.err(where, "equivalent in section %d names part %d, which no 'part' item has" % (l["index"], l["part"]))
    if None in nums or not apart:
        return
    # An equivalent can replace a part on its own, so a section that holds some location of every part
    # answers the whole item even when the 'part' quotes sit in different sections.
    by_part = {}
    for l in locs:
        if l["part"] in nums:
            by_part.setdefault(l["part"], set()).add(l["key"])
    common = set.intersection(*by_part.values()) if len(by_part) >= 2 else set()
    if common:
        r.err(where, "cross_section: top-level section %s covers every part (via parts or equivalents); "
                     "one section answers it" % sorted(common))


_NOTE_WORDS = re.compile(r"derived|computed|difference|sum|ratio|rounded|implied", re.I)


def note_ok(note):
    """A note only excuses a derived number if it is substantial and mentions how it was derived."""
    return len(note.strip()) >= 15 and bool(_NOTE_WORDS.search(note))


def check_table_row(r, where, required, locs):
    """table_lookup: the required number should identify one cell of a crowded row."""
    req = set()
    for fact in required:
        req |= extract_numbers(fact)
    for l in locs:
        if l["role"] != "primary" or l["table"] is None:
            continue
        qn = extract_numbers(l["quote"])
        for n in sorted(req & qn):
            cols = []
            for seg in l["quote"].split(";"):
                if " = " in seg:
                    col, _, v = seg.partition(" = ")
                    if n in extract_numbers(v):
                        cols.append(col.strip(" -"))
            others = len(re.findall(r"\d+(?:[.,]\d+)*", normalize_math(l["quote"]))) - 1
            if others >= 3:
                r.warn(where, "required number %s sits in a row with %d other numbers; matched column(s): %s; "
                       "confirm this is the intended cell and that the question names the column"
                       % (n, others, cols or "unknown (row is not in 'Col = v' form)"))


def check_numbers(r, where, required, locs, note, category):
    # a figure answer is read off the picture, so its numbers are in no quote; the note says what to read
    if category in ("not_in_paper", "figure"):
        return
    quote_nums = set()
    for l in locs:
        quote_nums |= extract_numbers(l["quote"])
    for fact in required:
        for n in sorted(extract_numbers(fact)):
            if n in quote_nums:
                continue
            if note_ok(note):
                r.warn(where, "required number %s not in any gold quote; accepted as derived because of note" % n)
            else:
                r.err(where, "required number %s (in %r) is not in any gold quote; quote its source or, if "
                      "derived, add a 'note' (15+ chars) saying how: derived/computed/difference/sum/ratio/"
                      "rounded/implied" % (n, fact))
    check_equivalents(r, where, required, locs, note, category)


def check_equivalents(r, where, required, locs, note, category):
    """An equivalent (or part) quote must hold the numbers it is supposed to replace."""
    req = set()
    for fact in required:
        req |= extract_numbers(fact)
    if not req:
        for l in locs:
            if l["role"] in ("equivalent", "part") and category != "not_in_paper":
                r.warn(where, "%s in sections[%d]: required has no numbers, so code cannot check that "
                       "this quote supports the answer; a human must" % (l["role"], l["index"]))
        return
    for l in locs:
        if l["role"] not in ("equivalent", "part"):
            continue
        qn = extract_numbers(l["quote"])
        if category in PART_CATEGORIES:
            # numbers owed by this location's part: those in the part's own role=part quote
            owed = req & set().union(*[extract_numbers(x["quote"]) for x in locs
                                       if x["role"] == "part" and x["part"] == l["part"]])
            if not owed:
                if l["role"] == "equivalent":
                    # the part it replaces carries no required number, so there is nothing
                    # to compare numerically; falling back to all of req would blame it
                    # for numbers that belong to the other parts
                    r.warn(where, "equivalent in sections[%d] replaces part %s, whose own quote holds none "
                           "of the required numbers; code cannot check that this quote supports that part; "
                           "a human must" % (l["index"], l["part"]))
                    continue
                owed = req
        else:
            prim = [x for x in locs if x["role"] == "primary"]
            owed = (req & extract_numbers(prim[0]["quote"])) if prim else set()
            owed = owed or req
        hit = owed & qn
        if hit == owed:
            continue
        what = "%s in sections[%d]" % (l["role"], l["index"])
        if not hit:
            msg = "%s holds none of the required numbers %s" % (what, sorted(owed))
            if l["role"] == "part":
                r.warn(where, msg + " (a part may carry a non-numeric fact; confirm)")
            elif note_ok(note):
                r.warn(where, msg + "; accepted because of note")
            else:
                r.err(where, msg + "; an equivalent must fully cover the answer (or add a derivation note)")
        elif l["role"] == "equivalent":
            r.warn(where, "%s holds only some of the required numbers (missing %s); "
                   "an equivalent must fully cover its answer" % (what, sorted(owed - hit)))


# --------------------------------------------------------------- the checker

def check_multi(r, where, required, locs):
    """multi: each thing asked has its own required points, tied to its part by a letter."""
    nums = {l["part"] for l in locs if l["role"] == "part" and l["part"] is not None}
    want = {chr(ord("A") + n - 1) for n in nums if 1 <= n <= 26}
    got = [re.match(r"Part ([A-Z]): ", f) for f in required]
    if not all(got) or {m.group(1) for m in got} != want:
        r.err(where, "multi: every required entry starts 'Part X: ' and each part has one (part 1 = A, 2 = B, ...); "
                     "parts need %s" % sorted(want))
        return
    nums = {}  # part letter -> numbers in its quotes and equivalents
    for l in locs:
        if l["part"] in range(1, 27):
            nums.setdefault(chr(ord("A") + l["part"] - 1), set()).update(extract_numbers(l["quote"]))
    for fact, m in zip(required, got):
        own = m.group(1)
        others = set().union(*(v for k, v in nums.items() if k != own))
        for n in sorted((extract_numbers(fact[m.end():]) - nums.get(own, set())) & others):
            r.err(where, "multi: number %s of a Part %s point is quoted only for another part" % (n, own))


def validate(paper_d, g):
    """Return (errors, warnings) lists of formatted lines."""
    r = Report()
    paper = load_paper(paper_d)
    if not isinstance(g, dict):
        r.err("file", "top level must be an object")
        return r.errors, r.warnings
    top = {"schema_version": int, "paper": str, "split": str, "questions": list, "followups": list}
    if not check_fields(r, "file", g, top):
        return r.errors, r.warnings
    if g["schema_version"] != 1:
        r.err("file", "schema_version must be 1")
    if g["paper"] != paper.id:
        r.err("file", "paper %r does not match paper JSON id %r" % (g["paper"], paper.id))
    long = paper.id in LONG_SPLITS
    splits = LONG_SPLITS if long else SPLITS
    if paper.id not in splits:
        r.err("file", "paper %r is not one of the known papers %s" % (paper.id, sorted({**SPLITS, **LONG_SPLITS})))
    expect_split = splits.get(paper.id)
    if expect_split and g["split"] != expect_split:
        r.err("file", "split must be %r for %s, got %r" % (expect_split, paper.id, g["split"]))
    if g["split"] not in ("dev", "heldout"):
        r.err("file", "split must be 'dev' or 'heldout'")

    qs, fs = g["questions"], g["followups"]
    n_questions, n_followups = (LONG_N_QUESTIONS, 0) if long else (N_QUESTIONS, N_FOLLOWUPS)
    min_paraphrased = LONG_MIN_PARAPHRASED if long else MIN_PARAPHRASED
    categories = list(LONG_COUNTS) if long else CATEGORIES
    if len(qs) != n_questions:
        r.err("file", "expected %d questions, got %d" % (n_questions, len(qs)))
    if len(fs) != n_followups:
        r.err("file", "expected %d followups, got %d" % (n_followups, len(fs)))

    pool = []  # (where, text) for duplicate detection
    cat_count = {}
    para_cats = []
    for i, q in enumerate(qs):
        qid = "q%02d" % (i + 1)
        where = (q.get("id") if isinstance(q, dict) and isinstance(q.get("id"), str) else qid)
        if not check_fields(r, where, q, QUESTION_FIELDS, QUESTION_OPTIONAL):
            continue
        want = "%s-%s" % (paper.id, qid)
        if q["id"] != want:
            r.err(where, "id must be %r (position %d)" % (want, i + 1))
        if q["paper"] != paper.id:
            r.err(where, "paper %r != %r" % (q["paper"], paper.id))
        if q["split"] != g["split"]:
            r.err(where, "split %r != file split %r" % (q["split"], g["split"]))
        cat = q["category"]
        if cat not in categories:
            r.err(where, "unknown category %r" % cat)
            continue
        cat_count[cat] = cat_count.get(cat, 0) + 1
        locs, required = check_common(r, where, q, paper, cat)
        note = (q.get("note") or "").strip() if isinstance(q.get("note"), str) else ""
        check_numbers(r, where, required, locs, note, cat)
        check_category_rules(r, where, cat, locs, paper)
        if cat == "figure" and len(note) < 15:
            r.err(where, "figure needs a 'note' (15+ chars) saying what must be read from the picture")
        if cat == "multi":
            check_multi(r, where, required, locs)
        if cat == "table_lookup":
            check_table_row(r, where, required, locs)
        if q["paraphrased"]:
            para_cats.append(cat)
            qw = content_words(q["question"])
            if qw and locs:
                qt = content_words(" ".join(l["quote"] for l in locs))
                ov = len(qw & qt) / len(qw)
                if ov >= PARA_OVERLAP_WARN:
                    r.warn(where, "paraphrased=true but %.0f%% of the question's content words appear in the quote"
                           % (100 * ov))
        if cat == "not_in_paper":
            check_not_in_paper(r, where, q["question"], paper)
        pool.append((where, q["question"]))
        if cat != "not_in_paper":
            warn_collisions(r, where, required, locs, paper, cat)

    exp = LONG_COUNTS if long else COUNTS if paper.has_appendix else COUNTS_NO_APPENDIX
    for cat in categories:
        if cat_count.get(cat, 0) != exp[cat] and len(qs) == n_questions:
            r.err("file", "category %s: expected %d, got %d%s" % (
                cat, exp[cat], cat_count.get(cat, 0),
                "" if paper.has_appendix else " (paper has no appendix)"))
    if len(para_cats) < min_paraphrased:
        r.err("file", "need at least %d paraphrased=true questions, got %d" % (min_paraphrased, len(para_cats)))
    elif len(set(para_cats)) < MIN_PARAPHRASED_CATEGORIES:
        r.err("file", "paraphrased questions must span at least %d categories, got %d"
              % (MIN_PARAPHRASED_CATEGORIES, len(set(para_cats))))

    for i, f in enumerate(fs):
        fid = "f%02d" % (i + 1)
        where = (f.get("id") if isinstance(f, dict) and isinstance(f.get("id"), str) else fid)
        ff = {"id": str, "paper": str, "split": str, "turn1": dict, "turn2": dict}
        if not check_fields(r, where, f, ff):
            continue
        if f["id"] != "%s-%s" % (paper.id, fid):
            r.err(where, "id must be %r" % ("%s-%s" % (paper.id, fid)))
        if f["paper"] != paper.id:
            r.err(where, "paper %r != %r" % (f["paper"], paper.id))
        if f["split"] != g["split"]:
            r.err(where, "split %r != file split %r" % (f["split"], g["split"]))
        t1, t2 = f["turn1"], f["turn2"]
        ok1 = check_fields(r, where + ".turn1", t1, TURN1_FIELDS)
        ok2 = check_fields(r, where + ".turn2", t2, TURN2_FIELDS, TURN2_OPTIONAL)
        if ok1:
            if not t1["question"].strip() or not t1["answer_key"].strip():
                r.err(where + ".turn1", "question and answer_key must be non-empty")
            pool.append((where + ".turn1", t1["question"]))
        if ok2:
            w2 = where + ".turn2"
            cat = "followup"
            locs, required = check_followup(r, w2, t2, paper)
            note = (t2.get("note") or "").strip() if isinstance(t2.get("note"), str) else ""
            cat = "cross_section" if any(l["role"] == "part" for l in locs) else "followup"
            check_numbers(r, w2, required, locs, note, cat)
            wcat = cat
            warn_collisions(r, w2, required, locs, paper, wcat)
            pool.append((w2, t2["question"]))
            if ok1 and t1["question"].strip().lower() == t2["question"].strip().lower():
                r.err(w2, "turn2 question identical to turn1")

    check_duplicates(r, pool)
    return r.errors, r.warnings


def check_followup(r, where, t2, paper):
    # Same rules as a non-cross question, except a cross-section turn2 may use parts.
    nparts = sum(1 for l in t2["gold_locations"] if isinstance(l, dict) and l.get("role") == "part")
    cat = "cross_section" if nparts else "followup"  # no primary: parts scheme applies
    locs, required = check_common(r, where, t2, paper, cat)
    if not t2["gold_locations"]:
        r.err(where, "turn2 needs gold_locations (not_in_paper follow-ups are not allowed)")
    return locs, required


# A caption label at the start of the quote (after panel letters, if any). Anchored, so that prose
# which only mentions a figure is not taken for its caption.
_CAPTION = re.compile(r"(?:\([a-z]\)\s*)*fig(?:ure|\.)?\s*(?:[A-Z]\.?)?\d+(?:\.\d+)*\s*[:.|]", re.I)


def check_category_rules(r, where, cat, locs, paper):
    if not locs:
        return
    prim = [l for l in locs if l["role"] == "primary"]
    if cat == "figure":
        for l in prim:
            if not _CAPTION.match(l["quote"]):
                r.err(where, "figure primary must quote the figure's caption ('Figure N ...')")
    if cat == "table_lookup":
        if prim and prim[0]["table"] is None:
            r.err(where, "table_lookup primary location must name a table")
    if cat == "single_fact":
        for l in prim:
            if l["appendix"]:
                r.err(where, "single_fact primary must be in the main text, not an appendix")
            if l["table"] is not None:
                r.err(where, "single_fact primary must be prose (table null)")
    if cat == "appendix_only":
        for l in locs:
            if not l["appendix"]:
                r.err(where, "appendix_only location in sections[%d] is not an appendix section" % l["index"])


def warn_collisions(r, where, required, locs, paper, cat):
    nums = set()
    for fact in required:
        nums |= collision_numbers(fact)
    if not nums:
        return
    gold_idx = {l["index"] for l in locs}  # includes listed equivalents
    if cat == "appendix_only":
        hits = [i for i, t in enumerate(paper.texts)
                if not paper.sections[i].get("appendix") and nums & extract_numbers(t)]
        if hits:
            r.warn(where, "appendix_only number(s) %s also appear in main-text sections %s; "
                   "confirm the answer truly needs the appendix" % (sorted(nums & set().union(
                       *[extract_numbers(paper.texts[i]) for i in hits])), hits[:6]))
    if cat in PART_CATEGORIES:
        groups = {}
        for l in locs:
            if l["part"] is not None:
                groups.setdefault(l["part"], set()).update(extract_numbers(l["quote"]))
        checks = [(p, nums & qn) for p, qn in sorted(groups.items())]
    else:
        checks = [(None, nums)]
    for part, ns in checks:
        if not ns:
            continue
        others = [i for i, t in enumerate(paper.texts)
                  if i not in gold_idx and ns <= extract_numbers(t)]
        if others:
            r.warn(where, "sections %s also contain all required numbers %s%s but are not listed; "
                   "add as equivalent if they answer fully, or make the question more specific"
                   % (others[:8] + (["..."] if len(others) > 8 else []), sorted(ns),
                      "" if part is None else " of part %d" % part))


_REVEAL = re.compile(r"not (?:mentioned|in the paper|reported|covered)|isn't (?:mentioned|in the paper)|"
                     r"does not appear|missing from the paper", re.I)


def check_not_in_paper(r, where, question, paper):
    if _REVEAL.search(question):
        r.warn(where, "question wording hints that the answer is missing from the paper")
    words = {w for w in content_words(question) if len(w) >= 5}
    if len(words) < 3:
        return
    best, best_i = 0.0, -1
    for i, t in enumerate(paper.texts):
        tw = content_words(t)
        ov = len(words & tw) / len(words)
        if ov > best:
            best, best_i = ov, i
    if best >= 0.9:
        r.warn(where, "all/most long words of the question appear together in sections[%d]; "
               "double-check the answer is really absent" % best_i)


def check_duplicates(r, pool):
    sets = [(w, content_words(t), t) for w, t in pool]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            (wa, sa, ta), (wb, sb, tb) = sets[i], sets[j]
            if re.sub(r"\W+", " ", ta.lower()).strip() == re.sub(r"\W+", " ", tb.lower()).strip():
                r.err(wa, "duplicate question text of %s" % wb)
                continue
            if sa and sb:
                jac = len(sa & sb) / len(sa | sb)
                if jac >= DUP_JACCARD_WARN:
                    r.warn(wa, "near-duplicate of %s (word overlap %.2f)" % (wb, jac))


# ---------------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate a paper-tutor goldens file.")
    ap.add_argument("--paper", required=True, help="the paper's JSON (id, title, sections, chunks)")
    ap.add_argument("goldens", help="goldens JSON to check")
    a = ap.parse_args(argv)
    try:
        with open(a.paper, encoding="utf-8") as f:
            paper = json.load(f)
        paper_obj = load_paper(paper)  # fail early with a clear message
    except (OSError, ValueError) as e:
        print("ERROR paper: %s" % e)
        return 2
    try:
        with open(a.goldens, encoding="utf-8") as f:
            g = json.load(f)
    except (OSError, ValueError) as e:
        print("ERROR goldens: cannot read/parse %s: %s" % (a.goldens, e))
        return 1
    errors, warnings = validate(paper, g)
    for line in errors + warnings:
        print(line)
    print("%d error(s), %d warning(s)" % (len(errors), len(warnings)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
