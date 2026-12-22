"""Citations: how an answer points into a paper, and the checks on it. Pure and standard library only.

What the model reads marks each block at its start (`[b22] text...`), and it cites with `[b22]` or
`[b22 "short exact quote"]`. `check` says for every citation whether the block exists, the quote is in it and the
numbers of its sentence are in it, and which sentences state a number without citing anything. None of this proves
a statement is right; it proves where the words and numbers can be found.

web/cite.js reads the same syntax to draw the chips: a change to the syntax is a change to both.
"""
import re
import unicodedata
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

# ---- numbers ------------------------------------------------------------------
# A number counts as unverified only if it appears in none of the texts it is checked against. That does not prove it
# sits in the right cell.
NUM_RX = re.compile(r"(?:(?<![\w.])([+\-\u2212]))?(?<![\d.])(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(%|[kKmM](?![A-Za-z]))?")
LATEX_NOISE = re.compile(r"\\frac\{\d+\}\{\d+\}|[_^]\{?\d+\}?")


def num_values(m):
    """The values a matched number can mean: 97% is 97 and 0.97, 1.2k is 1200."""
    raw = m.group(2).replace(",", "")
    try:
        v = Decimal("0" + raw if raw.startswith(".") else raw)
    except InvalidOperation:
        return set()
    suf = (m.group(3) or "").lower()
    vals = {v}
    if suf == "%":
        vals.add(v / 100)
    elif suf == "k":
        vals = {v * 1000}
    elif suf == "m":
        vals = {v * 1000000}
    return {x.normalize() for x in vals}


def number_keys(text):
    pos, neg = set(), set()
    for m in NUM_RX.finditer(text):
        (neg if m.group(1) in ("-", "\u2212") else pos).update(num_values(m))
    return pos, neg


def supported(m, pos, neg):
    vals, sign = num_values(m), m.group(1)
    if sign in ("-", "\u2212"):
        return bool(vals & neg)
    if sign == "+":
        return bool(vals & pos)
    return bool(vals & (pos | neg))


# An amount may have its magnitude written out: "$0.54 million" is 540,000.
_MAGNITUDE = re.compile(r"(?:\s|\\[ ,;])*-?(thousand|million|billion|trillion)\b", re.I)
_TIMES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}


def amount(m):
    """The value of a match followed by a magnitude word, or None."""
    word = None if m.group(3) else _MAGNITUDE.match(m.string, m.end())
    if not word:
        return None
    try:
        return (Decimal(m.group(2).replace(",", "")) * _TIMES[word.group(1).lower()]).normalize()
    except InvalidOperation:
        return None


def amount_keys(text):
    """`number_keys`, plus the written-out amounts of `text` in full."""
    pos, neg = number_keys(text)
    for m in NUM_RX.finditer(text):
        v = amount(m)
        if v is not None:
            (neg if m.group(1) in ("-", "\u2212") else pos).add(v)
    return pos, neg


def amount_supported(m, pos, neg):
    """`supported`, where a match followed by a magnitude word may also be met by the amount in full."""
    v = amount(m)
    if supported(m, pos, neg):
        return True
    if v is None:
        return False
    return v in (neg if m.group(1) in ("-", "\u2212") else pos | neg)


# ---- tags -----------------------------------------------------------------------
TAG_ID = re.compile(r"\[(b\d+)")
# Paper text that would read as a tag or a citation: its bracket is turned round where paper text enters, whatever
# follows the id (a quote holding brackets, a line break, any length).
_LOOKALIKE = re.compile(r"\[(?=\s*b\d+)")


def defuse_tags(text):
    return _LOOKALIKE.sub("(", text)


def strip_ids(text):
    """`text` with the block ids taken out of its tags, so `b22` is never read as the number 22."""
    return TAG_ID.sub("[", text)


def tagged(block_id, text):
    # A block that opens with a table row keeps the tag on its own line, so the row still reads as a row.
    return f"[{block_id}]" + ("\n" if text.startswith("- ") else " ") + text


# Said again after the paper: a small model loses a rule that sits before tens of thousands of tokens. The line on
# tables is there because a citation asked for in one breath with the value made it take the cell next to the right one.
REMINDER = ('=== HOW TO ANSWER ===\n'
            'For a value from a table, first name its row and its column as the table writes them, then give the value.\n'
            'End every sentence about the paper with the id of its block, such as [b12]; '
            'for a number or a specific fact, [b12 "short exact quote"].')
_OPENING_TAG = re.compile(r"\[(b\d+)\]")


def carry_tags(parts):
    """`parts` are lists of units of one tagged text, cut for length: a part that starts inside a block starts with
    that block's id again."""
    last = None
    for part in parts:
        first = next((u for u in part if u.strip()), "")
        if last and first and not _OPENING_TAG.match(first):
            part.insert(0, f"[{last}]")
        for unit in part:
            m = _OPENING_TAG.match(unit)
            if m:
                last = m.group(1)
    return parts


# ---- parsing --------------------------------------------------------------------
_QUOTE = r'(?:"(?P<q1>(?:[^"\n]|"(?!\s*\]))*)"|“(?P<q2>[^”\n]*(?:”(?!\s*\])[^”\n]*)*)”)'
# Ids in one bracket may be joined by a comma, "and" or "&", and each may name its page: `[b12, p. 7]`, `[b12 and b3]`.
_PAGE_WORDS = r"(?:\s*[,;]?\s*(?:pp?\.|pg\.|pages?\b)\s*\d+(?:\s*[-–]\s*\d+)?)?"
_JOIN = r"\s*(?:[,;]\s*(?:and\b|&)?|&|and\b)\s*"
_IDS = r"b\d+" + _PAGE_WORDS + "(?:" + _JOIN + r"b\d+" + _PAGE_WORDS + ")*"
# Code and math are matched first, left to right, so nothing inside them is taken for a citation; a citation's quote is
# consumed with it, so a `$` or a backtick inside a quote starts nothing.
_SCAN = re.compile(
    r"(?P<skip>```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\n]*`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
    r"|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$]))"
    r"|(?P<cite>\[(?P<ids>" + _IDS + r")(?![\w])(?:\s*[:,]?\s*" + _QUOTE + r"\s*\]|(?P<rest>[^\[\]\n]*)\]))")


_PIECES = re.compile(r'(?<=["”])(?:\s*[,;&]\s*|\s+and\s+)(?=b\d+\b)')   # [b1 "…", b2 "…"]: two quotes in one bracket
_PIECE = re.compile(r"\s*(?P<ids>" + _IDS + r")(?!\w)(?:\s*[:,]?\s*" + _QUOTE + r"\s*|(?P<rest>[\s\S]*))\Z")
_QUOTE_MARKS = " \t:,;\"'“”‘’"


def parse(answer):
    """The citations of an answer in order, one per id: {id, quote (or None), start, end, malformed, group}. `[b1, b2]`
    is two citations at one place. Whatever else follows the ids inside the brackets marks them malformed and is taken
    as the quote, so it is checked rather than lost. A quote goes to the first id of its list; `group` numbers the ids
    that share it."""
    out, group = [], 0
    for m in _SCAN.finditer(answer):
        if m.group("skip"):
            continue
        for piece in _PIECES.split(m.group(0)[1:-1]):
            p = _PIECE.match(piece)
            if not p:
                continue
            quote = p.group("q1") if p.group("q1") is not None else p.group("q2")
            rest = (p.group("rest") or "").strip()
            if quote is None:
                quote = rest.strip(_QUOTE_MARKS)
                quote = quote if re.search(r"\w", quote) else None
            group += 1
            for i, bid in enumerate(re.findall(r"b\d+", p.group("ids"))):
                out.append({"id": bid, "quote": ((quote or "").strip() or None) if i == 0 else None,
                            "start": m.start(), "end": m.end(), "malformed": bool(rest), "group": group})
    return out


def replace(answer, pages):
    """The answer with every citation written as "(p. 5)", for text that leaves the app; adjacent ones share the
    brackets, and one that points nowhere disappears. `pages` maps a block id to its page."""
    spans = []   # [start, end, [pages]] of runs of citations with nothing but spaces between them
    for c in parse(answer):
        if spans and (c["start"] < spans[-1][1] or not answer[spans[-1][1]:c["start"]].strip(" ")):
            spans[-1][1] = max(spans[-1][1], c["end"])
        else:
            spans.append([c["start"], c["end"], []])
        p = pages.get(c["id"])
        if p is not None and p not in spans[-1][2]:
            spans[-1][2].append(p)
    out, last = [], 0
    for start, end, found in spans:
        before = answer[last:start]
        if found:
            out += [before, "(" + ", ".join(f"p. {p}" for p in found) + ")"]
        else:
            out.append(before.rstrip(" "))
        last = end
    return "".join(out) + answer[last:]


# ---- quotes ---------------------------------------------------------------------
def fold(text):
    """Text for comparing a quote with its block: ligatures and odd spaces unified, line-break hyphens joined, markup,
    quote marks and the spacing around punctuation dropped, case ignored."""
    t = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    t = re.sub(r"\\(?:text\w*|math\w+|mathrm|operatorname)\b|\\[,;:! ]", " ", t)
    t = re.sub(r"[\"'\u2018\u2019\u201c\u201d*_`$^{}\\|#]", "", t.replace("\u2212", "-"))
    t = re.sub(r"[\u2010-\u2015]", "-", t).casefold()
    t = re.sub(r"(?<=[^\W\d_])-\s*(?=[^\W\d_])", "", t)   # "estima-\ntion", and "two-stage" against "two stage"
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r" ?([^\w\s.]) ?", r"\1", t)
    return t.replace(" .", ".").strip()   # the space after a full stop stays: "in total. 48" is not "total.48"


def _at(needle, hay, start=0):
    """Where `needle` is in `hay` from `start`, not cutting a number in two: the end of the match, or -1."""
    head = r"(?<![\d.])" if needle[0].isdigit() else r"(?<!\w)" if needle[0].isalpha() else ""
    tail = r"(?!\d|\.\d)" if needle[-1].isdigit() else r"(?!\w)" if needle[-1].isalpha() else ""
    m = re.compile(head + re.escape(needle) + tail).search(hay, start)
    return m.end() if m else -1


def _words(s):
    return re.findall(r"\d+(?:\.\d+)?|\w+", s)


def _cells(row):
    """The folded cells of a table row, the first one also without its "[group]" label."""
    cells = row[2:].split(";")
    cells.append(re.sub(r"^\s*\[[^\]]*\]", "", cells[0]))
    return {fold(c).strip(" .,:") for c in cells}


def quote_in(quote, text):
    """Whether `quote` is in `text`. An ellipsis stands for left-out words. In a table (lines that start "- "), a quote
    of cells that are not next to each other also counts when every one of its words is in one line; a quote of
    `key = value` must give whole cells of one row, or a value would pass under another column's name."""
    quote = re.sub(r"^\s*-\s+", "", quote)   # a row copied with its dash
    parts = [re.sub(r"^(?:[ ,;:]|\.(?!\d))+|[ .,;:]+$", "", p) for p in re.split(r"\.{3}|\u2026", fold(quote))]
    parts = [p for p in parts if p]
    if not parts:
        return True
    lines = text.split("\n")
    rows = [line for line in lines if line.startswith("- ")]
    cellwise = bool(rows) and any("=" in p for p in parts)
    hay, at = fold("\n".join(x for x in lines if not x.startswith("- ")) if cellwise else text), 0
    for p in parts:
        at = _at(p, hay, at)
        if at < 0:
            break
    else:
        return True
    if not rows:
        return False
    if cellwise:
        # Cells are joined with ";" in the block; a comma before the next `key =` is read the same way.
        pieces = [c.strip(" .,:") for p in parts for c in re.split(r";|,(?=[^,;=]*=)", p)]
        for row in rows:
            cells, words = _cells(row), set(_words(fold(row)))
            if all(c in cells if "=" in c else set(_words(c)) <= words for c in pieces if c):
                return True
        return False
    words = _words(" ".join(parts))
    return any(words and set(words) <= set(_words(fold(line))) for line in lines)


# ---- sentences ------------------------------------------------------------------
_MARK = "\x00"
_ABBREV = re.compile(r"(?:\bet al|\bfigs?|\beqs?|\bsecs?|\bapp|\bvs|\be\.g|\bi\.e|\bcf|\bno|\btab|\bapprox|\bpp?)\.$", re.I)
_SPLIT = re.compile(r"(?<=[.!?])(?<![\d\s]\.\.)[\"')\]*_]*\s+(?=[\x00\"'(*_]*[A-Z0-9\x00])")


def _sentences(text):
    """[(text, citation indexes)] of an answer whose citations are written as \\x00<i>\\x00. A citation that stands after a
    sentence's full stop, or on a line of its own, belongs to that sentence. Heading lines claim nothing; the lines of
    a Markdown table are one piece, with the citation on the line under it."""
    lines, in_table = [], False
    for line in text.split("\n"):
        if re.match(r"\s*#{1,6}\s", line) and _MARK not in line:
            in_table = False
            continue
        table = line.lstrip().startswith("|")
        if table and in_table:
            lines[-1][0] += " " + line
        else:
            lines.append([line, table])
        in_table = table
    out = []
    for line, table in lines:
        # list markers, and a number that labels its line ("**2**: partly"), are not claims
        line = re.sub(r"^\s*(?:(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)\s*)?(?:[*_]+\d+[.)](?=\s))?"
                      r"(?:[*_]*\d+[*_]*\s*:(?=[*_]*\s))?", "", line)
        parts, start = [], 0
        for m in [] if table else _SPLIT.finditer(line):
            if not _ABBREV.search(line[start:m.start()]):
                parts.append(line[start:m.end()])
                start = m.end()
        parts.append(line[start:])
        for n, s in enumerate(parts):
            lead = re.match(r"(?:\s*\x00\d+\x00)*[\s.,;:]*", s).group(0)
            # A citation that opens its line goes to the line above only when nothing else is on the line.
            if out and _MARK in lead and (n or not s[len(lead):].strip()):
                out[-1][1].extend(int(i) for i in re.findall(r"\x00(\d+)\x00", lead))
                s = s[len(lead):]
            ids = [int(i) for i in re.findall(r"\x00(\d+)\x00", s)]
            s = re.sub(r"\s*\x00\d+\x00", "", s).strip()
            if s or ids:
                out.append([s, ids])
    return out


# "Table 2", "Section 3.1", "p. 5": a place, not a quantity.
_NUMBERED = r"\s*(?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?"
_REFERENCE = re.compile(
    r"(?<![A-Za-z])(?:"
    # only a plural word names a list of places: "In Table 2, 48 plots" counts its plots
    r"(?:tables|figures|figs\.?|sections|secs\.?|eqs\.?|equations|appendices|steps|algorithms|lines|pages|pp\.)" + _NUMBERED +
    r"(?:\s*(?:and|or|to|,|-|–)\s*\d+(?:\.\d+)*[a-z]?(?![\w%]|\.\d))*"
    r"|(?:table|tab\.|figure|fig\.?|section|sec\.?|§|eq\.?|equation|appendix|step|algorithm|line|page|p\.)" + _NUMBERED +
    r"(?:\s*[-–]\s*\d+(?:\.\d+)*[a-z]?(?![\w%.]))?)", re.I)
_GENERAL = re.compile(r"^\W*general knowledge\b", re.I)
# A blank line between a Markdown table and the citation under it does not part them.
_TABLE_CITE = re.compile(r"(?m)^([ \t]*\|.*)\n(?:[ \t]*\n)+(?=[ \t]*(?:\x00\d+\x00[ \t.,;]*)+$)")
_DISPLAY = re.compile(r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]")   # code and set formulas
_MATH = re.compile(r"```[\s\S]*?(?:```|\Z)|`[^`\n]*`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
                   r"|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$])")


def _claimed(sentence):
    """The number matches of a sentence that state something: not the number of a table or section, and not one inside
    a name such as "GPT-4", "L12" or "R@5"."""
    s = LATEX_NOISE.sub(" ", _REFERENCE.sub(" ", sentence))
    return [m for m in NUM_RX.finditer(s)
            if not re.search(r"[^\W\d_][\-_.@]?$", s[:m.start()]) and not _marker(s, m)]


def _marker(s, m):
    """Whether a number is a list marker inside a line: "1) ... 2) ...", as opposed to "(n = 2)"."""
    before = s[:m.start()]
    return (s[m.end():m.end() + 1] == ")" and m.group(0).isdigit() and (not before or before[-1] in " \t:;,")
            and before.count("(") <= before.count(")")
            and not re.search(r"[=<>≈]\s*$", before))


def _value(m):
    try:
        return Decimal(m.group(2).replace(",", ""))
    except InvalidOperation:
        return None


def _significant(m):
    raw = m.group(2).replace(",", "")
    digits = raw.replace(".", "").lstrip("0")
    return len(digits if "." in raw else digits.rstrip("0"))


def _rounded(m, printed):
    """Whether a number is one of `printed` rounded to the places it is written with: "97%" for 97.35%."""
    got = _value(m)
    if got is None or m.group(1) or _significant(m) < 2:
        return False
    step = Decimal(1).scaleb(got.as_tuple().exponent)
    for x in printed:
        try:
            if x.as_tuple().exponent < got.as_tuple().exponent and x.quantize(step, ROUND_HALF_UP) == got:
                return True
        except InvalidOperation:
            pass
    return False


# Letters after a digit that make it a quantity ("2B parameters", "64GB"), not part of a name.
_UNITS = {"B", "K", "M", "G", "T", "KB", "MB", "GB", "TB", "PB", "Hz", "KHz", "MHz", "GHz", "W", "V", "A", "J", "L"}


_DATES = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec"}


def _is_name(word, paper):
    """A capitalised word the paper never writes without the capital: "Opus", not "In", "Only" or "Recall"."""
    return word not in _DATES and not re.search(r"(?<![\w\-])" + re.escape(word.lower()) + r"(?![\w\-])", paper)


def _in_name(m, paper):
    """Whether a number is part of a name the paper itself prints: digits joined to capital letters ("13F"), or a
    name and the number after it ("Opus 5.5"). Anything the paper does not print that way stays a claim."""
    s, digits = m.string, m.group(2)
    if m.group(1) or m.group(3):
        return False
    letters = re.match(r"[A-Za-z]*", s[m.end():]).group(0)
    token = re.escape(digits + letters) + r"(?![A-Za-z0-9]|[.,]\d)"
    if letters and letters[0].isupper() and letters not in _UNITS and re.search(r"(?<![\w.,])" + token, paper):
        return True
    word = re.search(r"(?<![\w\-])([A-Z][A-Za-z]+) $", s[:m.start()])
    if not word or "," in digits or _MAGNITUDE.match(s, m.end()) or re.match(r"\s*(?:%|percent\b)", s[m.end():]):
        return False
    return (_is_name(word.group(1), paper)
            and bool(re.search(r"(?<!\w)" + re.escape(word.group(1)) + " " + token, paper)))


def _computed(m, inputs):
    """Whether a number is the sum, difference, product, ratio or relative change of two supported numbers of the same
    sentence, rounded as it is written."""
    got = _value(m)
    if got is None or _significant(m) < 2:   # one digit is matched by chance far too often
        return False
    step = Decimal(1).scaleb(got.as_tuple().exponent)
    for i, a in enumerate(inputs):
        for j, b in enumerate(inputs):
            if i == j:
                continue
            made = [a + b, a - b, a * b]
            if b:
                made += [a / b, a / b * 100, (a - b) / b * 100]
            for x in made:
                try:
                    if abs(x).quantize(step) == got:
                        return True
                except InvalidOperation:
                    pass
    return False


# ---- the check ------------------------------------------------------------------
_FOOTNOTE = re.compile(r"(?<=[^\W\d_]{3})\d{1,2}(?!\w)")   # "baseline1": a footnote's digit glued to a word


def _holds(block, quote):
    texts = [block["text"]] + ([block["raw"]] if block.get("raw") else [])
    return any(quote_in(quote, t) or quote_in(quote, _FOOTNOTE.sub("", t)) for t in texts)


def _body(block):
    """The text whose numbers a block supports: what the model was shown, and the parser's rows where the shown text
    is only a pointer to another block."""
    raw = block.get("raw") or ""
    return block["text"] + ("\n" + raw if raw and "\n- " not in "\n" + block["text"] else "")


def check(answer, blocks, quotes=()):
    """`blocks` maps every id of the paper to {text, page, type, raw?}; `quotes` are the texts the reader wrote and
    selected. A number only they have never makes a citation ok; in a sentence without one it is listed apart, as
    `asked`: "in_paper" or "not_in_paper". Returns
    {items: [{id, quote, status, page, numbers?, computed?}], uncited: [{numbers, text, asked?}]}: one item per citation in
    the order of the answer, status ok | unknown | quote_not_found | number_not_found (`computed`: a number of its
    sentence is worked out from the block's numbers, not printed there), and one `uncited` entry per sentence that
    states a number and cites nothing."""
    answer = answer.replace(_MARK, "")
    found = parse(answer)
    items = []
    for c in found:
        b = blocks.get(c["id"])
        items.append({"id": c["id"], "quote": c["quote"], "status": "ok" if b else "unknown",
                      "page": b.get("page") if b else None})
    for i, (c, item) in enumerate(zip(found, items)):
        if not c["quote"]:
            continue
        # One quote for a list of blocks belongs to whichever of them holds it.
        listed = [j for j in range(i, len(found)) if found[j]["group"] == c["group"] and items[j]["status"] != "unknown"]
        holder = next((j for j in listed if _holds(blocks[items[j]["id"]], c["quote"])), None)
        if holder is None:
            if item["status"] == "ok":
                item["status"] = "quote_not_found"
        elif holder != i:
            item["quote"], items[holder]["quote"] = None, c["quote"]
    # Put a mark where each citation stood; the ids of one bracket share its place.
    marked, last = [], 0
    for i, c in enumerate(found):
        if c["start"] >= last:
            marked.append(answer[last:c["start"]])
            last = c["end"]
        marked.append(f"{_MARK}{i}{_MARK}")
    marked.append(answer[last:])
    pos_q, neg_q = amount_keys(strip_ids("\n".join(quotes)))
    paper = strip_ids("\n".join(str(b.get("text") or "") for b in blocks.values()))
    pos_p, neg_p = amount_keys(paper)
    uncited = []
    marked = _TABLE_CITE.sub(r"\1\n", "".join(marked))
    for para in re.split(r"\n[ \t]*\n", _DISPLAY.sub(" ", marked)):
        general = bool(_GENERAL.match(para))   # background the answer says is not from the paper cites nothing
        for text, ids in _sentences(para):
            if not ids and (general or _GENERAL.match(text)):
                continue
            nums = _claimed(text)
            if not nums:
                continue
            body = strip_ids("\n".join(_body(blocks[items[i]["id"]]) for i in ids if items[i]["id"] in blocks))
            p, n = amount_keys(body)
            ok = [m for m in nums if amount_supported(m, p, n)]
            printed = [v for v in map(_value, NUM_RX.finditer(body)) if v is not None]
            ok += [m for m in nums if m not in ok and _rounded(m, printed)]
            inputs = [v for v in map(_value, ok) if v is not None]
            made = [m for m in nums if m not in ok and ids and _computed(m, inputs)]
            lacking = [m for m in nums if m not in ok and m not in made and not _in_name(m, paper)]
            missing = list(dict.fromkeys(m.group(0) for m in lacking))
            if missing and not ids:
                if not refuses(text):   # "the paper does not give the cost for all 540": there is nothing to cite
                    kinds = {}
                    for m in lacking:
                        asked = None
                        if amount_supported(m, pos_q, neg_q):
                            asked = "in_paper" if amount_supported(m, pos_p, neg_p) else "not_in_paper"
                        kinds.setdefault(asked, {})[m.group(0)] = None
                    plain = _MATH.sub(" ", text)
                    uncited += [{"numbers": list(found_), "text": plain, **({"asked": k} if k else {})}
                                for k, found_ in kinds.items()]
                continue
            for i in ids:
                if made and items[i]["status"] != "unknown":
                    items[i]["computed"] = True
                if missing and items[i]["status"] == "ok":
                    items[i].update(status="number_not_found", numbers=missing)
    return {"items": items, "uncited": uncited}


# ---- refusals -------------------------------------------------------------------
# Words by which an answer says the paper does not have it. Deliberately narrow: it only triggers one more search.
REFUSAL = re.compile(
    r"\bnot (?:(?:directly |explicitly )?(?:stated|reported|mentioned|specified|provided|given|covered|discussed|"
    r"addressed|described|included|found|available) )?(?:in|by) (?:the|this) paper\b"
    r"|\b(?:the|this) paper (?:does not|doesn't|did not|didn't) (?:\w+ )?"
    r"(?:say|state|report|mention|specify|provide|give|include|discuss|address|cover|describe|contain)\b", re.I)


def refuses(answer):
    return bool(REFUSAL.search(answer))


_YES_NO = re.compile(r"\W*(?:yes|no|not quite|correct|incorrect)\W*", re.I)


def opens_with_refusal(answer):
    """Whether an answer cites nothing and its first sentence, a bare yes or no aside, says the paper does not have
    it."""
    sentences = (s for line in answer.split("\n") for s in _SPLIT.split(line.strip()))
    first = next((s for s in sentences if s and not _YES_NO.fullmatch(s)), "")
    return not parse(answer) and refuses(first)
