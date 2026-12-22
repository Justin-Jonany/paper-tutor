"""Citations: how an answer points into a paper, and the checks on it. Pure and standard library only.

What the model reads marks each block at its start (`[b22] text...`), and it cites with `[b22]` or
`[b22 "short exact quote"]`. `check` says for every citation whether the block exists, the quote is in it and the
numbers of its sentence are in it, and which sentences state a number without citing anything. None of this proves
a statement is right; it proves where the words and numbers can be found.

web/cite.js reads the same syntax to draw the chips: a change to the syntax is a change to both.
"""
import re
import unicodedata
from decimal import Decimal, InvalidOperation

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


# ---- tags -----------------------------------------------------------------------
TAG_ID = re.compile(r"\[(b\d+)")
# Paper text that would read as a tag or a citation: it is turned into round brackets where paper text enters.
_LOOKALIKE = re.compile(r"\[[ \t]*(b\d+)([^\[\]\n]{0,200})\]")


def defuse_tags(text):
    return _LOOKALIKE.sub(lambda m: f"({m.group(1)}{m.group(2)})", text)


def strip_ids(text):
    """`text` with the block ids taken out of its tags, so `b22` is never read as the number 22."""
    return TAG_ID.sub("[", text)


def tagged(block_id, text):
    # A block that opens with a table row keeps the tag on its own line, so the row still reads as a row.
    return f"[{block_id}]" + ("\n" if text.startswith("- ") else " ") + text


# ---- parsing --------------------------------------------------------------------
_QUOTE = r'(?:"(?P<q1>(?:[^"\n]|"(?!\s*\]))*)"|“(?P<q2>[^”\n]*(?:”(?!\s*\])[^”\n]*)*)”)'
# Code and math are matched first, left to right, so nothing inside them is taken for a citation; a citation's quote is
# consumed with it, so a `$` or a backtick inside a quote starts nothing.
_SCAN = re.compile(
    r"(?P<skip>```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\n]*`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
    r"|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$]))"
    r"|(?P<cite>\[(?P<ids>b\d+(?:\s*[,;]\s*b\d+)*)(?![\w])(?:\s*[:,]?\s*" + _QUOTE + r"\s*\]|(?P<rest>[^\[\]\n]*)\]))")


def parse(answer):
    """The citations of an answer in order, one per id: {id, quote (or None), start, end, malformed}. `[b1, b2]` is
    two citations at one place; whatever else follows the ids inside the brackets marks them malformed."""
    out = []
    for m in _SCAN.finditer(answer):
        if m.group("skip"):
            continue
        quote = m.group("q1") if m.group("q1") is not None else m.group("q2")
        ids = re.findall(r"b\d+", m.group("ids"))
        for i, bid in enumerate(ids):
            out.append({"id": bid, "quote": (quote.strip() or None) if quote is not None and i == 0 else None,
                        "start": m.start(), "end": m.end(), "malformed": bool((m.group("rest") or "").strip())})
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
    return re.sub(r" ?([^\w\s]) ?", r"\1", t).strip()


def _at(needle, hay, start=0):
    """Where `needle` is in `hay` from `start`, not cutting a number in two: the end of the match, or -1."""
    head = r"(?<![\d.])" if needle[0].isdigit() else ""
    tail = r"(?!\d|\.\d)" if needle[-1].isdigit() else ""
    m = re.compile(head + re.escape(needle) + tail).search(hay, start)
    return m.end() if m else -1


def quote_in(quote, text, table=False):
    """Whether `quote` is in `text`. An ellipsis stands for left-out words. For a table, a quote of cells that are not
    next to each other also counts when every one of its words is in one row (or the caption)."""
    parts = [p.strip(" .,;:") for p in re.split(r"\.{3}|\u2026", fold(quote))]
    parts = [p for p in parts if p]
    if not parts:
        return True
    hay, at = fold(text), 0
    for p in parts:
        at = _at(p, hay, at)
        if at < 0:
            break
    else:
        return True
    if not table:
        return False
    words = re.findall(r"\d+(?:\.\d+)?|\w+", " ".join(parts))
    return any(words and all(w in set(re.findall(r"\d+(?:\.\d+)?|\w+", fold(line))) for w in words)
               for line in text.split("\n"))


# ---- sentences ------------------------------------------------------------------
_MARK = "\x00"
_ABBREV = re.compile(r"(?:\bet al|\bfigs?|\beqs?|\bsecs?|\bapp|\bvs|\be\.g|\bi\.e|\bcf|\bno|\btab|\bapprox|\bpp?)\.$", re.I)
_SPLIT = re.compile(r"(?<=[.!?])(?<![\d\s]\.\.)[\"')\]*_]*\s+(?=[\x00\"'(*_]*[A-Z0-9\x00])")


def _sentences(text):
    """[(text, citation indexes)] of an answer whose citations are written as \\x00<i>\\x00. A citation that stands after a
    sentence's full stop, or on a line of its own, belongs to that sentence."""
    out = []
    for line in text.split("\n"):
        # list markers, and a number that labels its line ("**2**: partly"), are not claims
        line = re.sub(r"^\s*(?:(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)\s*)?(?:[*_]*\d+[*_]*\s*:(?=[*_]*\s))?", "", line)
        parts, start = [], 0
        for m in _SPLIT.finditer(line):
            if not _ABBREV.search(line[start:m.start()]):
                parts.append(line[start:m.end()])
                start = m.end()
        parts.append(line[start:])
        for s in parts:
            lead = re.match(r"(?:\s*\x00\d+\x00)*[\s.,;:]*", s).group(0)
            if out and _MARK in lead:
                out[-1][1].extend(int(i) for i in re.findall(r"\x00(\d+)\x00", lead))
                s = s[len(lead):]
            ids = [int(i) for i in re.findall(r"\x00(\d+)\x00", s)]
            s = re.sub(r"\s*\x00\d+\x00", "", s).strip()
            if s or ids:
                out.append([s, ids])
    return out


# "Table 2", "Section 3.1", "p. 5": a place, not a quantity.
_REFERENCE = re.compile(r"(?<![A-Za-z])(?:tables?|tab\.|figures?|figs?\.?|sections?|secs?\.?|§|eqs?\.?|equations?|appendix|"
                        r"appendices|steps?|algorithms?|lines?|pages?|pp?\.)\s*(?:[A-Z]\.?)?\d+(?:\.\d+)*[a-z]?"
                        r"(?:\s*(?:and|or|to|,|-|–)\s*\d+(?:\.\d+)*[a-z]?(?![\w%.]))*", re.I)
_GENERAL = re.compile(r"^\W*general knowledge\b", re.I)
_MATH = re.compile(r"```[\s\S]*?(?:```|\Z)|`[^`\n]*`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
                   r"|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$])")


def _claimed(sentence):
    """The number matches of a sentence that state something: not the number of a table or section, and not one inside
    a name such as "GPT-4", "L12" or "R@5"."""
    s = LATEX_NOISE.sub(" ", _REFERENCE.sub(" ", sentence))
    return [m for m in NUM_RX.finditer(s) if not re.search(r"[^\W\d_][\-_.@]?$", s[:m.start()])]


def _computed(m, inputs):
    """Whether a number is the sum, difference, product, ratio or relative change of two supported numbers of the same
    sentence, rounded as it is written."""
    try:
        got = Decimal(m.group(2).replace(",", ""))
    except InvalidOperation:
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
def check(answer, blocks, quotes=()):
    """`blocks` maps every id of the paper to {text, page, type}; `quotes` are the texts the reader sent. Returns
    {items: [{id, quote, status, page, numbers?}], uncited: [{numbers, text}], sentences}: one item per citation in
    the order of the answer, status ok | unknown | quote_not_found | number_not_found, and one `uncited` entry per
    sentence that states a number and cites nothing."""
    found = parse(answer)
    items = []
    for c in found:
        b = blocks.get(c["id"])
        item = {"id": c["id"], "quote": c["quote"], "status": "ok", "page": b.get("page") if b else None}
        if b is None:
            item["status"] = "unknown"
        elif c["quote"] and not quote_in(c["quote"], b["text"], b.get("type") == "table"):
            item["status"] = "quote_not_found"
        items.append(item)
    # Put a mark where each citation stood; the ids of one bracket share its place.
    marked, last = [], 0
    for i, c in enumerate(found):
        if c["start"] >= last:
            marked.append(answer[last:c["start"]])
            last = c["end"]
        marked.append(f"{_MARK}{i}{_MARK}")
    marked.append(answer[last:])
    pos_q, neg_q = number_keys(strip_ids("\n".join(quotes)))
    uncited, general = [], False
    paragraphs = re.split(r"\n[ \t]*\n", "".join(marked))
    for para in paragraphs:
        general = bool(_GENERAL.match(para))   # background the answer says is not from the paper cites nothing
        for text, ids in _sentences(para):
            if general or _GENERAL.match(text):
                continue
            nums = _claimed(text)
            if not nums:
                continue
            if not ids:
                pos, neg = pos_q, neg_q
            else:
                p, n = number_keys(strip_ids("\n".join(blocks[items[i]["id"]]["text"]
                                                       for i in ids if items[i]["id"] in blocks)))
                pos, neg = p | pos_q, n | neg_q
            ok = [m for m in nums if supported(m, pos, neg)]
            inputs = [Decimal(m.group(2).replace(",", "")) for m in ok]
            missing = list(dict.fromkeys(m.group(0) for m in nums
                                         if m not in ok and not (ids and _computed(m, inputs))))
            if not missing:
                continue
            if not ids:
                if refuses(text):   # "the paper does not give the cost for all 540": there is nothing to cite
                    continue
                uncited.append({"numbers": missing, "text": _MATH.sub(" ", text)})
                continue
            for i in ids:
                if items[i]["status"] == "ok":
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
