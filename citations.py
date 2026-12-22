"""Citations, added by code after an answer is written: for each sentence that says something about the paper, the
passage that fits it best among those the model had, and the numbers no passage holds. Pure and standard library only.

A citation says "this passage fits this sentence best". It does not say the model used it, and it does not prove the
sentence right. The model is not asked to cite and what it reads carries no ids.
"""
import collections
import math
import re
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


# ---- sentences ------------------------------------------------------------------
_ABBREV = re.compile(r"(?:\bet al|\bfigs?|\beqs?|\bsecs?|\bapp|\bvs|\be\.g|\bi\.e|\bcf|\bno|\btab|\bapprox|\bpp?)\.$", re.I)
_SPLIT = re.compile(r"(?<=[.!?])(?<![\d\s]\.\.)[\"')\]*_]*\s+(?=[\"'(*_]*[A-Z0-9])")




def _sentences(text):
    """The sentences of an answer. Heading lines claim nothing; the lines of a Markdown table are one piece."""
    lines, in_table = [], False
    for line in text.split("\n"):
        if re.match(r"\s*#{1,6}\s", line):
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
        out += [s.strip() for s in parts if s.strip()]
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


# ---- what an answer says about the paper --------------------------------------------
# Words by which an answer says the paper does not have it. Deliberately narrow: it triggers one more search, and such
# a sentence gets no citation.
REFUSAL = re.compile(
    r"\bnot (?:(?:directly |explicitly )?(?:stated|reported|mentioned|specified|provided|given|covered|discussed|"
    r"addressed|described|included|found|available) )?(?:in|by) (?:the|this) paper\b"
    r"|\b(?:the|this) paper (?:does not|doesn't|did not|didn't) (?:\w+ )?"
    r"(?:say|state|report|mention|specify|provide|give|include|discuss|address|cover|describe|contain)\b", re.I)
# Also without a citation: the wider ways of saying that something is absent from the paper.
_LACKS = re.compile(
    r"\b(?:paper|authors?|study|text)\b[^.;]{0,40}?\b(?:does not|do not|doesn't|don't|did not|didn't|never)\s+"
    r"(?:\w+ly\s+)?(?:say|state|report|mention|specify|provide|give|include|discuss|address|cover|describe|contain|"
    r"test|present|evaluate|measure|study|explore|show|analy[sz]e|examine|compare|investigate|quantify|explain|consider)"
    r"|\bno (?:\w+ )?(?:results?|information|data|details?|experiments?|mention|evaluation|analysis|numbers?|values?)\b"
    r"[^.;]{0,60}?\b(?:is|are|was|were) (?:\w+ly )?(?:reported|given|provided|presented|mentioned|included|available)\b", re.I)


def refuses(text):
    return bool(REFUSAL.search(text))


_YES_NO = re.compile(r"\W*(?:yes|no|not quite|correct|incorrect)\W*", re.I)


def opens_with_refusal(answer):
    """Whether the first sentence of an answer, a bare yes or no aside, says the paper does not have it."""
    sentences = (s for line in answer.split("\n") for s in _SPLIT.split(line.strip()))
    return refuses(next((s for s in sentences if s and not _YES_NO.fullmatch(s)), ""))


# ---- choosing a passage --------------------------------------------------------
TAU = 0.3   # the share of a sentence's words, by rarity, that its best passage must hold to be cited
_STOP = set("""the and for with that this these those from are was were has have had not but its their they them than
then also which who whom what when where how why can could will would may might should must does did done being been
is into over under between within per each all any some more most less least only other another such both either
neither one two there here about above below after before because while whereas however therefore thus paper papers
authors author states stated reports reported shows shown show says described describes according specifically
following based using used use uses via our his her you your""".split())


def _words(text):
    out = set()
    for w in re.findall(r"[^\W\d_]{3,}", text.casefold()):
        if w not in _STOP:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def _units(text):
    """A block's sentences and table rows."""
    for line in text.split("\n"):
        start = 0
        for m in [] if line.startswith("- ") else _SPLIT.finditer(line):
            if not _ABBREV.search(line[start:m.start()]):
                yield line[start:m.end()].strip()
                start = m.end()
        if line[start:].strip():
            yield line[start:].strip()


def _squeeze(s):
    return " ".join(s.split())


def _body(block):
    """The text whose numbers a block holds: what the model was shown, and the parser's rows where the shown text is
    only a pointer to another block."""
    raw = block.get("raw") or ""
    return block["text"] + ("\n" + raw if raw and "\n- " not in "\n" + block["text"] else "")


class _Passage:
    def __init__(self, bid, block, units, text):
        self.id, self.page, self.units = bid, block.get("page"), units
        self.words, self.nums = _words(text), amount_keys(text)
        self.printed = [v for v in map(_value, NUM_RX.finditer(text)) if v is not None]


def _passages(blocks, sources, had_ids):
    """The blocks the model had: those whose sentences or rows are in what it was sent, each cut to those."""
    sent = {_squeeze(u) for s in sources for u in _units(s)}
    captions = {b["caption"] for b in blocks.values() if b.get("caption")}   # a caption merged into its table
    out = []
    for bid, b in blocks.items():
        if bid in captions or not b["text"].strip():
            continue
        units = list(_units(b["text"]))
        had = units if bid in had_ids or b.get("caption") in had_ids else [u for u in units if _squeeze(u) in sent]
        total, got = (sum(len(u.split()) for u in x) for x in (units, had))
        if not got or got < min(8, total):   # a heading or a stray short line says little by being there
            continue
        out.append(_Passage(bid, b, had, _body(b) if len(had) == len(units) else "\n".join(had)))
    return out


def _weights(blocks):
    """The rarity weight of each word over the paper's blocks, and that of a word the paper does not have."""
    df = collections.Counter(w for b in blocks.values() for w in _words(b["text"]))
    n = max(1, len(blocks))
    return {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}, math.log((n + 1) / 0.5)


def _score(words, nums, total, idf, text_words, held_in):
    """(numbers of the sentence held, share of its words by rarity weight)."""
    return (sum(amount_supported(m, *held_in) for m in nums),
            sum(idf[w] for w in words & text_words) / total if total else 0.0)


def _mark_unit(passage, words, nums, total, idf):
    """The one sentence or row of a passage that fits best, or None when none stands out."""
    if len(passage.units) < 2:
        return None
    scored = sorted(((_score(words, nums, total, idf, _words(u), amount_keys(u)), u) for u in passage.units),
                    key=lambda x: x[0], reverse=True)
    best, second = scored[0], scored[1]
    return best[1] if best[0] > second[0] and best[0] > (0, 0.0) else None


def _position(answer, sentence, cursor):
    """Where a sentence ends in the answer (a character offset), looking from `cursor`; None if it is not found."""
    for n in (30, 12, 4):
        key = sentence[-n:]
        at = answer.find(key, cursor)
        if at >= 0:
            end = at + len(key)
            if sentence.startswith("|"):   # a table: the mark goes after its last line
                end = answer.find("\n", end) if "\n" in answer[end:] else len(answer)
            return end
    return None


def _restates(words, nums, asked_words, asked_keys):
    """Whether a sentence only says the question again."""
    return len(words - asked_words) <= 1 and len(words) >= 3 and all(amount_supported(m, *asked_keys) for m in nums)


def cite(answer, blocks, sources, quotes=(), had_ids=()):
    """`blocks` maps every id of the paper to {text, page, type, raw?, caption?}; `sources` are the texts the model was
    sent (the paper as loaded, search and tool results, quoted passages), `had_ids` blocks it had by id; `quotes` are
    the texts the reader wrote and selected. Returns {items: [{id, page, at, quote, computed?}],
    uncited: [{numbers, text, asked?}]}: one item per cited sentence, `at` where it ends in the answer and `quote` the
    sentence or row of the passage to mark (None: all of it); and one `uncited` entry per sentence with a number that
    no passage holds (`asked`: the reader wrote it, and it is "in_paper" or "not_in_paper"). A number counts as held
    when a passage prints it, rounds to it in the best passage, or it is worked out from held numbers of its sentence
    (`computed` on the item)."""
    passages = _passages(blocks, sources, set(had_ids))
    idf, unseen = _weights(blocks)
    paper = "\n".join(str(b.get("text") or "") for b in blocks.values())
    pos_p, neg_p = amount_keys(paper)
    pos_h, neg_h = set(), set()
    for p in passages:
        pos_h |= p.nums[0]
        neg_h |= p.nums[1]
    asked_text = "\n".join(quotes)
    asked_words, asked_keys = _words(asked_text), amount_keys(asked_text)
    items, uncited, cursor = [], [], 0
    for para in re.split(r"\n[ \t]*\n", _DISPLAY.sub(" ", answer)):
        for text in _sentences(para):
            end = _position(answer, text, cursor)
            cursor = end if end is not None else cursor
            if refuses(text) or _LACKS.search(text):   # "not in the paper" has nothing to point at
                continue
            words, nums = _words(text), _claimed(text)
            if not nums and (len(words) < 4 or text.rstrip(" *_").endswith(":")):
                continue
            weight = {w: idf.get(w, unseen) for w in words}
            total = sum(weight.values())
            best, key = None, None
            for p in passages:
                k = _score(words, nums, total, weight, p.words, p.nums)
                if key is None or k > key:
                    best, key = p, k
            item = None
            if best and total and key[1] >= TAU and end is not None and not _restates(words, nums, asked_words, asked_keys):
                item = {"id": best.id, "page": best.page, "at": end,
                        "quote": _mark_unit(best, words, nums, total, weight)}
                items.append(item)
            held = [m for m in nums if amount_supported(m, pos_h, neg_h)]
            held += [m for m in nums if m not in held and best and _rounded(m, best.printed)]
            inputs = [v for v in map(_value, held) if v is not None]
            made = [m for m in nums if m not in held and _computed(m, inputs)]
            lacking = [m for m in nums if m not in held and m not in made and not _in_name(m, paper)]
            if made and item:
                item["computed"] = True
            kinds = {}
            for m in lacking:
                asked = None
                if amount_supported(m, *asked_keys):
                    asked = "in_paper" if amount_supported(m, pos_p, neg_p) else "not_in_paper"
                kinds.setdefault(asked, {})[m.group(0)] = None
            plain = _MATH.sub(" ", re.sub(r"\]\([^)\s]*\)", "]", text))   # as the page shows it
            uncited += [{"numbers": list(found), "text": plain, **({"asked": k} if k else {})}
                        for k, found in kinds.items()]
    return {"items": items, "uncited": uncited}


def with_pages(answer, items):
    """The answer with "(p. 5)" after each cited sentence, for text that leaves the app."""
    out, last = [], 0
    for i in sorted((i for i in items if isinstance(i.get("at"), int) and i.get("page") is not None), key=lambda i: i["at"]):
        at = min(max(i["at"], last), len(answer))
        line = answer[answer.rfind("\n", 0, at) + 1:at]
        out += [answer[last:at], ("\n\n" if line.lstrip().startswith("|") else " ") + f"(p. {i['page']})"]
        last = at
    return "".join(out) + answer[last:]
