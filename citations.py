"""Citations, added by code after an answer is written: for each sentence that says something about the paper, the
passage that fits it best among those the model had, and the numbers no passage holds. Pure and standard library only.

A citation says "this passage fits this sentence best". It does not say the model used it, and it does not prove the
sentence right. The model is not asked to cite and what it reads carries no ids.
"""
import collections
import math
import re
import time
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
_TAIL = 16   # longer than any abbreviation: searching only the end of a line keeps long lines quick


def _is_row(line):
    return line.lstrip().startswith("|")


def _sentences(text):
    """(sentence, whether it can be cited) of an answer. A heading line can not: it only has its numbers checked. The
    lines of a Markdown table are one piece, with its line breaks kept."""
    lines, in_table = [], False
    for line in text.split("\n"):
        if re.match(r"\s*#{1,6}\s", line):
            lines.append([line, False, True])
            in_table = False
            continue
        table = _is_row(line)
        if table and in_table:
            lines[-1][0] += "\n" + line
        else:
            lines.append([line, table, False])
        in_table = table
    out = []
    for line, table, heading in lines:
        # list markers, and a number that labels its line ("**2**: partly"), are not claims
        line = re.sub(r"^\s*(?:(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)\s*)?(?:[*_]+\d+[.)](?=\s))?"
                      r"(?:[*_]*\d+[*_]*\s*:(?=[*_]*\s))?", "", line)
        parts, start = [], 0
        for m in [] if table else _SPLIT.finditer(line):
            if not _ABBREV.search(line[max(start, m.start() - _TAIL):m.start()]):
                parts.append(line[start:m.end()])
                start = m.end()
        parts.append(line[start:])
        out += [(x.strip(), not heading) for x in parts if x.strip()]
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
_DISPLAY = re.compile(r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|\$\$[\s\S]+?\$\$|\\\[(?:(?!\\\[)[\s\S])+?\\\]")   # code and set formulas
_MATH = re.compile(r"```[\s\S]*?(?:```|\Z)|`[^`\n]*`|\$\$[\s\S]+?\$\$|\\\[(?:(?!\\\[)[\s\S])+?\\\]|\\\((?:(?!\\\()[\s\S])+?\\\)"
                   r"|(?<![\\$\w])\$(?!\s)[^$\n]+?(?<!\s)\$(?![\d$])")


_NAMED = re.compile(r"[A-Za-z\u00aa\u00b5\u00ba\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0370-\u03ff\u1e00-\u1fff][\-_.@]?$")


def _claimed(sentence):
    """The number matches of a sentence that state something: not the number of a table or section, and not one inside
    a name such as "GPT-4", "L12" or "R@5"."""
    s = LATEX_NOISE.sub(" ", _REFERENCE.sub(" ", sentence))
    return [m for m in NUM_RX.finditer(s)
            if not _NAMED.search(s[max(0, m.start() - 2):m.start()]) and not _marker(s, m)]


def _marker(s, m):
    """Whether a number is a list marker inside a line: "1) ... 2) ...", as opposed to "(n = 2)"."""
    before = s[:m.start()]
    return (s[m.end():m.end() + 1] == ")" and m.group(0).isdigit() and (not before or before[-1] in " \t:;,")
            and before.count("(") <= before.count(")")
            and before.rstrip()[-1:] not in ("=", "<", ">", "≈"))


def _value(m):
    try:
        return Decimal(m.group(2).replace(",", ""))
    except InvalidOperation:
        return None


def _significant(m):
    raw = m.group(2).replace(",", "")
    digits = raw.replace(".", "").lstrip("0")
    return len(digits if "." in raw else digits.rstrip("0"))


def _rounded_set(values, exponent):
    """The values that are printed with more places than 10**exponent, rounded to it."""
    step, out = Decimal(1).scaleb(exponent), set()
    for x in values:
        if x.as_tuple().exponent < exponent:
            try:
                out.add(x.quantize(step, ROUND_HALF_UP))
            except InvalidOperation:
                pass
    return out


def _rounded(m, printed, cache):
    """Whether a number is one of `printed` rounded to the places it is written with: "97%" for 97.35%."""
    got = _value(m)
    if got is None or m.group(1) or _significant(m) < 2:
        return False
    exponent = got.as_tuple().exponent
    if exponent not in cache:
        cache[exponent] = _rounded_set(printed, exponent)
    return got in cache[exponent]


# Letters after a digit that make it a quantity ("2B parameters", "64GB"), not part of a name.
_UNITS = {"B", "K", "M", "G", "T", "KB", "MB", "GB", "TB", "PB", "Hz", "KHz", "MHz", "GHz", "W", "V", "A", "J", "L"}


_DATES = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec"}


_DIGITS = r"(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)[A-Za-z]*(?![A-Za-z0-9]|[.,]\d)"


class _Names:
    """How the paper prints numbers inside names, read once so that each number of an answer is looked up."""

    def __init__(self, paper):
        self.joined = set(re.findall(r"(?<![\w.,])(" + _DIGITS + ")", paper))
        self.after = set(re.findall(r"(?<!\w)([A-Z][A-Za-z]+) (?=(" + _DIGITS + "))", paper))
        # words the paper also writes without a capital: "In", "Only", "Recall" are not names, "Opus" is
        self.lower = set(re.findall(r"(?<![\w\-])[a-z]+(?![\w\-])", paper))

    def holds(self, m):
        """Whether a number is part of a name the paper itself prints: digits joined to capital letters ("13F"), or a
        name and the number after it ("Opus 5.5"). Anything the paper does not print that way stays a claim."""
        s, digits = m.string, m.group(2)
        if m.group(1) or m.group(3):
            return False
        letters = re.compile(r"[A-Za-z]*").match(s, m.end()).group(0)
        token = digits + letters
        if re.match(r"(?![A-Za-z0-9]|[.,]\d)", s[m.end() + len(letters):m.end() + len(letters) + 2]) is None:
            token = None   # the answer's number goes on: not the token the paper prints
        if token and letters and letters[0].isupper() and letters not in _UNITS and token in self.joined:
            return True
        word = re.search(r"(?<![\w\-])([A-Z][A-Za-z]+) $", s[max(0, m.start() - 200):m.start()])
        if not word or "," in digits or _MAGNITUDE.match(s, m.end()) or re.match(r"\s*(?:%|percent\b)", s[m.end():m.end() + 20]):
            return False
        word = word.group(1)
        return word not in _DATES and word.lower() not in self.lower and (word, token) in self.after


_INPUTS = 20   # distinct numbers a worked-out one is looked for among: the pairs grow with the square


class _Computed:
    """Whether a number is the sum, difference, product, ratio or relative change of two supported numbers of the same
    sentence or table row, rounded as it is written."""

    def __init__(self, inputs):
        values = list(dict.fromkeys(inputs))[:_INPUTS]
        self.made, self.cache = [], {}
        for i, a in enumerate(values):
            for j, b in enumerate(values):
                if i == j:
                    continue
                self.made += [a + b, a - b, a * b]
                if b:
                    self.made += [a / b, a / b * 100, (a - b) / b * 100]

    def holds(self, m):
        got = _value(m)
        if got is None or _significant(m) < 2:   # one digit is matched by chance far too often
            return False
        exponent = got.as_tuple().exponent
        if exponent not in self.cache:
            step, out = Decimal(1).scaleb(exponent), set()
            for x in self.made:
                try:
                    out.add(abs(x).quantize(step))
                except InvalidOperation:
                    pass
            self.cache[exponent] = out
        return got in self.cache[exponent]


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
            if not _ABBREV.search(line[max(start, m.start() - _TAIL):m.start()]):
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
        self.type, self.section, self.text = block.get("type"), block.get("section") or "", block["text"]
        self.words, self.nums = _words(text), amount_keys(text)
        self.printed = [v for v in map(_value, NUM_RX.finditer(text)) if v is not None]
        self.rounded, self.read = {}, None

    def unit_keys(self):
        if self.read is None:
            self.read = [(_words(u), amount_keys(u), u) for u in self.units]
        return self.read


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


def _distinct(nums):
    """[(match, how often)] of the numbers that are looked up the same way."""
    seen = {}
    for m in nums:
        key = (m.group(1), m.group(2), m.group(3), amount(m))
        seen[key] = (seen[key][0], seen[key][1] + 1) if key in seen else (m, 1)
    return list(seen.values())


class _Index:
    """Which passages hold each number and word, so a sentence looks only at those."""

    def __init__(self, passages):
        self.pos, self.neg, self.words = (collections.defaultdict(set) for _ in range(3))
        for i, p in enumerate(passages):
            for v in p.nums[0]:
                self.pos[v].add(i)
            for v in p.nums[1]:
                self.neg[v].add(i)
            for w in p.words:
                self.words[w].add(i)

    def holders(self, m):
        """The passages for which `amount_supported(m, ...)` holds."""
        sign, out, full = m.group(1), set(), amount(m)
        minus = sign in ("-", "\u2212")
        for v in num_values(m):
            if not minus:
                out |= self.pos.get(v, set())
            if sign != "+":
                out |= self.neg.get(v, set())
        if full is not None:
            if not minus:
                out |= self.pos.get(full, set())
            out |= self.neg.get(full, set())
        return out

    def scores(self, distinct, weight, total):
        """{passage index: (numbers of the sentence held, share of its words by rarity weight)}, zeros left out."""
        count, share = collections.Counter(), collections.defaultdict(float)
        for m, times in distinct:
            for i in self.holders(m):
                count[i] += times
        for w in sorted(weight):
            for i in self.words.get(w, ()):
                share[i] += weight[w]
        return {i: (count[i], share[i] / total if total else 0.0) for i in count.keys() | share.keys()}


def _mark_unit(passage, distinct, words, total, idf):
    """The one sentence or row of a passage that fits best, or None when none stands out."""
    if len(passage.units) < 2:
        return None
    scored = [((sum(n for m, n in distinct if amount_supported(m, *keys)),
                sum(idf[w] for w in words & had) / total if total else 0.0), u) for had, keys, u in passage.unit_keys()]
    scored.sort(key=lambda x: x[0], reverse=True)
    best, second = scored[0], scored[1]
    return best[1] if best[0] > second[0] and best[0] > (0, 0.0) else None


# A sentence that names its place: "Table 3", "Fig. 2", "Section 4.1".
_NAMES_PLACE = re.compile(r"(?<![A-Za-z])(table|figure|fig\.?|section|sec\.?|§|appendix)\s*((?:[A-Z]\.?)?\d+(?:\.\d+)*|[A-Z](?![A-Za-z]))", re.I)


def _is_at(passage, kind, number):
    """Whether a passage is (part of) the table, figure or section a sentence names."""
    number = number.rstrip(".")
    if kind.lower().startswith(("tab", "fig")):
        word = "table" if kind.lower().startswith("tab") else "fig(?:ure|\\.)?"
        return bool(passage.type in ("table", "caption", "figure")
                    and re.match(rf"\s*{word}\s*{re.escape(number)}(?![\w]|\.\d)", passage.text, re.I))
    return bool(re.match(rf"\s*(?:appendix\s+)?{re.escape(number)}(?![A-Za-z0-9])", passage.section, re.I))


def _position(answer, sentence, cursor):
    """Where a sentence ends in the answer (a character offset), looking from `cursor`; None if it is not found. An end
    inside a Markdown table is moved to the end of the table: a mark in its middle would split it."""
    for n in (30, 12, 4):
        key = sentence[-n:]
        at = answer.find(key, cursor)
        if at >= 0:
            return _after_table(answer, at + len(key))
    return None


def _after_table(answer, at):
    if not _is_row(answer[answer.rfind("\n", 0, at) + 1:at]):
        return at
    end = answer.find("\n", at)
    while end >= 0:
        line_end = answer.find("\n", end + 1)
        if not _is_row(answer[end + 1:line_end if line_end >= 0 else len(answer)]):
            return end
        end = line_end
    return len(answer)


def _restates(words, nums, asked_words, asked_keys):
    """Whether a sentence only says the question again."""
    return len(words - asked_words) <= 1 and len(words) >= 3 and all(amount_supported(m, *asked_keys) for m in nums)


# Seconds the whole choice may take, inside the question lock. An answer or a paper large enough to take longer is
# cited up to where the time ran out.
LIMIT = 0.7


def cite(answer, blocks, sources, quotes=(), had_ids=()):
    """`blocks` maps every id of the paper to {text, page, type, section?, raw?, caption?}; `sources` are the texts the
    model was sent (the paper as loaded, search and tool results, quoted passages), `had_ids` blocks it had by id;
    `quotes` are the texts the reader wrote and selected. Returns {items: [{id, page, at, quote, computed?}],
    uncited: [{numbers, text, asked?}]}: one item per cited sentence, `at` where it ends in the answer and `quote` the
    sentence or row of the passage to mark (None: all of it); and one `uncited` entry per sentence with a number that
    no passage holds (`asked`: the reader wrote it, and it is "in_paper" or "not_in_paper"). A number counts as held
    when a passage prints it, rounds to it in the best passage, or it is worked out from held numbers of its sentence
    or table row (`computed` on the item)."""
    deadline = time.monotonic() + LIMIT
    passages = _passages(blocks, sources, set(had_ids))
    index = _Index(passages)
    idf, unseen = _weights(blocks)
    paper = "\n".join(str(b.get("text") or "") for b in blocks.values())
    pos_p, neg_p = amount_keys(paper)
    names = _Names(paper)
    pos_h, neg_h = set(), set()
    for p in passages:
        pos_h |= p.nums[0]
        neg_h |= p.nums[1]
    asked_text = "\n".join(quotes)
    asked_words, asked_keys = _words(asked_text), amount_keys(asked_text)
    items, uncited, cursor = [], [], 0
    pieces = (x for para in re.split(r"\n[ \t]*\n", _DISPLAY.sub(" ", answer)) for x in _sentences(para))
    for text, citable in pieces:
        if time.monotonic() > deadline:
            break
        end = _position(answer, text, cursor)
        cursor = end if end is not None else cursor
        # "not in the paper" and a heading have nothing to point at; their numbers are still checked
        citable = citable and not (refuses(text) or _LACKS.search(text))
        words, nums = _words(text), _claimed(text)
        if not nums and (not citable or len(words) < 4 or text.rstrip(" *_").endswith(":")):
            continue
        weight = {w: idf.get(w, unseen) for w in words}
        total = sum(weight.values())
        distinct = _distinct(nums)
        scores = index.scores(distinct, weight, total)
        at = max(sorted(scores), key=scores.get) if scores else (0 if passages else None)
        best, key = (None, None) if at is None else (passages[at], scores.get(at, (0, 0.0)))
        item = None
        if citable and best and total and key[1] >= TAU and end is not None and not _restates(words, nums, asked_words, asked_keys):
            target = best
            named = [m.groups() for m in _NAMES_PLACE.finditer(text)]
            if named and key[0]:   # the place the sentence names wins when it holds every number the best passage does
                need = [index.holders(m) for m, _ in distinct]
                need = [h for h in need if at in h]
                there = [i for i, p in enumerate(passages)
                         if all(i in h for h in need) and any(_is_at(p, *n) for n in named)]
                if there:
                    target = passages[max(there, key=lambda i: scores.get(i, (0, 0.0)))]
            item = {"id": target.id, "page": target.page, "at": end,
                    "quote": _mark_unit(target, distinct, words, total, weight)}
            items.append(item)
        kinds = {}
        # a table is checked row by row: a number is worked out only from the numbers beside it
        for scope in text.split("\n") if _is_row(text) else [text]:
            if time.monotonic() > deadline:
                break
            here = _claimed(scope) if scope is not text else nums
            held, rest = [], []
            for m in here:
                ok = amount_supported(m, pos_h, neg_h) or (best is not None and _rounded(m, best.printed, best.rounded))
                (held if ok else rest).append(m)
            computed = _Computed([v for v in map(_value, held) if v is not None]) if rest else None
            for m in rest:
                if computed.holds(m):
                    if item:
                        item["computed"] = True
                elif not names.holds(m):
                    asked = None
                    if amount_supported(m, *asked_keys):
                        asked = "in_paper" if amount_supported(m, pos_p, neg_p) else "not_in_paper"
                    kinds.setdefault(asked, {})[m.group(0)] = None
        if kinds:
            plain = _MATH.sub(" ", re.sub(r"\]\([^)\s]*\)", "]", text))   # as the page shows it
            if not citable:
                plain = re.sub(r"^\s*#{1,6}\s+", "", plain)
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
