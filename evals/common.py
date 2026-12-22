"""Shared pieces of the evaluation harness (stdlib only): the dev / held-out split,
goldens loading, JSONL files that survive a kill -9, and the number rules.

The scripts in this folder import each other by plain name, so run them as
`python3 evals/run.py ...` (not with -I, which drops the script folder from sys.path).
"""
import importlib.util
import json
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDENS_DIR = HERE / "goldens"
DATA_DIR = GOLDENS_DIR / "data"

# The one place that says which papers are held out. Everything else (run.py's
# guard, report.py's item-text rule) reads these two names at call time.
DEV_PAPERS = ("2611.32917", "2610.34887")
HELDOUT_PAPERS = ("2608.12875", "2610.12083", "2611.20423")


def strip_version(paper_id):
    """'<id>v2' is the same paper as '<id>': a revision must not slip past the held-out list."""
    return re.sub(r"v\d+$", "", paper_id)


def split_of(paper_id):
    # Anything not listed as held out (the synthetic test paper, new papers) is dev:
    # the dangerous mistake is leaking a held-out paper, not the reverse.
    return "heldout" if strip_version(paper_id) in HELDOUT_PAPERS else "dev"


def cli_envelope(stdout):
    """The object `claude -p --output-format json` prints, or None when stdout is not one JSON object."""
    try:
        data = json.loads(stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def papers_of(split):
    return list(HELDOUT_PAPERS if split == "heldout" else DEV_PAPERS)


def _load_validate():
    spec = importlib.util.spec_from_file_location("golden_validate", GOLDENS_DIR / "validate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The number rules of the goldens validator are reused, not copied: the grader must
# read a number the way the person who wrote the key did.
_V = _load_validate()


def _load_citations():
    spec = importlib.util.spec_from_file_location("citations", HERE.parent / "citations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_CITATIONS = _load_citations()


def reader_text(answer):
    """An answer as the reader sees it: the app shows citations as chips, so the block ids in them (and the quote the
    chip holds) are not words of the answer and must not be read as numbers or claims."""
    return _CITATIONS.replace(answer, {})
extract_numbers = _V.extract_numbers
normalize_math = _V.normalize_math
distinctive = _V.distinctive
NUM_RE = _V._NUM_RE
MODEL_NAME = _V._MODEL_NAME
STOP = _V.STOP


# ---------------------------------------------------------------- goldens

def load_goldens(path):
    """Read one goldens file into flat items: questions, then follow-ups as two-turn items.

    Item: {id, paper, split, category, kind, turns: [str, ...], gold: {answer_key, required,
    forbidden, partial_credit, category}}. Only turns[-1] is graded.
    """
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    items = []
    for q in d["questions"]:
        items.append({"id": q["id"], "paper": q["paper"], "split": q["split"], "category": q["category"],
                      "kind": "question", "turns": [q["question"]],
                      "gold": {k: q[k] for k in ("answer_key", "required", "forbidden", "partial_credit")}
                              | {"category": q["category"]}})
    for fu in d["followups"]:
        t2 = fu["turn2"]
        items.append({"id": fu["id"], "paper": fu["paper"], "split": fu["split"], "category": "followup",
                      "kind": "followup", "turns": [fu["turn1"]["question"], t2["question"]],
                      "gold": {k: t2[k] for k in ("answer_key", "required", "forbidden", "partial_credit")}
                              | {"category": "followup", "turn1_answer_key": fu["turn1"]["answer_key"]}})
    return d["paper"], items


# ------------------------------------------------------------------ JSONL

def read_jsonl(path):
    """(records, bad_lines). A half-written last line, or any line that is not a JSON
    object, is skipped and counted: a kill -9 can leave one, and it must not stop a restart."""
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return [], 0
    recs, bad = [], 0
    for line in data.split(b"\n"):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:   # includes UnicodeDecodeError from a cut multi-byte character
            bad += 1
            continue
        if isinstance(obj, dict):
            recs.append(obj)
        else:
            bad += 1
    return recs, bad


class JsonlAppender:
    """Append one JSON line per call, written whole and fsynced, so a kill loses at most the call in flight."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        if os.fstat(self.fd).st_size:
            with open(path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                last = f.read(1)
            if last != b"\n":   # a torn last line: end it so the next record starts on its own line
                os.write(self.fd, b"\n")

    def append(self, obj):
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        while data:
            n = os.write(self.fd, data)
            data = data[n:]
        os.fsync(self.fd)

    def close(self):
        os.close(self.fd)


def call_key(rec):
    return (rec.get("model_label"), rec.get("condition"), rec.get("id"), rec.get("repeat"))


def latest_by_key(recs):
    """Last record per call key: a retry after an error replaces the error."""
    out = {}
    for r in recs:
        out[call_key(r)] = r
    return out


# ---------------------------------------------------------------- numbers

def canon(num):
    """Canonical text of a number string from extract_numbers: 46.0 == 46, -0 == 0."""
    try:
        d = Decimal(num)
    except InvalidOperation:
        return num
    if d == 0:
        return "0"
    return format(d.normalize(), "f")


_SCALE = re.compile(r"(\d+(?:\.\d+)?)\s*(thousand|million|billion)\b", re.I)
_SCALE_X = {"thousand": Decimal(10) ** 3, "million": Decimal(10) ** 6, "billion": Decimal(10) ** 9}
# 12k / 5M / 7B: only glued to the digits, so "12 MB" and "5 m" stay what they are.
_SUFFIX = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)([kKMB])(?!\w)")
_SUFFIX_X = {"k": Decimal(10) ** 3, "m": Decimal(10) ** 6, "b": Decimal(10) ** 9}


_SCALE_N = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(thousand|million|billion)\b", re.I)


def expand_scale(text):
    """'1.5 million' and '12k' -> '1500000.0' and '12000.0' (the same rule number_set applies to an answer), so a fact can be read like one."""
    text = _SCALE_N.sub(lambda m: format(Decimal(m.group(1).replace(",", "")) * _SCALE_X[m.group(2).lower()], "f"), text)
    return _SUFFIX.sub(lambda m: format(Decimal(m.group(1).replace(",", "")) * _SUFFIX_X[m.group(2).lower()], "f"), text)


def number_seq(text):
    """Canonical numbers of a text in reading order, repeats kept (extract_numbers is an unordered set)."""
    out = []
    for m in NUM_RE.finditer(normalize_math(text)):
        num = m.group("num").replace(",", "")
        if num.startswith("."):
            num = "0" + num
        out.append(canon(("-" if m.group("sign") == "-" else "") + num))
    return out


def number_set(text):
    """Canonical numbers in a text, with '1.5 million' and '12k' also read as 1500000 and 12000."""
    out = {canon(n) for n in extract_numbers(text)}
    flat = normalize_math(text).replace(",", "")
    for m in _SCALE.finditer(flat):
        out.add(canon(str(Decimal(m.group(1)) * _SCALE_X[m.group(2).lower()])))
    for m in _SUFFIX.finditer(flat):
        out.add(canon(str(Decimal(m.group(1)) * _SUFFIX_X[m.group(2).lower()])))
    return out
