#!/usr/bin/env python3
"""Markdown report from results.jsonl and grades.jsonl files.

    python3 evals/report.py --results results/run1/results.jsonl --grades results/run1/grades.jsonl \\
        [--compare modelA:A modelB:A] [--out report.md]

One cell = (model label, condition). The report names the files it was built from. It never
prints question, answer or fact text and never lists item ids: for held-out papers that means
per paper id and per category only. When grade.py ran with --judge-all, each cell also shows how often the
judge agreed with the code grader where code was certain. Calls graded needs_judge are left out of the rates and
counted separately; calls that ended in an error are counted and left out.
"""
import argparse
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "invented": 0.0}
OUTCOMES = ("correct", "partial", "wrong", "invented")
BOOT_N = 2000
BOOT_SEED = 20261215
MIN_PAIRED = 10   # fewer paired questions than this give no verdict


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(n, d):
    return f"{n} ({100 * n / d:.1f}%)" if d else f"{n} (-)"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f2(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------- bootstrap

def bootstrap_ci(diffs, n=BOOT_N, seed=BOOT_SEED, level=0.95):
    """Percentile interval of the mean difference, resampling questions with replacement."""
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    lo = means[int((1 - level) / 2 * n)]
    hi = means[min(n - 1, int((1 + level) / 2 * n))]
    return lo, hi


def per_question(rows, key):
    """question id -> mean of key(row) over its repeats (repeats are averaged within a question first)."""
    by = defaultdict(list)
    for r in rows:
        v = key(r)
        if v is not None:
            by[r["id"]].append(v)
    return {q: statistics.fmean(v) for q, v in by.items()}


def paired(rows_a, rows_b, key):
    a, b = per_question(rows_a, key), per_question(rows_b, key)
    return [b[i] - a[i] for i in sorted(set(a) & set(b))]


def describe_diff(name, diffs):
    if len(diffs) < MIN_PAIRED:
        return f"- {name}: too few paired questions ({len(diffs)})"
    lo, hi = bootstrap_ci(diffs)
    m = statistics.fmean(diffs)
    win, loss = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    if lo <= 0 <= hi:
        verdict = "The interval includes zero: these data do not show a difference."
    else:
        verdict = "The interval excludes zero: the second cell is " + ("better." if m > 0 else "worse.")
    return (f"- {name}: mean difference (second minus first) {m:+.3f}, 95% interval [{lo:+.3f}, {hi:+.3f}] "
            f"over {len(diffs)} questions ({win} better, {loss} worse, {len(diffs) - win - loss} the same). {verdict}")


# ------------------------------------------------------------------ cells

def build_cells(results, grades):
    """{(model, condition): {"rows": joined result+grade, "errors", "pending", "ungraded"}}"""
    res = common.latest_by_key(results)
    gr = common.latest_by_key(grades)
    cells = defaultdict(lambda: {"rows": [], "errors": 0, "pending": 0, "ungraded": 0, "why": {}})
    for key, r in res.items():
        c = cells[(key[0], key[1])]
        if r.get("error"):
            c["errors"] += 1
            c["why"].setdefault(r["id"], set()).add("errored")
            continue
        g = gr.get(key)
        if g is None:
            c["ungraded"] += 1
            c["why"].setdefault(r["id"], set()).add("not graded yet")
        elif g["outcome"] not in SCORE:
            c["pending"] += 1
            c["why"].setdefault(r["id"], set()).add("awaiting the judge")
        else:
            c["rows"].append({**r, **{k: g.get(k) for k in ("outcome", "refused", "false_refusal", "correct_refusal", "cause", "code_outcome", "graded_by")}})
    return cells


def graded_ids(cell):
    return {r["id"] for r in cell["rows"]}


def dropped(cell, other):
    """Questions the other cell graded but this one did not, by reason: {reason: count}."""
    out = defaultdict(int)
    for i in graded_ids(other) - graded_ids(cell):
        why = cell["why"].get(i, set())
        out[next((w for w in ("awaiting the judge", "not graded yet", "errored") if w in why), "missing")] += 1
    return out


def dropped_line(ca, cb):
    parts = []
    for side, c, other in (("first", ca, cb), ("second", cb, ca)):
        d = dropped(c, other)
        n = sum(d.values())
        parts.append(f"{side} cell {n}" + (" (" + ", ".join(f"{k} {v}" for k, v in sorted(d.items())) + ")" if n else ""))
    return (f"Questions graded in both cells: {len(graded_ids(ca) & graded_ids(cb))}. "
            "Left out because the other cell has no grade for them: " + "; ".join(parts) + ".")


def outcome_table(rows, group):
    groups = defaultdict(list)
    for r in rows:
        groups[group(r)].append(r)
    out = []
    for name in sorted(groups):
        rs = groups[name]
        n = len(rs)
        out.append([name, n] + [pct(sum(r["outcome"] == o for r in rs), n) for o in OUTCOMES]
                   + [sum(bool(r["correct_refusal"]) for r in rs),
                      # a model that was not given the picture rightly says it cannot see it
                      sum(bool(r["false_refusal"]) and r["category"] != "figure" for r in rs)])
    return out


OUT_HEAD = ["calls", "correct", "partial", "wrong", "invented", "correct refusals", "false refusals"]


def cell_section(model, cond, c):
    rows = c["rows"]
    L = [f"## {model} / condition {cond}", "",
         f"Graded calls: {len(rows)}. Left out: {c['errors']} errored, {c['pending']} waiting for the judge, "
         f"{c['ungraded']} not graded yet."]
    if not rows:
        return "\n".join(L + [""])
    if any(r["split"] == "heldout" for r in rows):
        L += ["", "Held-out results: shown per paper id and per category only."]
    totals = outcome_table(rows, lambda r: "all")
    other = [r for r in rows if r["category"] != "figure"]
    if len(other) < len(rows):
        totals += outcome_table(other, lambda r: "all but figure")
    L += ["", "### Outcomes", "", md_table([""] + OUT_HEAD, totals), "",
          "### By question category", "", md_table(["category"] + OUT_HEAD, outcome_table(rows, lambda r: r["category"])), "",
          "### By paper", "", md_table(["paper"] + OUT_HEAD, outcome_table(rows, lambda r: r["paper"])), ""]
    L += agreement_section(rows)
    n = len(rows)
    ncalls = [len(r.get("tool_calls") or []) for r in rows]
    L += ["### Tool use", "",
          md_table(["calls per question", "questions with at least one call", "cap hits"],
                   [[f2(statistics.fmean(ncalls)), pct(sum(x > 0 for x in ncalls), n),
                     sum(bool(r.get("cap_hit")) for r in rows)]]), ""]
    tps = [t for t in map(tokens_per_second, rows) if t]
    L += ["### Timing", "",
          md_table(["", "mean", "median"],
                   [["time to first token (s)", f2(mean(r.get("ttft_s") for r in rows)), f2(median(r.get("ttft_s") for r in rows))],
                    ["total seconds (last turn)", f2(mean(r.get("total_s") for r in rows)), f2(median(r.get("total_s") for r in rows))],
                    ["seconds per call (all turns)", f2(mean(r.get("wall_s") for r in rows)), f2(median(r.get("wall_s") for r in rows))],
                    ["completion tokens per engine-second (prompt processing included)", f2(mean(tps), 1), f2(median(tps), 1)]]), "",
          "Completion tokens over the seconds spent inside engine calls, summed over the whole turn. Those "
          "seconds include reading the prompt, so this is not generation speed (calls from an older app: the "
          "final call's tokens over the turn's total time, which reads low when tools were used). "
          f"Available for {len(tps)} of {n} calls.", ""]
    return "\n".join(L)


def agreement_section(rows):
    """When the judge graded answers the code grader had also graded, how often they agree on the ones code was
    certain about (code_outcome is only written by grade.py --judge-all). Counts only, no ids."""
    both = [r for r in rows if r.get("code_outcome") in OUTCOMES]
    if not any(r.get("code_outcome") for r in rows):
        return []
    same = sum(r["code_outcome"] == r["outcome"] for r in both)
    L = ["### Code grader and judge", "",
         f"Calls the judge graded next to a code grade: {sum(bool(r.get('code_outcome')) for r in rows)}; "
         f"code was undecided on {sum(r.get('code_outcome') == 'needs_judge' for r in rows)} of them. "
         f"On the {len(both)} where code was certain, the judge gave the same label on {pct(same, len(both))}."]
    split = defaultdict(int)
    for r in both:
        if r["code_outcome"] != r["outcome"]:
            split[(r["code_outcome"], r["outcome"])] += 1
    if split:
        L += ["", md_table(["code said", "judge said", "calls"], [[c, j, n] for (c, j), n in sorted(split.items())])]
    # A judge-all call whose judge call failed keeps its code grade (grade.py), and is counted in the rates above.
    code_only = sum(r.get("graded_by") == "code" for r in rows)
    if code_only:
        L += ["", f"{code_only} of the counted calls were graded by code alone because the judge call failed."]
    return L + [""]


def tokens_per_second(r):
    """Generation speed of one call, from the app's own engine timing when it reported it."""
    if r.get("completion_tokens_total") and r.get("gen_seconds"):
        return r["completion_tokens_total"] / r["gen_seconds"]
    if r.get("completion_tokens") and r.get("total_s"):
        return r["completion_tokens"] / r["total_s"]
    return None


def parse_cell(s):
    model, _, cond = s.rpartition(":")
    if not model:
        raise ValueError(f"expected MODEL:CONDITION, got {s!r}")
    return model, cond


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--grades", nargs="+", required=True)
    ap.add_argument("--compare", nargs=2, action="append", metavar=("FIRST", "SECOND"),
                    help="two cells as MODEL:CONDITION; paired difference second minus first")
    ap.add_argument("--out", help="write Markdown here instead of stdout")
    a = ap.parse_args(argv)

    results, grades, src = [], [], []
    for kind, paths, store in (("results", a.results, results), ("grades", a.grades, grades)):
        for p in paths:
            r, bad = common.read_jsonl(p)
            store += r
            src.append(f"- {kind} `{Path(p).name}` ({len(r)} lines, {bad} unreadable)")
    cells = build_cells(results, grades)
    L = ["# Evaluation report", "", "Built from:", *src, "",
         "Rates are over graded calls. Score for paired differences: correct 1, partial 0.5, wrong or invented 0.", ""]
    for (model, cond) in sorted(cells):
        L.append(cell_section(model, cond, cells[(model, cond)]))
    if a.compare:
        L += ["## Paired differences", "",
              f"Bootstrap over questions: {BOOT_N} resamples, seed {BOOT_SEED}. Repeats are averaged within a question first.", ""]
        for first, second in a.compare:
            try:
                ka, kb = parse_cell(first), parse_cell(second)
            except ValueError as e:
                print(e, file=sys.stderr)
                return 2
            for name, k in ((first, ka), (second, kb)):
                if k not in cells:
                    print(f"no cell {name!r} in the data; cells that exist: "
                          + ", ".join(f"{m}:{c}" for m, c in sorted(cells)), file=sys.stderr)
                    return 2
            ca, cb = cells[ka], cells[kb]
            L += [f"**{first} vs {second}**", "", dropped_line(ca, cb), "",
                  describe_diff("score", paired(ca["rows"], cb["rows"], lambda r: SCORE[r["outcome"]])),
                  describe_diff("share correct", paired(ca["rows"], cb["rows"], lambda r: float(r["outcome"] == "correct"))), ""]
    text = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
