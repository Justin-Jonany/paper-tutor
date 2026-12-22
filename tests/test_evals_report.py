"""evals/report.py: tables, tool and timing numbers, and the paired bootstrap."""
import json
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "evals"))
import common  # noqa: E402
import report  # noqa: E402

CATS = ["table_lookup", "single_fact", "not_in_paper", "method_why"]


def rec(model, cond, qid, cat, outcome, *, paper="2608.26762", repeat=0, split="dev", tools=0, cap=False,
        ttft=0.5, total=2.0, comp=20, error="", refused=False, false_refusal=False, correct_refusal=False):
    r = {"model_label": model, "condition": cond, "id": qid, "repeat": repeat, "paper": paper, "split": split,
         "category": cat, "kind": "question", "error": error, "answer": "secret answer text",
         "tool_calls": [{"name": "search"}] * tools, "cap_hit": cap, "ttft_s": ttft, "total_s": total,
         "wall_s": total, "completion_tokens": comp}
    g = {"model_label": model, "condition": cond, "id": qid, "repeat": repeat, "paper": paper, "category": cat,
         "outcome": outcome, "refused": refused, "false_refusal": false_refusal, "correct_refusal": correct_refusal,
         "cause": ""}
    return r, g


def write(tmp_path, pairs):
    rf, gf = tmp_path / "results.jsonl", tmp_path / "grades.jsonl"
    rf.write_text("".join(json.dumps(r) + "\n" for r, _ in pairs))
    gf.write_text("".join(json.dumps(g) + "\n" for _, g in pairs if g))
    return rf, gf


def run_report(rf, gf, *extra):
    out = rf.parent / "report.md"
    assert report.main(["--results", str(rf), "--grades", str(gf), "--out", str(out), *extra]) == 0
    return out.read_text()


def test_figure_questions_are_also_left_out_of_a_total_and_their_refusals_are_not_false(tmp_path):
    text = run_report(*write(tmp_path, [
        rec("m", "A", "q1", "single_fact", "wrong", refused=True, false_refusal=True),
        rec("m", "A", "q2", "figure", "wrong", refused=True, false_refusal=True)]))
    assert "| all | 2 | 0 (0.0%) | 0 (0.0%) | 2 (100.0%) | 0 (0.0%) | 0 | 1 |" in text
    assert "| all but figure | 1 | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 | 1 |" in text
    assert "| figure | 1 | 0 (0.0%) | 0 (0.0%) | 1 (100.0%) | 0 (0.0%) | 0 | 0 |" in text
    assert "all but figure" not in run_report(*write(tmp_path, [rec("m", "A", "q1", "single_fact", "correct")]))


# ---- bootstrap -----------------------------------------------------------------
def test_bootstrap_of_a_constant_difference_is_a_point():
    assert report.bootstrap_ci([1.0] * 20) == (1.0, 1.0)
    lo, hi = report.bootstrap_ci([0.5] * 30)
    assert lo == hi == 0.5


def test_bootstrap_of_a_balanced_difference_includes_zero():
    diffs = [1.0] * 10 + [-1.0] * 10          # mean 0; resampling swings it to either side
    lo, hi = report.bootstrap_ci(diffs)
    assert lo < 0 < hi
    assert -0.9 < lo < -0.2 and 0.2 < hi < 0.9   # normal approximation: 1.96 * sqrt(1/20) = 0.44


def test_bootstrap_of_a_clear_gain_excludes_zero_and_is_reproducible():
    diffs = [1.0] * 18 + [0.0] * 2            # mean 0.9; two zeros in 20 draws is rare enough that the top is 1.0
    lo, hi = report.bootstrap_ci(diffs)
    assert 0.7 < lo < 0.8 and hi == 1.0 and lo > 0
    assert report.bootstrap_ci(diffs) == (lo, hi)


def test_repeats_are_averaged_within_a_question_first():
    a = [{"id": "q1", "outcome": "correct"}, {"id": "q1", "outcome": "wrong"}, {"id": "q2", "outcome": "wrong"}]
    b = [{"id": "q1", "outcome": "correct"}, {"id": "q1", "outcome": "correct"}, {"id": "q2", "outcome": "wrong"}]
    d = report.paired(a, b, lambda r: report.SCORE[r["outcome"]])
    assert d == [0.5, 0.0]                    # one number per question, not per call


def test_the_statement_says_when_the_interval_includes_zero():
    assert "includes zero" in report.describe_diff("score", [1.0, -1.0] * 10)
    assert "excludes zero: the second cell is better" in report.describe_diff("score", [1.0] * 20)
    assert "excludes zero: the second cell is worse" in report.describe_diff("score", [-1.0] * 20)
    assert "too few paired questions (0)" in report.describe_diff("score", [])


# ---- the report ------------------------------------------------------------------
def build(tmp_path):
    pairs = []
    outcomes = {"table_lookup": ["correct", "correct", "wrong", "partial"], "single_fact": ["correct", "wrong"],
                "not_in_paper": ["correct", "invented"], "method_why": ["partial", "correct"]}
    n = 0
    for cat, outs in outcomes.items():
        for o in outs:
            n += 1
            pairs.append(rec("modelA", "A", f"2608.26762-q{n:02d}", cat, o, tools=n % 3, cap=(n == 4),
                             correct_refusal=(cat == "not_in_paper" and o == "correct"),
                             false_refusal=(n == 3), refused=(cat == "not_in_paper" and o == "correct")))
            pairs.append(rec("modelB", "A", f"2608.26762-q{n:02d}", cat, "correct", ttft=1.0, total=4.0))
    pairs.append(rec("modelA", "A", "2608.26762-q99", "single_fact", "wrong", error="boom"))   # errored: left out
    pairs.append(rec("modelA", "A", "2608.26762-q98", "single_fact", "needs_judge"))           # waiting for the judge
    return write(tmp_path, pairs)


def test_report_counts_rates_tools_and_timing(tmp_path):
    rf, gf = build(tmp_path)
    text = run_report(rf, gf)
    assert "results `results.jsonl`" in text and "grades `grades.jsonl`" in text
    assert "## modelA / condition A" in text and "## modelB / condition A" in text
    assert "Graded calls: 10. Left out: 1 errored, 1 waiting for the judge" in text
    assert "| all | 10 | 5 (50.0%) | 2 (20.0%) | 2 (20.0%) | 1 (10.0%) | 1 | 1 |" in text
    assert "| table_lookup | 4 | 2 (50.0%) | 1 (25.0%) | 1 (25.0%) | 0 (0.0%) | 0 | 1 |" in text
    assert "| not_in_paper | 2 | 1 (50.0%) | 0 (0.0%) | 0 (0.0%) | 1 (50.0%) | 1 | 0 |" in text
    assert "| 2608.26762 | 10 |" in text
    # n % 3 over 1..10 = 1,2,0,1,2,0,1,2,0,1 -> 10 calls, mean 1.00, 7 with a call, one cap hit
    assert "| 1.00 | 7 (70.0%) | 1 |" in text
    assert "| time to first token (s) | 0.50 | 0.50 |" in text and "| completion tokens per engine-second (prompt processing included) | 10.0 | 10.0 |" in text
    assert "secret answer text" not in text


def test_paired_difference_in_the_report(tmp_path):
    rf, gf = build(tmp_path)
    text = run_report(rf, gf, "--compare", "modelA:A", "modelB:A")
    assert "**modelA:A vs modelB:A**" in text and "2000 resamples" in text
    # modelB is all correct, modelA scores (1+1+0+.5+1+0+1+0+.5+1)/10 = 0.6 -> +0.4
    assert "score: mean difference (second minus first) +0.400" in text
    assert "10 questions" in text


def test_a_mistyped_cell_is_an_error_that_lists_the_cells_that_exist(tmp_path, capsys):
    rf, gf = build(tmp_path)
    out = tmp_path / "report.md"
    assert report.main(["--results", str(rf), "--grades", str(gf), "--out", str(out),
                        "--compare", "modelA:A", "nope:A"]) == 2
    err = capsys.readouterr().err
    assert "nope:A" in err and "modelA:A, modelB:A" in err and not out.exists()
    assert report.main(["--results", str(rf), "--grades", str(gf), "--compare", "modelA", "x:A"]) == 2


def test_the_comparison_says_what_it_dropped_and_why(tmp_path):
    rf, gf = build(tmp_path)
    extra = [rec("modelB", "A", f"2608.26762-q{n}", "single_fact", "correct") for n in (99, 98, 97)]
    extra.append(rec("modelA", "A", "2608.26762-q96", "single_fact", "correct"))      # only the first cell has it
    rf.write_text(rf.read_text() + "".join(json.dumps(r) + "\n" for r, _ in extra))
    gf.write_text(gf.read_text() + "".join(json.dumps(g) + "\n" for _, g in extra))
    text = run_report(rf, gf, "--compare", "modelA:A", "modelB:A")
    assert ("Questions graded in both cells: 10. Left out because the other cell has no grade for them: "
            "first cell 3 (awaiting the judge 1, errored 1, missing 1); second cell 1 (missing 1).") in text


def test_too_few_paired_questions_give_no_verdict(tmp_path):
    pairs = [rec(m, "A", f"2608.26762-q{n:02d}", "single_fact", "correct" if m == "B" else "wrong")
             for n in range(1, 10) for m in "AB"]
    rf, gf = write(tmp_path, pairs)
    text = run_report(rf, gf, "--compare", "A:A", "B:A")
    assert "- score: too few paired questions (9)" in text and "interval" not in text.split("## Paired")[1]


def test_heldout_cells_show_paper_and_category_only(tmp_path):
    pairs = []
    for n, (cat, o) in enumerate([("single_fact", "correct"), ("table_lookup", "wrong")], 1):
        pairs.append(rec("m", "A", f"2611.20423-q{n:02d}", cat, o, paper="2611.20423", split="heldout"))
    rf, gf = write(tmp_path, pairs)
    text = run_report(rf, gf)
    assert "Held-out results: shown per paper id and per category only" in text
    assert "| 2611.20423 | 2 |" in text and "| single_fact | 1 |" in text
    assert "q01" not in text and "q02" not in text and "secret answer text" not in text


def test_a_torn_results_line_is_counted_not_fatal(tmp_path):
    rf, gf = build(tmp_path)
    rf.write_bytes(rf.read_bytes() + b'{"id": "half')
    assert "1 unreadable" in run_report(rf, gf)


def test_calls_without_a_grade_are_counted(tmp_path):
    r, _ = rec("m", "A", "q1", "single_fact", "correct")
    rf, gf = write(tmp_path, [(r, None)])
    assert "1 not graded yet" in run_report(rf, gf)


def test_tokens_per_second_prefers_the_engine_timing():
    from_engine = {"completion_tokens_total": 300, "gen_seconds": 10.0, "completion_tokens": 100, "total_s": 40.0}
    old = {"completion_tokens": 100, "total_s": 4.0}
    assert report.tokens_per_second(from_engine) == 30.0   # not 100 / 40
    assert report.tokens_per_second(old) == 25.0
    assert report.tokens_per_second({"completion_tokens_total": 5, "gen_seconds": 0}) is None


def test_report_uses_the_totals_when_the_runner_recorded_them(tmp_path):
    pairs = [rec("modelA", "A", "q1", "table_lookup", "correct", total=10.0, comp=20)]
    pairs[0][0].update({"completion_tokens_total": 200, "gen_seconds": 4.0})
    rf, gf = write(tmp_path, pairs)
    assert "| completion tokens per engine-second (prompt processing included) | 50.0 | 50.0 |" in run_report(rf, gf)


def test_agreement_of_code_and_judge_is_shown_only_when_both_graded(tmp_path):
    pairs = []
    for i in range(6):
        r, g = rec("modelA", "A", f"q{i:02d}", CATS[i % 4], "correct")
        g.update(code_outcome="correct" if i < 4 else "needs_judge", graded_by="judge")
        if i == 3:
            g["outcome"] = "wrong"        # code was certain, the judge disagreed
        pairs.append((r, g))
    text = run_report(*write(tmp_path, pairs))
    assert "### Code grader and judge" in text
    assert "code was undecided on 2 of them" in text
    assert "On the 4 where code was certain, the judge gave the same label on 3 (75.0%)" in text
    assert "| correct | wrong | 1 |" in text
    assert "secret answer text" not in text
    plain = run_report(*write(tmp_path, [rec("modelA", "A", "q01", "single_fact", "correct")]))
    assert "Code grader and judge" not in plain


def test_calls_the_judge_failed_on_are_counted_in_the_agreement_section(tmp_path):
    pairs = []
    for i in range(3):
        r, g = rec("modelA", "A", f"q{i:02d}", CATS[i % 4], "correct")
        g.update(code_outcome="correct", graded_by="judge")
        pairs.append((r, g))
    r, g = rec("modelA", "A", "q09", "single_fact", "correct")
    g["graded_by"] = "code"               # its judge call failed, so it kept the code grade
    pairs.append((r, g))
    text = run_report(*write(tmp_path, pairs))
    assert "1 of the counted calls were graded by code alone because the judge call failed." in text
    clean = run_report(*write(tmp_path, pairs[:3]))
    assert "Code grader and judge" in clean and "graded by code alone" not in clean
