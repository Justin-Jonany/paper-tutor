"""evals/parse_quality.py's table-row measures on tiny invented parses (no papers needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))

import parse_quality as pq  # noqa: E402

REF = {"sections": [{"title": "Results", "appendix": False, "text": "\n".join([
    "- Site = Alder; Count = 12.4; Share = 8%; Range = 1.5 ± 0.2",
    "- Site = Birch 2; Count = 7.9; Share = 5%; Range = −2.5 ± 0.1",
    "- Site = Cedar; Count = 21.3; Share = 9%; Range = 0.5 ± 0.3",
])}]}


def parse_of(rows):
    return {"pages": [1], "blocks": [{"type": "table", "zone": "body", "text": "\n".join(rows), "flags": []}],
            "quality": {"flagged_pages": [], "low_quality": False}}


def measure(rows):
    return pq.measure(parse_of(rows), REF, 0)


def test_row_numbers_are_the_numeric_cell_words_in_order():
    assert pq.row_numbers("- [Group 3] Site = Birch2; Count = 7.9; Range = $-2.5 \\pm 0.1$") == ("7.9", "-2.5", "0.1")
    assert pq.row_numbers("- Site = Birch 2; Count = 7.9; Share = 5%; Range = −2.5 ± 0.1") == ("2", "7.9", "5%", "-2.5", "0.1")
    assert pq.row_numbers("- Site = Alder; Note = none") == ()


def test_a_correct_parse_has_every_row_exact():
    res = measure(["- Site = Alder; Count = 12.4; Share = 8%; Range = 1.5 ± 0.2",
                   "- Site = Birch 2; Count = 7.9; Share = 5%; Range = −2.5 ± 0.1",
                   "- [Reeds] Site = Cedar; Count = 21.3; Share = 9%; Range = 0.5 ± 0.3"])
    assert res["rows_exact"] == 100.0 and res["rows_recovered"] == 100.0


def test_merged_rows_still_count_as_recovered_but_not_as_exact():
    res = measure(["- Site = Alder Birch 2 Cedar; Count = 12.4 7.9 21.3; Share = 8% 5% 9%; Range = 1.5 ± 0.2 −2.5 ± 0.1 0.5 ± 0.3"])
    assert res["rows_recovered"] == 100.0       # every word of every row is somewhere in the one row
    assert res["rows_exact"] == 0.0


def test_a_row_with_another_rows_numbers_or_a_wrong_order_is_not_exact():
    res = measure(["- Site = Alder; Count = 12.4; Share = 8%; Range = 1.5 ± 0.2 7.9",
                   "- Site = Birch 2; Count = 5%; Share = 7.9; Range = −2.5 ± 0.1",
                   "- Site = Cedar; Count = 21.3; Share = 9%; Range = 0.5 ± 0.3"])
    assert res["rows_exact"] == round(100 / 3, 1)


def test_no_table_in_the_parse_gives_zero_not_a_crash():
    assert pq.measure({"pages": [], "blocks": [], "quality": {"flagged_pages": [], "low_quality": False}}, REF, 0)["rows_exact"] == 0.0


def test_marks_glued_to_numbers_are_split_off_the_same_way_on_both_sides():
    assert pq.number_tokens("[+0.298, +0.423]") == ("+0.298", "+0.423")
    assert pq.number_tokens("[+0.298,+0.423]") == ("+0.298", "+0.423")
    assert pq.number_tokens("91.1† 88.0* 5→ (0.3) 1.5±0.2") == ("91.1", "88.0", "5", "0.3", "1.5", "0.2")
    assert pq.number_tokens("range 0–3 and 12,345.6") == ("0", "3", "12,345.6")
    assert pq.number_tokens("5\\% and A2, v3") == ("5%",)
    assert pq.number_tokens("P(g\u22652) 402(i) (\u00d710)") == ("2", "10")
    assert pq.number_tokens("P(g\\geq 2) $\\times$ 10") == ("2", "10")
    assert pq.number_tokens("T{=}1 and T=5 and (\u03bb = 5)") == ("1", "5", "5")


def test_a_row_with_glued_marks_is_exact_against_a_reference_that_splits_them():
    ref = {"sections": [{"title": "R", "appendix": False, "text": "- Site = Alder; Gain = [+0.298, +0.423]; Acc = 91.1"}]}
    for parsed in ("- Site = Alder; Gain = [+0.298, +0.423]; Acc = 91.1†", "- Site = Alder; Gain = +0.298 +0.423; Acc = 91.1"):
        assert pq.measure(parse_of([parsed]), ref, 0)["rows_exact"] == 100.0
    # a number that really differs is still wrong: the split makes the test no looser
    assert pq.measure(parse_of(["- Site = Alder; Gain = [+0.298, +0.425]; Acc = 91.1"]), ref, 0)["rows_exact"] == 0.0


def test_norm_title_strips_every_form_of_section_number_the_same_way():
    for t in ("II-A Robot Skills", "IV.1 Robot Skills", "A. Robot Skills", "I. Robot Skills", "B.2 Robot Skills",
              "Appendix C Robot Skills", "3.1. Robot Skills", "C) Robot Skills", "Robot Skills"):
        assert pq.norm_title(t) == "robot skills", t
    assert pq.norm_title("-A Robot Skills") == "robot skills"
    assert pq.norm_title("X-ray Sources") == "x ray sources"
    assert pq.norm_title("A Study of Skills") == pq.norm_title("A. Study of Skills")


def test_number_tokens_reads_the_reference_latex_for_a_minus_and_for_thousands():
    assert pq.number_tokens("r = $-$ 0.12 (0.60)") == ("-0.12", "0.60")
    assert pq.number_tokens("$n=1{,}446$ and 12{,}000") == ("1,446", "12,000")
    assert pq.row_numbers("- A = $-$ 3.5; B = $1{,}446$") == ("-3.5", "1,446")
    assert pq.number_tokens("$+$ 2 and $-$x") == ("+2",)
