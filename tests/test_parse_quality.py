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
