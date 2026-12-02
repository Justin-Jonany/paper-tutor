"""unverified_numbers: a number is flagged only if it appears nowhere in the loaded text or tool results."""
import pytest

import tutor

SRC = ["Error was 2.7% with 3.0 KB. Latency fell by -4.5 and rose +1.2. Streams of 1,500,000 readings, 1.2k buckets."]


def bad(answer, sources=SRC):
    return tutor.unverified_numbers(answer, sources)


def test_numbers_in_the_sources_pass():
    assert bad("The error is 2.7% and memory 3.0.") == []


def test_numbers_missing_from_the_sources_are_flagged_once_in_order():
    assert bad("It got 9.9 then 8.8 and 9.9 again.") == ["9.9", "8.8"]


def test_percent_and_fraction_are_the_same_value():
    assert bad("about 0.027 error") == []          # 2.7% is also 0.027
    assert bad("about 27 error") == ["27"]         # but not 27


def test_suffixes_and_thousands_separators():
    assert bad("1.5 million is 1,500,000 and 1200 buckets (1.2k)") == ["1.5"]   # 1.5 alone is not in the sources
    assert bad("1500000 readings") == []


def test_signs_matter():
    assert bad("it fell by -4.5") == []
    assert bad("it fell by -2.7") == ["-2.7"]    # 2.7 is there, but only positive
    assert bad("it rose +1.2") == []
    assert bad("it rose +4.5") == ["+4.5"]       # 4.5 is there, but only negative
    assert bad("it rose by −4.5") == []     # unicode minus


def test_list_markers_and_latex_noise_are_not_claims():
    assert bad("1. First\n2) Second\n- 3.0 KB\n* 2.7%") == []
    assert bad("Let $x_{12}$ and $y^{7}$ and \\frac{3}{4}") == []


def test_sources_are_joined_across_tool_results_and_user_text():
    assert bad("7.7 and 2.7", ["tool result: 7.7", "the user typed 2.7"]) == []
    assert bad("7.7", []) == ["7.7"]


def test_unicode_minus_counts_as_negative_on_both_sides():
    assert bad("fell by \u22122.7") == ["\u22122.7"]            # only +2.7 is in the sources
    assert bad("fell by -4.5", ["it dropped by \u22124.5"]) == []   # a unicode minus in the source is a negative
    assert bad("fell by \u22124.5", ["it rose by 4.5"]) == ["\u22124.5"]
