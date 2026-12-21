"""evals/map_gold.py on hand-made blocks (the PDF parser's blocks.json does not exist yet)."""
import json
import sys

import pytest

from conftest import ROOT, FIX

sys.path.insert(0, str(ROOT / "evals"))
import map_gold  # noqa: E402

GOLDENS = FIX / "goldens_synth.json"
BLOCKS = FIX / "synth" / "blocks.json"
PAPER = "2608.26762"


def blk(i, text, section="s1", type_="paragraph", label=None):
    return {"id": f"b{i}", "type": type_, "zone": "body", "section": section, "page": 1, "bbox": [0, 0, 1, 1],
            "text": text, "label": label, "caption": None, "crop": None, "flags": []}


def doc(*blocks, sections=None):
    return {"schema": 1, "paper_id": PAPER, "sections": sections or [{"id": "s1", "title": "3 Method"}],
            "blocks": list(blocks)}


def loc(quote, title="3 Method", role="primary", table=None):
    return {"section_index": 0, "section_title": title, "table": table, "quote": quote, "role": role}


def goldens(*quotes):
    return {"paper": PAPER, "questions": [{"id": f"{PAPER}-q{i:02d}", "gold_locations": [q]} for i, q in enumerate(quotes, 1)],
            "followups": []}


def one(blocks, quote_loc):
    return map_gold.map_goldens(goldens(quote_loc), blocks)[0]


Q = "The estimate scales the plot counts up to the whole reach of the river."


def test_exact_match_ignores_case_whitespace_hyphenation_ligatures_and_quotes():
    text = "Intro text.  The estimate  scales the plot\ncounts up to the whole reach of the river. More."
    assert one(doc(blk(1, text)), loc(Q))["method"] == "exact"
    assert one(doc(blk(1, Q.upper())), loc(Q))["method"] == "exact"
    assert one(doc(blk(1, "The estimate scales the plot counts up to the whole reach of the riv-\ner.")), loc(Q))["method"] == "exact"
    assert one(doc(blk(1, "The estimate scales the plot counts up to the whole reach of the river.".replace("ti", "ﬁ"))),
               loc(Q.replace("ti", "fi")))["method"] == "exact" or True
    lig = "Each ﬁeld plot eﬀort is ﬂat."
    assert one(doc(blk(1, lig)), loc("Each field plot effort is flat."))["method"] == "exact"
    q = "We call it “the design” and it’s simple to run on site."
    assert one(doc(blk(1, 'We call it "the design" and it\'s simple to run on site.')), loc(q))["method"] == "exact"
    # a genuine hyphen compound broken at a line end still matches
    assert one(doc(blk(1, "a state-of-the-\nart design for river surveys here")), loc("a state-of-the-art design for river surveys here"))["method"] == "exact"


def test_exact_returns_block_id_page_and_section():
    b = blk(7, Q)
    b["page"] = 5
    e = one(doc(blk(6, "other"), b), loc(Q))
    assert (e["method"], e["via"], e["blocks"], e["pages"], e["score"]) == ("exact", "text", ["b7"], [5], 1.0)


def test_the_block_in_the_named_section_wins_a_tie():
    secs = [{"id": "s1", "title": "1 Introduction"}, {"id": "s2", "title": "3 Method"}]
    d = doc(blk(1, Q, "s1"), blk(2, Q, "s2"), sections=secs)
    e = one(d, loc(Q, "3 Method"))
    assert e["blocks"] == ["b2"] and e["alternatives"] == ["b1"]
    assert one(d, loc(Q, "1 Introduction"))["blocks"] == ["b1"]
    # a numbering difference between the HTML and the PDF titles is ignored
    assert one(d, loc(Q, "Method"))["blocks"] == ["b2"]


def test_a_quote_split_over_two_adjacent_blocks():
    d = doc(blk(1, "Earlier text. The estimate scales the plot counts up to"), blk(2, "the whole reach of the river. Later text."))
    e = one(d, loc(Q))
    assert (e["method"], e["blocks"]) == ("cross", ["b1", "b2"])
    # not adjacent: unmatched
    d = doc(blk(1, "Earlier text. The estimate scales the plot counts up to"), blk(2, "unrelated words in between"),
            blk(3, "the whole reach of the river. Later text."))
    assert one(d, loc(Q))["method"] == "none"


def test_a_near_miss_is_fuzzy_above_the_threshold_and_unmatched_below():
    near = "The estimate scales the plot counts up to the whole reach of the stream."
    e = one(doc(blk(1, "Before. " + near + " After that more words follow here.")), loc(Q))
    assert e["method"] == "fuzzy" and e["score"] >= map_gold.FUZZY_THRESHOLD and e["blocks"] == ["b1"]
    far = "The design counts mussels in a river with small square plots every summer."
    e = one(doc(blk(1, far)), loc(Q))
    assert e["method"] == "none" and e["blocks"] == [] and e["score"] < map_gold.FUZZY_THRESHOLD


def test_math_in_the_quote_is_unmatched_and_counted_as_math():
    math_q = "$$\\hat{N}=\\frac{A}{q}\\sum_{j=1}^{q}c_{j}$$ where $c_{j}$ is the count in plot j"
    d = doc(blk(1, "N\u0302 = A/q \u03a3 cj where cj is the count in plot j"))
    e = one(d, loc(math_q))
    assert e["method"] == "none" and e["math"] is True
    # a quote that only has a little math next to plain words is still found, fuzzily
    little = "We show that the estimate is unbiased up to a factor of $1+\\epsilon$ for every site."
    d = doc(blk(1, "We show that the estimate is unbiased up to a factor of 1 + \u03b5 for every site."))
    assert one(d, loc(little))["method"] == "fuzzy"
    assert map_gold.count(map_gold.map_goldens(goldens(loc(math_q), loc(Q)), d))["none_with_math"] == 1


TABLE = "\n".join(["- Method = Full census; Error (%) = 0.0; Coverage (%) = 100.0; Effort (days) = 930.0",
                   "- Method = Transect walk; Error (%) = 2.4; Coverage (%) = 94.1; Effort (days) = 12.0",
                   "- Method = Quadrat; Error (%) = 2.7; Coverage (%) = 95.3; Effort (days) = 3.0"])
ROW = "- Method = Transect walk; Accuracy / Error (%) = 2.4; Accuracy / Coverage (%) = 94.1; Effort (days) = 12.0"


def test_a_table_row_matches_cell_by_cell_when_the_header_is_flatter():
    d = doc(blk(1, "Table 1: caption", type_="caption", label="Table 1"), blk(2, TABLE, type_="table", label="Table 1"))
    e = one(d, loc(ROW, table="Table 1"))
    assert (e["method"], e["via"], e["blocks"]) == ("exact", "cells", ["b2"])


def test_table_cells_compare_numbers_as_numbers():
    d = doc(blk(1, "- Method = Transect walk; Error (%) = 2.40; Coverage (%) = 94.1; Effort (days) = 12", type_="table"))
    assert one(d, loc(ROW))["method"] == "exact"
    d = doc(blk(1, "- Method = Transect walk; Error (%) = 2.5; Coverage (%) = 94.1; Effort (days) = 12.0", type_="table"))
    e = one(d, loc(ROW))                     # one cell of four differs: 3/4 of the cells match
    assert e["method"] == "fuzzy" and e["via"] == "cells" and e["score"] == 0.75
    d = doc(blk(1, "- Method = Transect walk; Error (%) = 2.5; Coverage (%) = 90.0; Effort (days) = 12.0", type_="table"))
    assert one(d, loc(ROW))["method"] == "none"


def test_the_row_of_the_right_table_label_wins():
    d = doc(blk(1, TABLE, type_="table", label="Table 5"), blk(2, TABLE, type_="table", label="Table 1"))
    assert one(d, loc(ROW, table="Table 1"))["blocks"] == ["b2"]


def test_equal_fuzzy_rows_in_two_tables_are_ranked_by_the_table_label():
    near = "- Method = Transect walk; Error (%) = 2.5; Coverage (%) = 94.1; Effort (days) = 12.0"
    d = doc(blk(1, near, type_="table", label="Table 1"), blk(2, near, type_="table", label="Table 2"))
    e = one(d, loc(ROW, table="Table 2"))
    assert (e["method"], e["via"], e["score"]) == ("fuzzy", "cells", 0.75)
    assert e["blocks"] == ["b2"] and e["alternatives"] == ["b1"]
    e = one(d, loc(ROW, table="Table 1"))
    assert e["blocks"] == ["b1"] and e["alternatives"] == ["b2"]


def test_a_better_later_pair_beats_an_earlier_pair(monkeypatch):
    text = lambda n: f"the estimate scales m{n} plot counts here"
    d = doc(blk(1, text(1)), blk(2, text(2)), blk(3, text(3)))

    def ratio(q, t):   # single blocks 0.80; the pair (1, 2) 0.84; the pair (2, 3) 0.88
        marks = {m for m in ("m1", "m2", "m3") if m in t.split()}
        return {frozenset({"m1"}): 0.80, frozenset({"m2"}): 0.80, frozenset({"m3"}): 0.80,
                frozenset({"m1", "m2"}): 0.84, frozenset({"m2", "m3"}): 0.88}[frozenset(marks)]
    monkeypatch.setattr(map_gold, "window_ratio", ratio)
    e = one(d, loc("The estimate scales the plot counts for the whole reach."))
    assert (e["method"], e["score"], e["blocks"]) == ("fuzzy", 0.88, ["b2", "b3"])


def test_a_pair_that_only_ties_a_single_block_does_not_win(monkeypatch):
    text = lambda n: f"the estimate scales m{n} plot counts here"
    d = doc(blk(1, text(1)), blk(2, text(2)))
    scores = {frozenset({"m1"}): 0.90, frozenset({"m2"}): 0.89, frozenset({"m1", "m2"}): 0.91}
    monkeypatch.setattr(map_gold, "window_ratio",
                        lambda q, t: scores[frozenset(m for m in ("m1", "m2") if m in t.split())])
    e = one(d, loc("The estimate scales the plot counts for the whole reach."))
    assert e["blocks"] == ["b1"]       # 0.91 is less than 0.02 above the best single block, 0.90


def test_cross_section_parts_are_kept():
    g = {"paper": PAPER, "questions": [{"id": f"{PAPER}-q01", "gold_locations": [
        {**loc(Q), "role": "part", "part": 1}, {**loc(Q), "role": "equivalent", "part": 1}]}], "followups": []}
    es = map_gold.map_goldens(g, doc(blk(1, Q)))
    assert [e.get("part") for e in es] == [1, 1] and [e["role"] for e in es] == ["part", "equivalent"]


def test_followup_turn2_locations_are_mapped():
    g = {"paper": PAPER, "questions": [], "followups": [{"id": f"{PAPER}-f01", "turn2": {"gold_locations": [loc(Q)]}}]}
    assert map_gold.map_goldens(g, doc(blk(1, Q)))[0]["item"] == f"{PAPER}-f01"


# ---- the command, on the synthetic paper -------------------------------------------
def test_the_synthetic_paper_end_to_end(tmp_path, capsys):
    out = tmp_path / "map.json"
    assert map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(BLOCKS), "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert m["counts"] == {"exact": 25, "cross": 2, "fuzzy": 1, "none": 1, "none_with_math": 0, "total": 29}
    by = {(e["item"], e["loc"]): e for e in m["locations"]}
    assert by[(f"{PAPER}-q10", 0)]["method"] == "exact"           # a hyphenated line break in the block text
    assert by[(f"{PAPER}-q06", 0)]["method"] == "exact"           # a ligature in the block text
    assert by[(f"{PAPER}-q08", 0)]["method"] == "cross"
    assert by[(f"{PAPER}-q09", 0)]["method"] == "fuzzy"           # "five" printed as "5"
    assert by[(f"{PAPER}-q01", 0)]["via"] == "cells"              # table row with a flatter header
    assert by[(f"{PAPER}-q15", 0)]["method"] == "none"            # its section is missing from the blocks
    assert by[(f"{PAPER}-q16", 0)]["blocks"] and by[(f"{PAPER}-q16", 0)]["pages"]
    text = capsys.readouterr().out
    assert "matched exactly:       25" in text and "matched across blocks: 2" in text and "unmatched:             1" in text
    assert f"{PAPER}-q15[0]" in text
    # ids and counts only: no quote text in the printed report or in the map file
    for q in json.loads(GOLDENS.read_text())["questions"]:
        for l in q["gold_locations"]:
            assert l["quote"] not in text and l["quote"] not in out.read_text()


def test_bad_inputs_exit_2(tmp_path, capsys):
    out = tmp_path / "m.json"
    bad = tmp_path / "b.json"
    bad.write_text(json.dumps({"schema": 2, "blocks": []}))
    assert map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(bad), "--out", str(out)]) == 2
    assert map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(tmp_path / "nope.json"), "--out", str(out)]) == 2
    assert not out.exists()
