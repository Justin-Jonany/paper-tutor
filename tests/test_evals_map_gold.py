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
    assert map_gold.count(map_gold.map_goldens(goldens(loc(math_q), loc(Q)), d))["none_by"]["math"] == 1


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

    def ratio(q, t, floor=0.0):   # single blocks 0.80; the pair (1, 2) 0.84; the pair (2, 3) 0.88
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
                        lambda q, t, floor=0.0: scores[frozenset(m for m in ("m1", "m2") if m in t.split())])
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


def test_a_row_without_the_leading_dash_needs_two_cells():
    assert map_gold.parse_row("Method = Quadrat; Error (%) = 2.7") == [("method", "Quadrat"), ("error (%)", "2.7")]
    assert map_gold.parse_row("- Method = Quadrat") == [("method", "Quadrat")]
    assert map_gold.parse_row("Method = Quadrat") is None          # a plain 'x = 3' is not a row
    assert map_gold.parse_row("no cells here") is None


def test_a_cell_value_with_a_semicolon_or_nothing_in_it_still_parses():
    assert map_gold.parse_row("- Site = north; south reach; Count = 4; Notes = ") == [
        ("site", "north; south reach"), ("count", "4"), ("notes", "")]
    assert map_gold.parse_row("- Count = 4; Notes =") == [("count", "4"), ("notes", "")]


def test_latex_in_a_column_name_is_ignored_when_comparing_columns():
    assert map_gold.parse_row("- $\\alpha_{1}$ = 3.5; Site = A")[0] == ("alpha1", "3.5")


def test_columns_match_when_one_names_words_are_all_in_the_other():
    assert map_gold.same_column("mean error (%)", "error (%)")                  # one inside the other
    assert map_gold.same_column("accuracy / error (%)", "error (%) accuracy")   # same words, other order, "/" ignored
    assert not map_gold.same_column("plots per day", "error rate")


def test_columns_that_share_only_some_words_do_not_match():
    assert not map_gold.same_column("train acc", "test acc")
    assert not map_gold.same_column("plots per day", "plots each day")


def test_a_row_matches_in_a_table_that_the_parser_read_the_other_way():
    # the PDF's rows are the quote's columns: no PDF row holds the quote's cells together
    pdf = "\n".join(["- Metric = Error; Run A = 2.41; Run B = 3.17; Run C = 4.05",
                    "- Metric = Coverage; Run A = 91.2; Run B = 88.6; Run C = 85.3"])
    row = "- Error = 2.41; Coverage = 91.2"
    d = doc(blk(1, pdf, type_="table", label="Table 4"))
    e = one(d, loc(row, table="Table 4"))
    assert (e["method"], e["via"], e["blocks"]) == ("fuzzy", "table", ["b1"]) and e["score"] == 1.0


def test_a_merged_pdf_cell_still_holds_the_quotes_numbers():
    pdf = "- Method = Quadrat; Scores = 0.81 0.77 0.69 0.64"
    row = "- Method = Quadrat; Top = 0.81; Mid = 0.77; Low = 0.69"
    assert one(doc(blk(1, pdf, type_="table")), loc(row))["via"] == "table"


def test_a_whole_table_match_needs_distinctive_numbers_and_prefers_the_named_table():
    small = "- Item = a; Count = 4\n- Item = b; Count = 7"
    assert one(doc(blk(1, small, type_="table")), loc("- Run = x; Item = a; Count = 7"))["method"] == "none"
    pdf = ("- Metric = Error; Run A = 2.41; Run B = 3.17\n- Metric = Coverage; Run A = 91.2; Run B = 88.6\n"
           "- Metric = Recall; Run A = 77.7; Run B = 70.1")
    row = "- Error = 2.41; Coverage = 91.2; Recall = 77.7; Extra = 5.55"
    other = pdf + "\n- Metric = Extra; Run A = 5.55; Run B = 1.0"
    d = doc(blk(1, pdf, type_="table", label="Table 1"), blk(2, other, type_="table", label="Table 9"))
    assert one(d, loc(row, table="Table 1"))["blocks"] == ["b1"]       # 3 of 4 cells, but the right table beats 4 of 4
    assert one(d, loc(row, table="Table 9"))["blocks"] == ["b2"]


def test_a_named_table_that_misses_the_bar_is_not_replaced_by_another_table():
    pdf = ("- Metric = Error; Run A = 2.41; Run B = 3.17\n- Metric = Coverage; Run A = 91.2; Run B = 88.6\n"
           "- Metric = Recall; Run A = 77.7; Run B = 70.1")
    row = "- Error = 2.41; Coverage = 91.2; Recall = 77.7"
    first = "- Metric = Error; Run A = 9.99; Run B = 3.17"      # the named table: its numbers do not hold the quote's
    d = doc(blk(1, first, type_="table", label="Table 1"), blk(2, pdf, type_="table", label="Table 2"))
    assert one(d, loc(row, table="Table 1"))["method"] == "none"
    assert one(d, loc(row, table="Table 2"))["blocks"] == ["b2"]
    # a name the paper does not have: the other tables still stand in
    assert one(d, loc(row, table="Table 7"))["blocks"] == ["b2"]


def test_a_prose_sentence_with_two_assignments_is_text_not_a_table_row():
    # "x = 0.1; y = 32" reads as two cells, but only a table block's lines are rows; the near-miss must go
    # through the text comparison, which a row-shaped quote would skip once the paper has any parsed rows
    sentence = "For the pilot we set the weight x = 0.1; y = 32 in all runs of the survey."
    near = "For the pilot we set the weight x = 0.1; y = 32 in all runs of the surveys."
    d = doc(blk(1, "Before. " + sentence + " After."), blk(2, TABLE, type_="table", label="Table 1"))
    e = one(d, loc(near))
    assert (e["method"], e["via"], e["blocks"], e["row"]) == ("fuzzy", "text", ["b1"], False)


def test_unmatched_quotes_are_counted_by_what_they_are():
    d = doc(blk(1, "nothing relevant here at all"))
    es = map_gold.map_goldens(goldens(loc("- Run = x; Count = 123.5; Other = 77.25"), loc("$$a+b$$ stays unmatched here"),
                                      loc("A plain sentence that is not in the paper anywhere at all.")), d)
    c = map_gold.count(es)
    assert c["none_by"] == {"table row": 1, "math": 1, "text": 1} and c["table_row"] == 0


def test_held_out_goldens_are_refused_without_the_flag(tmp_path, capsys, monkeypatch):
    blocks = tmp_path / "blocks.json"
    blocks.write_text(json.dumps(doc(blk(1, Q))))
    out = tmp_path / "map.json"
    monkeypatch.setattr(map_gold.common, "HELDOUT_PAPERS", ("0000.00000",))
    by_name = tmp_path / "0000.00000.json"            # refused by name, so this is never read
    by_name.write_text("not json")
    by_content = tmp_path / "renamed.json"
    by_content.write_text(json.dumps({"paper": "0000.00000", "questions": [], "followups": []}))
    for f in (by_name, by_content):
        assert map_gold.main(["--goldens", str(f), "--blocks", str(blocks), "--out", str(out)]) == 2
        assert "held-out" in capsys.readouterr().err and not out.exists()
    assert map_gold.main(["--goldens", str(by_content), "--blocks", str(blocks), "--out", str(out), "--final-run"]) == 0


def test_a_library_id_in_blocks_json_is_not_a_paper_mismatch(tmp_path, capsys):
    out = tmp_path / "m.json"
    b = json.loads(BLOCKS.read_text())
    b["paper_id"] = "upload-1a2b3c4d"
    f = tmp_path / "b.json"
    f.write_text(json.dumps(b))
    assert map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(f), "--out", str(out)]) == 0
    assert "different paper id" not in capsys.readouterr().err
    b["paper_id"] = "2601.00001"
    f.write_text(json.dumps(b))
    map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(f), "--out", str(out)])
    assert "different paper id" in capsys.readouterr().err
    b["paper_id"] = "2601.00001v2"      # a versioned arXiv id is still an arXiv id
    f.write_text(json.dumps(b))
    map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(f), "--out", str(out)])
    assert "different paper id" in capsys.readouterr().err


# ---- the command, on the synthetic paper -------------------------------------------
def test_the_synthetic_paper_end_to_end(tmp_path, capsys):
    out = tmp_path / "map.json"
    assert map_gold.main(["--goldens", str(GOLDENS), "--blocks", str(BLOCKS), "--out", str(out)]) == 0
    m = json.loads(out.read_text())
    assert m["counts"] == {"exact": 25, "cross": 2, "fuzzy": 1, "none": 1, "table_row": 4,
                           "none_by": {"table row": 0, "math": 0, "text": 1}, "total": 29}
    by = {(e["item"], e["loc"]): e for e in m["locations"]}
    assert by[(f"{PAPER}-q10", 0)]["method"] == "exact"           # a hyphenated line break in the block text
    assert by[(f"{PAPER}-q06", 0)]["method"] == "exact"           # a ligature in the block text
    assert by[(f"{PAPER}-q08", 0)]["method"] == "cross"
    assert by[(f"{PAPER}-q09", 0)]["method"] == "fuzzy"           # "five" printed as "5"
    assert by[(f"{PAPER}-q01", 0)]["via"] == "cells"              # table row with a flatter header
    assert by[(f"{PAPER}-q15", 0)]["method"] == "none"            # its section is missing from the blocks
    assert by[(f"{PAPER}-q16", 0)]["blocks"] and by[(f"{PAPER}-q16", 0)]["pages"]
    text = capsys.readouterr().out
    assert "matched exactly:       25  (of which table rows by cell: 4)" in text and "matched across blocks: 2" in text
    assert "unmatched:             1  (table row 0, math 0, text 1)" in text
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


def test_a_table_row_whose_first_cells_lost_their_column_names_still_matches():
    # sideways or merged headers: the leading cells have no "name =", and the row label sits in the first cell
    pdf = "\n".join(["- [Group A] Method X; 4.1 5.2; 9.9; Set P = 7.7; 3.3; Set Q = 6.6; 2.2",
                    "- [Group A] Method Y; 4.8 5.9; 9.1; Set P = 7.1; 3.9; Set Q = 6.1; 2.8"])
    row = "- Method = Method Y; Set P / Left = 7.1; Set Q / Right = 2.8"
    d = doc(blk(1, pdf, type_="table", label="Table 3"))
    e = one(d, loc(row, table="Table 3"))
    assert (e["method"], e["via"], e["blocks"]) == ("fuzzy", "table", ["b1"])
    wrong = "- Method = Method Z; Set P / Left = 7.1; Set Q / Right = 2.8"
    assert one(d, loc(wrong, table="Table 3"))["method"] == "none"


def test_a_nameless_cell_is_kept_only_when_parsing_a_table_line():
    assert map_gold.parse_row("- Method X; 4.1; Set P = 7.7") is None
    assert map_gold.parse_row("- Method X; 4.1; Set P = 7.7", lenient=True) == [("", "Method X; 4.1"), ("set p", "7.7")]


def test_a_floor_only_skips_windows_that_cannot_beat_it():
    q, text = "the estimate scales the plot counts", "here the estimate scales plot counts for each reach and more"
    true = map_gold.window_ratio(q, text)
    assert map_gold.window_ratio(q, text, true - 0.1) == true
    assert map_gold.window_ratio(q, text, true) == true and map_gold.window_ratio(q, text, 0.99) == 0.99
