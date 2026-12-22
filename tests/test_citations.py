"""citations.py (parsing and the checks), the tagged text the model reads, and the turn: what `done` says, the
forced search, what is stored and exported."""
import json

import pytest

import citations
import library
from conftest import PAPER_ID, run_turn
from fake_engine import call, say

BLOCKS = {
    "b1": {"page": 4, "type": "table",
           "text": "Table 1: Errors by method.\n- Method = Quadrat; Error (%) = 2.7; Days = 3\n- Method = Walk; Error (%) = 9.5; Days = 1"},
    "b2": {"page": 2, "type": "paragraph",
           "text": "Each plot takes 3 ﬁeld days, and the esti-\nmator is “unbiased” with $q = 48$ plots. The share was 0.25."},
}


def one(answer, quotes=()):
    return citations.check(answer, BLOCKS, quotes)


def statuses(answer, quotes=()):
    return [(i["id"], i["status"]) for i in one(answer, quotes)["items"]]


def test_parsing_single_adjacent_listed_repeated_and_quoted():
    got = citations.parse('A [b1]. B [b1][b2 "3 field days"]. C [b2, b1]. D [b2: “unbiased”] [b1]')
    assert [(c["id"], c["quote"]) for c in got] == [("b1", None), ("b1", None), ("b2", "3 field days"), ("b2", None),
                                                    ("b1", None), ("b2", "unbiased"), ("b1", None)]
    assert not any(c["malformed"] for c in got)


def test_a_quote_may_hold_brackets_quote_marks_and_dollars():
    got = citations.parse('X [b2 "see [3] and "this" for $5"] y [b1]')
    assert [c["quote"] for c in got] == ['see [3] and "this" for $5', None]


@pytest.mark.parametrize("text", ["`[b1]`", "```\n[b1]\n```", "```\n[b1]", "$x_{[b1]}$", "$$ [b1] $$", "\\( [b1] \\)",
                                  "[bee] [1] [Table 2] b1 (b1) [b1x]", '[b1 "never closed'])
def test_what_is_not_a_citation(text):
    assert citations.parse(text) == []


def test_malformed_insides_keep_the_id():
    (c,) = citations.parse("x [b1 the words without quote marks]")
    assert (c["id"], c["quote"], c["malformed"]) == ("b1", "the words without quote marks", True)


def test_an_unknown_id():
    r = one("It is so [b77].")
    assert r["items"] == [{"id": "b77", "quote": None, "status": "unknown", "page": None}]


@pytest.mark.parametrize("quote", [
    "3 field days", "the estimator is unbiased", "is \"unbiased\" with q = 48", "**Each plot** takes",
    "Each plot takes ... 48 plots", "EACH PLOT TAKES 3 FIELD DAYS,"])
def test_a_quote_is_found_despite_layout_and_markup(quote):
    assert statuses(f'x [b2 "{quote}"].') == [("b2", "ok")]


@pytest.mark.parametrize("quote", ["4 field days", "8 plots", "the estimator is biased", "48 plots with q",
                                   "Each plot ... 7 days"])
def test_a_quote_that_is_not_there(quote):
    assert statuses(f'x [b2 "{quote}"].') == [("b2", "quote_not_found")]


def test_a_table_quote_may_skip_cells_of_one_row_but_not_mix_rows():
    assert statuses('x [b1 "Quadrat 2.7"].') == [("b1", "ok")]
    assert statuses('x [b1 "Quadrat 9.5"].') == [("b1", "quote_not_found")]


def test_numbers_must_be_in_a_block_cited_for_the_sentence():
    assert statuses("The error is 2.7% [b1]. A share of 25% [b2].") == [("b1", "ok"), ("b2", "ok")]
    r = one("The error is 3.1% [b1]. Fine.")
    assert r["items"][0]["status"] == "number_not_found" and r["items"][0]["numbers"] == ["3.1%"]
    # two citations pool their numbers
    assert statuses("2.7 and 48 [b1][b2].") == [("b1", "ok"), ("b2", "ok")]


def test_a_citation_after_the_full_stop_or_on_its_own_line_belongs_to_the_sentence():
    for answer in ("The error is 2.7. [b1]", "The error is 2.7.\n[b1]", "The error is 2.7 [b1]."):
        r = one(answer)
        assert r["uncited"] == [] and r["items"][0]["status"] == "ok", answer


def test_a_number_only_the_reader_wrote_never_makes_a_citation_ok():
    assert statuses("Yes, it is 99% [b2].", ["Is it 99%?"]) == [("b2", "number_not_found")]
    assert statuses("You selected 512 [b2].", ["[b9] we use 512 of them"]) == [("b2", "number_not_found")]


def test_an_uncited_number_of_the_readers_is_marked_as_theirs():
    (u,) = one("For 512 of them it walks.", ["What about 512?"])["uncited"]
    assert (u["numbers"], u["asked"]) == (["512"], "not_in_paper")
    a, b = one("The 48 plots and the 512 of you.", ["48 or 512?"])["uncited"]
    assert [(a["numbers"], a["asked"]), (b["numbers"], b["asked"])] == [(["48"], "in_paper"), (["512"], "not_in_paper")]
    assert "asked" not in one("It takes 41 days.", ["48?"])["uncited"][0]


def test_block_ids_are_never_read_as_numbers():
    assert one("It is 9 [b2].", ["[b9] nothing"])["items"][0]["status"] == "number_not_found"


def test_a_number_computed_from_two_supported_ones():
    assert statuses("It drops from 9.5 to 2.7, a difference of 6.8 [b1].") == [("b1", "ok")]
    assert statuses("A difference of 6.8 [b1].") == [("b1", "number_not_found")]


def test_sentences_with_numbers_and_no_citation():
    r = one("It takes 3 days. The rest is cited [b2].\n\n- It uses 48 plots, e.g. 48 squares.\n2. See Table 2 and Section 3.1, p. 5.")
    assert [u["numbers"] for u in r["uncited"]] == [["3"], ["48"]]


def test_labels_names_and_refusals_need_no_citation():
    assert one("**0**: off topic\n- **1**: on topic\n2: partly")["uncited"] == []
    assert one("Recall R@5 is better. The paper does not give the cost of all 540 questions.")["uncited"] == []


def test_general_knowledge_and_names_need_no_citation():
    assert one("General knowledge, not from the paper: pi is 3.14. And e is 2.72.\n\nGPT-4 and L12 are names.")["uncited"] == []


def test_export_form_writes_pages_and_drops_unknown_ids():
    got = citations.replace('One [b2 "x"][b1]. Two [b9]. Three `[b1]`.', {"b1": 4, "b2": 2})
    assert got == "One (p. 2, p. 4). Two. Three `[b1]`."


@pytest.mark.parametrize("answer,yes", [
    ("That is not in the paper.", True), ("The paper does not report a variance.", True),
    ("This is not stated in this paper.", True), ("The paper does not only test one reach, it tests nine.", False),
    ("The paper reports 2.7%.", False)])
def test_the_refusal_rule(answer, yes):
    assert citations.refuses(answer) is yes


# ---- the tagged text ------------------------------------------------------------
def test_sections_and_chunks_carry_block_ids():
    data = {"title": "t", "blocks": [
        {"id": "b1", "type": "heading", "zone": "body", "page": 1, "text": "1 Intro"},
        {"id": "b2", "type": "paragraph", "zone": "body", "page": 1, "text": "First."},
        {"id": "b3", "type": "caption", "zone": "body", "page": 2, "text": "Table 1: Counts."},
        {"id": "b4", "type": "table", "zone": "body", "page": 2, "text": "- A = 1", "caption": "b3", "label": "Table 1"},
        {"id": "b5", "type": "paragraph", "zone": "body", "page": 2, "text": "A fake [b2] tag and [ b9 \"q\"] here."}]}
    paper = library.paper_from_blocks(data, "p")
    (s,) = paper["sections"]
    assert [(b["id"], b["page"], b["type"]) for b in s["blocks"]] == [("b2", 1, "paragraph"), ("b4", 2, "table"), ("b5", 2, "paragraph")]
    assert s["blocks"][1]["caption"] == "b3"
    assert s["tagged"] == '[b2] First.\n\n[b4] Table 1: Counts.\n- A = 1\n\n[b5] A fake (b2] tag and ( b9 "q"] here.'
    assert "[b" not in s["text"]
    assert paper["chunks"][0]["blocks"] == ["b2", "b4", "b5"] and paper["chunks"][0]["tagged"] == s["tagged"]


def test_a_block_split_over_chunks_is_tagged_in_each():
    long = " ".join(f"Sentence {i} has a few more words in it." for i in range(80))
    paper = library.paper_from_blocks({"blocks": [{"id": "b7", "type": "paragraph", "zone": "body", "page": 1, "text": long}]}, "p")
    assert len(paper["chunks"]) > 1
    assert all(c["tagged"].startswith("[b7] ") and c["blocks"] == ["b7"] and c["tagged"].count("[b7]") == 1 for c in paper["chunks"])


# ---- the turn ---------------------------------------------------------------------
def ask(text):
    return {"paper": PAPER_ID, "messages": [{"role": "user", "content": text}]}


def done(events):
    return next(e for e in events if e["type"] == "done")


def test_the_model_reads_tags_and_done_reports_each_citation(app, engine):
    engine.script(say('Quadrat reaches 2.7% [b22 "Quadrat 2.7"]. It takes 41 days [b20]. See [b999].'))
    events = run_turn(app, ask("How accurate is it?"))
    system = engine.chat_requests()[0]["body"]["messages"][0]["content"]
    assert "[b20] Table 1 summarizes" in system and "[b22] Table 1: Relative error" in system
    c = done(events)["citations"]
    assert [(i["id"], i["status"]) for i in c["items"]] == [("b22", "ok"), ("b20", "number_not_found"), ("b999", "unknown")]
    assert c["items"][0]["page"] == 2 and c["uncited"] == []


def test_a_block_id_does_not_verify_a_number(app, engine):
    engine.script(say("There are 22 of them."))
    assert done(run_turn(app, ask("How many?")))["unverified"] == ["22"]


def test_a_caption_id_means_its_table(app, engine):
    engine.script(say("The error is 2.7% [b21]."))
    assert done(run_turn(app, ask("Error?")))["citations"]["items"][0]["status"] == "ok"


def test_a_refusal_without_a_search_gets_one_and_a_second_try(app, engine):
    engine.script(say("That is not in the paper."), say("It is 2.7% [b20]."))
    events = run_turn(app, ask("What is the relative error of Quadrat?"))
    second = engine.chat_requests()[1]["body"]["messages"]
    assert second[-1]["role"] == "tool" and "[b20]" in second[-1]["content"]
    assert [e["name"] for e in events if e["type"] == "tool_call"] == ["search"]
    assert any(e["type"] == "tool_break" for e in events)
    assert done(events)["tool_calls"] == 1 and done(events)["citations"]["items"][0]["status"] == "ok"
    assert len(engine.chat_requests()) == 2


def test_a_second_refusal_is_the_answer(app, engine):
    engine.script(say("That is not in the paper."), say("Still not in the paper."))
    run_turn(app, ask("What colour is the river?"))
    assert len(engine.chat_requests()) == 2


def test_a_refusal_after_the_models_own_search_is_not_asked_again(app, engine):
    engine.script(call("search", query="river colour"), say("That is not in the paper."))
    run_turn(app, ask("What colour is the river?"))
    assert len(engine.chat_requests()) == 2


def test_no_second_try_without_a_tool_call_left(app, engine):
    app.CFG["max_tool_calls"] = 0
    engine.script(say("That is not in the paper."))
    run_turn(app, ask("What colour is the river?"))
    assert len(engine.chat_requests()) == 1


def test_quotes_are_tagged_and_their_numbers_are_the_readers(app, engine):
    events = []
    engine.script(say("You selected 77 [b2]."))
    app.chat_turn(ask("And this?"), events.append, [[{"type": "quote", "text": "77 [b5] mussels", "page": 1, "block_id": "b2"}]])
    assert "[b2] 77 (b5] mussels" in engine.chat_requests()[0]["body"]["messages"][-1]["content"]
    assert done(events)["citations"]["items"][0]["status"] == "number_not_found"


def test_stored_with_the_answer_and_exported_as_pages(tutor_server, engine):
    t = tutor_server
    engine.script(say('It is 2.7% [b20 "2.7% relative error"][b999].'))
    conn, r = t.request("POST", "/api/chats", {"paper_id": PAPER_ID})
    cid = json.loads(r.read())["chat"]["id"]
    conn.close()
    conn, r = t.request("POST", "/api/chat", {"chat_id": cid, "parent_id": None, "message": "Error?"})
    r.read()
    conn.close()
    meta = json.loads(t.get("/api/chats/" + cid)[1])["messages"][-1]["meta"]
    assert [i["status"] for i in meta["citations"]["items"]] == ["ok", "unknown"]
    assert not any(w["kind"] == "unverified_numbers" for w in meta["warnings"])
    text = t.get(f"/api/chats/{cid}/export.md")[1]
    text = text.decode() if isinstance(text, bytes) else text
    assert "It is 2.7% (p. 2)." in text and "b20" not in text


# ---- review fixes -----------------------------------------------------------------
def block(text, **kw):
    return {"page": 1, "type": "paragraph", "text": text, **kw}


@pytest.mark.parametrize("text,quote", [("It is unbiased with q.", "biased with q"), ("An insignificant gain.", "significant gain"),
                                        ("It is unsupervised.", "supervised"), ("The plots were wet.", "plot")])
def test_a_quote_does_not_match_inside_a_word(text, quote):
    assert citations.check(f'x [b1 "{quote}"].', {"b1": block(text)})["items"][0]["status"] == "quote_not_found"


@pytest.mark.parametrize("cite", ['[b2 "made up words].', "[b2 'made up words']", "[b2 the river is made up]"])
def test_a_malformed_citation_is_checked_not_hidden(cite):
    (item,) = one("It wins " + cite)["items"]
    assert item["status"] == "quote_not_found" and "made up" in item["quote"]


def test_a_malformed_citation_with_true_words_is_ok():
    assert statuses("x [b2 'field days']") == [("b2", "ok")]


@pytest.mark.parametrize("quote,status", [
    ("Error (%) = 2.7", "ok"), ("Method = Quadrat; Days = 3", "ok"), ("Quadrat; Error (%) = 2.7", "ok"),
    ("Error (%) = 3", "quote_not_found"), ("Method = Walk; Error (%) = 2.7", "quote_not_found"),
    ("Method = Quadrat; Error (%) = 9.5", "quote_not_found"), ("(%) = 2.7", "quote_not_found")])
def test_a_key_value_quote_needs_whole_cells_of_one_row(quote, status):
    assert statuses(f'x [b1 "{quote}"].') == [("b1", status)]


def test_one_digit_is_never_worked_out_and_a_worked_out_number_says_so():
    assert statuses("There were 9.5, 2.7 and 7 [b1].") == [("b1", "number_not_found")]   # 9.5 - 2.7 = 6.8 -> "7"
    (item,) = one("From 9.5 to 2.7, a difference of 6.8 [b1].")["items"]
    assert item["status"] == "ok" and item["computed"] is True
    assert "computed" not in one("It is 9.5 [b1].")["items"][0]


@pytest.mark.parametrize("answer", ["In Table 2, 48 plots were used.", "In Figure 1 and 48 more plots."])
def test_a_number_after_one_table_is_checked(answer):
    assert one(answer)["uncited"][0]["numbers"] == ["48"]


def test_a_plural_names_a_list_of_places():
    assert one("See Tables 2, 3 and 4, or Sections 5 to 7.")["uncited"] == []
    assert statuses("In Table 1, 9.9 is the error [b1].") == [("b1", "number_not_found")]


@pytest.mark.parametrize("quote", ["48 plots were used", "in total. 48 plots", ".5 of them"])
def test_a_quote_next_to_a_full_stop(quote):
    b = {"b1": block("These were walked in total. 48 plots were used, and .5 of them.")}
    assert citations.check(f'x [b1 "{quote}"].', b)["items"][0]["status"] == "ok"


@pytest.mark.parametrize("answer", [
    "**1. Method**\nIt walks.", "## 2. Results\nIt walks.", "$$\nL = 2x + 3\n$$", "```\n\nx = 12\n```",
    "It 1) walks and 2) counts."])
def test_headings_formulas_code_and_list_markers_claim_nothing(answer):
    assert one(answer)["uncited"] == []


def test_a_number_in_brackets_is_still_a_claim():
    assert one("It walks (n = 48).")["uncited"][0]["numbers"] == ["48"]


def test_a_citation_that_opens_a_bullet_stays_on_it():
    r = one("- It is unbiased [b2].\n- [b1] reports 9.5 for Walk.")
    assert r["uncited"] == [] and statuses("- It is wide [b2].\n- [b1] reports 48 plots.")[1] == ("b1", "number_not_found")


def test_a_markdown_table_takes_the_citation_under_it():
    r = one("| Method | Error |\n|---|---|\n| Quadrat | 2.7 |\n| Walk | 9.5 |\n[b1]")
    assert r["uncited"] == [] and r["items"][0]["status"] == "ok"


def test_one_quote_for_a_list_goes_to_the_block_that_holds_it():
    r = one('x [b1, b2 "3 field days"].')
    assert [(i["id"], i["quote"], i["status"]) for i in r["items"]] == [("b1", None, "ok"), ("b2", "3 field days", "ok")]


def test_two_quotes_in_one_bracket():
    r = one('x [b1 "Walk", b2 "3 field days"].')
    assert [(i["id"], i["quote"], i["status"]) for i in r["items"]] == [("b1", "Walk", "ok"), ("b2", "3 field days", "ok")]


def test_a_caption_that_holds_rows_is_matched_as_a_table():
    b = {"b1": block("Table 3: Read.\n- Method = Walk; Error = 9.5; Days = 1", type="caption")}
    assert citations.check('x [b1 "Walk 1"].', b)["items"][0]["status"] == "ok"


def test_the_parsers_rows_count_where_the_shown_text_only_points():
    b = {"b1": block("Table 4: see the table above.", type="table", raw="- A = 12.5")}
    assert citations.check('It is 12.5 [b1 "A = 12.5"].', b)["items"][0]["status"] == "ok"


def test_a_correct_rounding_of_a_printed_number_counts():
    b = {"b1": block("It was 97.35% of 2.04 plots.")}
    assert citations.check("About 97% [b1].", b)["items"][0]["status"] == "ok"
    assert citations.check("About 98% [b1].", b)["items"][0]["status"] == "number_not_found"
    assert citations.check("About 2 [b1].", b)["items"][0]["status"] == "number_not_found"   # one digit: too loose


def test_general_knowledge_does_not_switch_off_a_cited_sentence():
    assert statuses("General knowledge: the paper reports 99% [b1].") == [("b1", "number_not_found")]


def test_a_nul_in_an_answer_does_not_crash():
    assert one("It is \x007\x00 [b2].")["items"][0]["status"] == "number_not_found"


@pytest.mark.parametrize("text", ['[b2 "see [3] and more"]', "[b2\n]", "[b2 " + "x" * 300 + "]", "[ b2"])
def test_no_paper_text_reads_as_a_tag(text):
    assert citations.parse(citations.defuse_tags(text)) == [] and "[" + "b2" not in citations.defuse_tags(text)


def test_a_part_that_starts_inside_a_block_names_it_again():
    parts = citations.carry_tags([["[b1] one", "", "[b2]", "- a = 1"], ["- a = 2"], ["", "[b3] two"], ["more"]])
    assert [p[0] for p in parts] == ["[b1] one", "[b2]", "", "[b3]"]


@pytest.mark.parametrize("answer,yes", [
    ("The paper does not report a variance. It gives the mean.", True),
    ("The error is 2.7% [b1]. The paper does not report a variance.", False),
    ("It is small. The paper does not report a variance.", False),
    ("The paper does not report a variance [b1].", False)])
def test_only_an_uncited_opening_refusal_is_searched_again(answer, yes):
    assert citations.opens_with_refusal(answer) is yes


def test_the_check_gets_the_readers_words_without_the_prompts_wrapper(app, engine):
    events = []
    engine.script(say("For 500 plots it walks. There are 41 of them."))
    app.chat_turn(ask("What for 500 plots?"), events.append, [[{"type": "quote", "text": "mussels", "page": 41, "block_id": "b2"}]])
    got = {tuple(u["numbers"]): u.get("asked") for u in done(events)["citations"]["uncited"]}
    assert got[("500",)] == "not_in_paper" and got[("41",)] is None   # 41 is only the wrapper's page number


def test_a_cited_answer_with_a_caveat_is_kept(app, engine):
    engine.script(say("The error is 2.7% [b20]. The paper does not report a variance."), say("again"))
    run_turn(app, ask("Error?"))
    assert len(engine.chat_requests()) == 1


# ---- names and written-out amounts ------------------------------------------------
NAMED = {"b1": block("The 13F forms were read by Opus 5.5 in 7ms. In 12 cases, on January 3, the cases ran in order."),
         "b2": block("It took 4 days.")}


@pytest.mark.parametrize("answer", ["The 13F forms took 4 days [b2].", "Opus 5.5 took 4 days [b2].", "The 13F forms were read."])
def test_a_number_inside_a_name_the_paper_prints_is_no_claim(answer):
    r = citations.check(answer, NAMED)
    assert r["uncited"] == [] and [i["status"] for i in r["items"]] in ([], ["ok"])


@pytest.mark.parametrize("answer,wrong", [
    ("The 14F forms [b2].", "14"), ("Opus 5.6 ran [b2].", "5.6"), ("Sonnet 5.5 ran [b2].", "5.5"),
    ("It took 7ms [b2].", "7"), ("Opus 5.5% of them [b2].", "5.5%"), ("opus 5.5 ran [b2].", "5.5"),
    ("In 12 of them [b2].", "12"), ("On January 3 it ran [b2].", "3")])   # printed pairs, but not names
def test_a_number_that_is_not_a_printed_name_is_still_checked(answer, wrong):
    (item,) = citations.check(answer, NAMED)["items"]
    assert item["status"] == "number_not_found" and item["numbers"] == [wrong]


@pytest.mark.parametrize("printed,said", [("$0.54 million", "540,000"), ("540,000 dollars", "$0.54 million"),
                                          ("2 billion", "2,000,000,000"), ("$0.54 million", "$0.54 million")])
def test_an_amount_written_out_is_the_same_amount(printed, said):
    r = citations.check(f"It was {said} [b1].", {"b1": block(f"It cost {printed} then.")})
    assert r["items"][0]["status"] == "ok"


@pytest.mark.parametrize("printed,said", [("$0.54 million", "54,000"), ("$0.54 million", "$0.54 billion in full 540,000,000"),
                                          ("540,000 dollars", "$0.55 million"), ("0.54 metres", "540,000")])
def test_a_wrong_amount_is_still_wrong(printed, said):
    r = citations.check(f"It was {said} [b1].", {"b1": block(f"It cost {printed} then.")})
    assert r["items"][0]["status"] == "number_not_found"


# ---- the re-check's findings ------------------------------------------------------
@pytest.mark.parametrize("quote", ["- Method = Quadrat; Error (%) = 2.7", "Method = Quadrat, Error (%) = 2.7",
                                   "- Method = Walk, Error (%) = 9.5, Days = 1"])
def test_a_row_copied_verbatim_or_with_commas_is_found(quote):
    assert statuses(f'x [b1 "{quote}"].') == [("b1", "ok")]


def test_commas_do_not_mix_rows():
    assert statuses('x [b1 "Method = Quadrat, Error (%) = 9.5"].') == [("b1", "quote_not_found")]


@pytest.mark.parametrize("cite,ids", [("[b2, p. 7]", ["b2"]), ("[b2 and b1]", ["b2", "b1"]), ("[b2 & b1]", ["b2", "b1"]),
                                      ("[b2, p. 7, and b1, pages 3-4]", ["b2", "b1"])])
def test_page_words_and_and_between_ids(cite, ids):
    got = citations.parse("x " + cite)
    assert [c["id"] for c in got] == ids and not any(c["malformed"] or c["quote"] for c in got)


@pytest.mark.parametrize("cite", ["[b1, Table 1]", "[b1 andes]"])
def test_other_leftover_text_stays_malformed(cite):
    assert citations.parse("x " + cite)[0]["malformed"]


def test_two_quotes_joined_by_and():
    assert [c["quote"] for c in citations.parse('[b1 "Walk" and b2 "field days"]')] == ["Walk", "field days"]


def test_a_footnote_digit_glued_to_a_word_of_the_block():
    b = {"b1": block("It beat the baseline1 by far. It is unbiased2.")}
    for quote, status in [("beat the baseline", "ok"), ("the baseline by far", "ok"), ("biased", "quote_not_found")]:
        assert citations.check(f'x [b1 "{quote}"].', b)["items"][0]["status"] == status, quote


@pytest.mark.parametrize("gap", ["\n", "\n\n", "\n\n\n"])
def test_the_citation_under_a_table_belongs_to_it(gap):
    r = one("| Method | Error |\n|---|---|\n| Quadrat | 2.7 |\n| Walk | 9.5 |" + gap + "[b1]")
    assert r["uncited"] == [] and r["items"][0]["status"] == "ok"


@pytest.mark.parametrize("answer", ["No. The paper does not report a variance.", "Yes.\nThe paper does not report it."])
def test_a_refusal_after_a_bare_yes_or_no(answer):
    assert citations.opens_with_refusal(answer)
