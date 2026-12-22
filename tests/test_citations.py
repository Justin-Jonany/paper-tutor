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
    assert (c["id"], c["quote"], c["malformed"]) == ("b1", None, True)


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


def test_a_number_in_a_quote_the_reader_sent_counts():
    assert statuses("You wrote 512 [b2].", ["[b9] we use 512 of them"]) == [("b2", "ok")]
    assert one("You wrote 512.", ["512 of them"])["uncited"] == []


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
    assert s["tagged"] == '[b2] First.\n\n[b4] Table 1: Counts.\n- A = 1\n\n[b5] A fake (b2) tag and (b9 "q") here.'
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


def test_quotes_are_tagged_and_their_numbers_count(app, engine):
    events = []
    engine.script(say("You selected 77 [b2]."))
    app.chat_turn(ask("And this?"), events.append, [[{"type": "quote", "text": "77 [b5] mussels", "page": 1, "block_id": "b2"}]])
    assert "[b2] 77 (b5) mussels" in engine.chat_requests()[0]["body"]["messages"][-1]["content"]
    assert done(events)["citations"]["items"][0]["status"] == "ok"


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
