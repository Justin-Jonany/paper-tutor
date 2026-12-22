"""citations.py (the passage chosen for a sentence, the sentence or row to mark, the numbers no passage holds) and the
turn: what `done` says, the forced search, what is stored and exported."""
import hashlib
import json

import pytest

import citations
from conftest import PAPER_ID, make_package, run_turn
from fake_engine import call, say


def block(text, page=1, type="paragraph", **kw):
    return {"text": text, "page": page, "type": type, **kw}


BLOCKS = {
    "b1": block("Table 1: Firing results by kiln.\n- Kiln = North; Hours = 9; Cracked pots = 4\n"
                "- Kiln = South; Hours = 14; Cracked pots = 11", 4, "table"),
    "b2": block("Each glaze sample matured slowly in the north kiln. The porcelain tiles kept a glossy celadon surface. "
                "The stoneware mugs turned matte after the second firing.", 2),
    "b3": block("Ash from orchard wood gave the deepest colour. It was sieved twice and left to settle for 36 hours.", 3),
}


def cite(answer, sources=None, quotes=(), had=()):
    if sources is None:
        sources = [b["text"] for b in BLOCKS.values()]
    return citations.cite(answer, BLOCKS, sources, quotes, had)


def picked(answer, **kw):
    return [(i["id"], i["page"]) for i in cite(answer, **kw)["items"]]


def test_each_sentence_gets_the_passage_that_fits_it_and_where_it_ends():
    answer = "The porcelain tiles kept a glossy celadon surface. Orchard wood ash gave the deepest colour."
    got = cite(answer)["items"]
    assert [(i["id"], i["page"]) for i in got] == [("b2", 2), ("b3", 3)]
    assert [answer[:i["at"]].endswith(end) for i, end in zip(got, ["surface.", "colour."])] == [True, True]
    assert got[0]["quote"] == "The porcelain tiles kept a glossy celadon surface."
    assert got[1]["quote"] == "Ash from orchard wood gave the deepest colour."


def test_a_table_sentence_marks_its_row():
    (item,) = cite("The South kiln fired for 14 hours and cracked 11 pots.")["items"]
    assert (item["id"], item["quote"]) == ("b1", "- Kiln = South; Hours = 14; Cracked pots = 11")


def test_the_whole_passage_is_marked_when_no_sentence_stands_out():
    blocks = {"b1": block("Orchard ash colour was deep. Orchard ash colour was deep.")}
    (item,) = citations.cite("The orchard ash colour was deep.", blocks, [blocks["b1"]["text"]])["items"]
    assert item["quote"] is None


def test_the_block_holding_the_numbers_wins_over_the_one_sharing_words():
    assert picked("The north kiln sample was sieved twice and left for 36 hours after each glaze matured slowly.") == [("b3", 3)]


def test_nothing_is_cited_when_no_passage_fits_well_enough():
    r = cite("Quantum entanglement violates classical locality assumptions everywhere.")
    assert r == {"items": [], "uncited": []}


@pytest.mark.parametrize("answer", [
    "The paper does not report the glaze thickness of the porcelain tiles.",
    "The authors never tested porcelain tiles in the north kiln.",
    "That glaze thickness is not stated in the paper.",
    "No results for porcelain tiles in the south kiln are reported.",
    "The study did not explicitly measure the celadon surface."])
def test_saying_the_paper_lacks_something_gets_no_citation(answer):
    assert cite(answer)["items"] == []


def test_the_question_said_again_gets_no_citation():
    asked = "Why did the porcelain tiles keep a glossy celadon surface?"
    r = cite("You ask why the porcelain tiles keep a glossy celadon surface.", quotes=[asked])
    assert r["items"] == []


def test_only_passages_the_model_had_are_cited():
    answer = "The porcelain tiles kept a glossy celadon surface."
    assert picked(answer, sources=[BLOCKS["b3"]["text"]]) == []
    assert picked(answer, sources=[], had=["b2"]) == [("b2", 2)]          # a passage the reader quoted
    # one sentence of a block in a search result is enough to have it, and only that much of it counts
    assert picked(answer, sources=["[From the section: Glazes]\nThe porcelain tiles kept a glossy celadon surface."]) == [("b2", 2)]
    got = picked("The stoneware mugs turned matte after the second firing.",
                 sources=["The porcelain tiles kept a glossy celadon surface."])
    assert got == []


def numbers(answer, **kw):
    return [(u["numbers"], u.get("asked")) for u in cite(answer, **kw)["uncited"]]


def test_a_number_no_passage_holds_is_listed_and_its_sentence_keeps_its_passage():
    r = cite("The south kiln fired for 14 hours and cracked 77 pots.")
    assert [i["id"] for i in r["items"]] == ["b1"] and r["uncited"][0]["numbers"] == ["77"]
    assert numbers("It settled for 36 hours.") == []


def test_a_number_the_model_was_not_sent_is_listed():
    assert numbers("It settled for 36 hours.", sources=[BLOCKS["b2"]["text"]]) == [(["36"], None)]


def test_the_readers_numbers_are_marked_as_theirs():
    assert numbers("You said 250 pots.", quotes=["I fired 250 pots"]) == [(["250"], "not_in_paper")]
    assert numbers("You said 36 hours.", quotes=["36 hours?"], sources=[BLOCKS["b2"]["text"]]) == [(["36"], "in_paper")]


def test_rounded_and_worked_out_numbers_are_quiet():
    r = cite("The South kiln fired 14 hours and the North kiln 9 hours: 23 hours, a ratio of 1.56.")
    assert r["uncited"] == [] and r["items"][0]["computed"] is True
    blocks = {"b1": block("The orchard glaze covered 97.35% of each tile.")}
    r = citations.cite("The orchard glaze covered 97% of each tile.", blocks, [blocks["b1"]["text"]])
    assert r["uncited"] == [] and "computed" not in r["items"][0]


def test_list_markers_places_names_and_headings_claim_nothing():
    r = cite("## Results in 2 kilns\n\n1. See Table 7 and Section 3.1.\n2. Recall R@5 and GPT-4 are names.")
    assert r["uncited"] == []


def test_an_amount_written_out_is_the_same_amount():
    blocks = {"b1": block("The new kiln building cost $0.54 million in all.")}
    assert citations.cite("The kiln building cost 540,000 dollars.", blocks, [blocks["b1"]["text"]])["uncited"] == []


def test_a_table_takes_its_mark_after_its_last_line():
    answer = "| Kiln | Hours |\n|---|---|\n| North | 9 |\n| South | 14 |\n\nDone."
    (item,) = cite(answer)["items"]
    assert answer[:item["at"]].endswith("| South | 14 |")
    assert citations.with_pages(answer, [item]).split("\n")[3:6] == ["| South | 14 |", "", "(p. 4)"]


def test_an_answer_that_leaves_the_app_names_pages():
    answer = "Tiles stayed glossy. Ash gave colour."
    assert citations.with_pages(answer, [{"at": 20, "page": 2}, {"at": len(answer), "page": 3}]) == \
        "Tiles stayed glossy. (p. 2) Ash gave colour. (p. 3)"


def test_a_block_id_the_model_writes_by_itself_is_only_text():
    r = cite("See [b999] for more.")
    assert r == {"items": [], "uncited": []}


@pytest.mark.parametrize("answer,yes", [
    ("The paper does not report a variance. It gives the mean.", True),
    ("No. The paper does not report a variance.", True),
    ("Yes.\nThe paper does not report it.", True),
    ("It is small. The paper does not report a variance.", False),
    ("The paper does not only test one reach, it tests nine.", False),
    ("The paper reports 2.7%.", False)])
def test_only_an_opening_refusal_is_searched_again(answer, yes):
    assert citations.opens_with_refusal(answer) is yes


# ---- the turn ---------------------------------------------------------------------
def ask(text):
    return {"paper": PAPER_ID, "messages": [{"role": "user", "content": text}]}


def done(events):
    return next(e for e in events if e["type"] == "done")


def test_done_reports_a_citation_for_each_sentence_and_the_model_sees_no_ids(app, engine):
    engine.script(say("Quadrat reaches a relative error of 2.7% with 3 field days. It takes 41 days."))
    events = run_turn(app, ask("How accurate is it?"))
    system = engine.chat_requests()[0]["body"]["messages"][0]["content"]
    assert "[b" not in system and "[b" not in json.dumps(engine.chat_requests()[0]["body"].get("tools"))
    c = done(events)["citations"]
    assert c["items"][0]["page"] in (1, 2) and c["items"][0]["quote"] and c["blocks"]
    assert [u["numbers"] for u in c["uncited"]] == [["41"]]
    assert done(events)["unverified"] == ["41"]


def test_a_refusal_without_a_search_gets_one_and_a_second_try(app, engine):
    engine.script(say("That is not in the paper."), say("Quadrat reaches a relative error of 2.7%."))
    events = run_turn(app, ask("What is the relative error of Quadrat?"))
    assert engine.chat_requests()[1]["body"]["messages"][-1]["role"] == "tool"
    assert [e["name"] for e in events if e["type"] == "tool_call"] == ["search"]
    assert any(e["type"] == "tool_break" for e in events)
    assert done(events)["tool_calls"] == 1 and done(events)["citations"]["items"]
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


def test_stored_with_the_answer_and_exported_as_pages(tutor_server, engine):
    t = tutor_server
    engine.script(say("Quadrat reaches a relative error of 2.7% with 3 field days."))
    conn, r = t.request("POST", "/api/chats", {"paper_id": PAPER_ID})
    cid = json.loads(r.read())["chat"]["id"]
    conn.close()
    conn, r = t.request("POST", "/api/chat", {"chat_id": cid, "parent_id": None, "message": "Error?"})
    r.read()
    conn.close()
    meta = json.loads(t.get("/api/chats/" + cid)[1])["messages"][-1]["meta"]
    (item,) = meta["citations"]["items"]
    assert not any(w["kind"] == "unverified_numbers" for w in meta["warnings"])
    text = t.get(f"/api/chats/{cid}/export.md")[1]
    text = text.decode() if isinstance(text, bytes) else text
    assert f"field days. (p. {item['page']})" in text


# ---- what the model is sent -------------------------------------------------------
# Citations are added after the answer: everything the model is sent stays as it was before them. This is the digest of
# every request of one turn (fixed prompt, searched passages, tool definitions and results, a quoted passage), taken
# from the code without citations. A deliberate change of the prompt or of a tool's output updates it.
SENT = "e6df251f0908624a"


def test_the_model_is_sent_nothing_for_citations(app, engine):
    app.CFG["fixed_limit"] = 4000   # sections are left out, so the automatic search has something to add
    engine.script(call("get_table", number="1"), call("read_section", section="Introduction"),
                  call("search", query="results accuracy"), say("Done."))
    app.chat_turn(ask("What are the main results?"), lambda e: None,
                  [[{"type": "quote", "text": "some [b5] words", "page": 1, "block_id": "b2"}]])
    sent = [[r["body"]["messages"], r["body"].get("tools")] for r in engine.chat_requests()]
    assert len(sent) == 4
    assert hashlib.sha256(json.dumps(sent).encode()).hexdigest()[:16] == SENT


def test_the_tables_of_a_pack_count_as_the_blocks_text(app, tmp_path, monkeypatch):
    doc = {"title": "Kilns", "pages": [[0, 612, 792]] * 2, "blocks": [
        {"id": "b1", "page": 1, "type": "paragraph", "text": "We fired pots in two kilns."},
        {"id": "b2", "page": 2, "type": "table", "label": "Table 1", "text": "kiln cracked pots 1? "}]}
    make_package(tmp_path / "library", PAPER_ID, doc)
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    path = app.lib().blocks_path(PAPER_ID)
    (path.parent / "pack.json").write_text(json.dumps({
        "by": "claude", "blocks_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tables": [{"block": "b2", "text": "- kiln = updraught; cracked pots = 17"}]}))
    app.lib().mark_pack(PAPER_ID, "v1")
    got = app.cite_answer(PAPER_ID, "The updraught kiln had 17 cracked pots.", [app.build_fixed(PAPER_ID)[0]], [], ())
    assert [i["id"] for i in got["items"]] == ["b2"] and got["uncited"] == []


@pytest.mark.parametrize("verb", ["explicitly analyze", "examine", "quantify"])
def test_saying_the_paper_did_not_look_into_something_is_not_cited(verb):
    assert citations._LACKS.search(f"The paper does not {verb} how results change with the number of kilns.")
