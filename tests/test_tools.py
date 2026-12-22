"""search, read_section, get_table, and how chat_turn runs tool calls."""
import json
import re

import pytest

from conftest import PAPER_ID, ask, ev, run_turn
from fake_engine import Turn, call, calls, say


# ---- search -----------------------------------------------------------------
def test_search_finds_the_section_that_says_it(app):
    out = app.tool_search({"query": "Snorkel count Transect walk"}, PAPER_ID)
    assert out.startswith("[paper 2608.26762 | 2 Related Work |")
    out = app.tool_search({"query": "flood year Reach C"}, PAPER_ID)
    assert "Appendix B Extra results" in out.split("\n")[0]


def test_search_returns_exactly_min_four_and_matches(app):
    many = app.tool_search({"query": "Quadrat"}, PAPER_ID)   # far more than four chunks mention it
    heads = re.findall(r"^\[(?:paper|notes)[^\]]*\]$", many, re.M)
    assert len(heads) == 4 and all("score" in h for h in heads)
    assert len(re.findall(r"^\[(?:paper|notes)", app.tool_search({"query": "Snorkel"}, PAPER_ID), re.M)) == 1
    assert len(re.findall(r"^\[(?:paper|notes)", app.tool_search({"query": "Snorkel flood"}, PAPER_ID), re.M)) == 2


def test_search_scopes(app):
    assert "No matches" in app.tool_search({"query": "Snorkel", "scope": "notes"}, PAPER_ID)   # the notes never mention it
    assert "[notes main/qa.md" in app.tool_search({"query": "proportional size", "scope": "notes"}, PAPER_ID)
    assert "[paper " in app.tool_search({"query": "Snorkel", "scope": "papers"}, PAPER_ID)
    assert "unknown scope" in app.tool_search({"query": "Snorkel", "scope": "everything"}, PAPER_ID)


def test_search_edge_cases(app):
    assert app.tool_search({"query": "   "}, PAPER_ID) == "search needs a query."
    assert "No matches" in app.tool_search({"query": "zzyzx"}, PAPER_ID)


# ---- read_section -----------------------------------------------------------
@pytest.mark.parametrize("ask_for, title", [
    ("3", "3 Method"), ("3.1", "3.1 Plot layout"), ("3.2", "3.2 Estimator"), ("6", "6 Conclusion"),
    ("A.1", "A.1 Variance bound"), ("Appendix A", "Appendix A Proof of the estimator"),
    ("estimator", "3.2 Estimator"), ("results", "5 Results"), ("5 Results", "5 Results"),
])
def test_read_section_resolves(app, ask_for, title):
    out = app.tool_read_section({"section": ask_for}, PAPER_ID)
    assert out.splitlines()[0].startswith(f"[2608.26762 | {title}")


def test_read_section_flags_appendix_and_lists_other_matches(app):
    out = app.tool_read_section({"section": "estimator"}, PAPER_ID)
    assert "Other sections that also matched: Appendix A Proof of the estimator" in out
    assert "| appendix]" in app.tool_read_section({"section": "A.1"}, PAPER_ID).splitlines()[0]


def test_read_section_lists_titles_when_empty(app):
    out = app.tool_read_section({"section": ""}, PAPER_ID)
    assert "- Abstract" in out and "- Appendix A Proof of the estimator (appendix)" in out


def test_read_section_errors_are_text(app):
    assert "No section matching 'zzz'" in app.tool_read_section({"section": "zzz"}, PAPER_ID)
    assert "unknown paper" in app.tool_read_section({"section": "3", "paper": "9999.99999"}, PAPER_ID)


def test_read_section_resolves_a_bare_appendix_letter(app):
    assert app.tool_read_section({"section": "B"}, PAPER_ID).splitlines()[0].startswith(
        "[2608.26762 | Appendix B Extra results")


def test_read_section_pagination_loses_nothing(big_app, engine):
    big_app.CFG["tool_cap"] = 600
    paper = big_app.load_paper("2608.26762")
    section = next(s for s in paper["sections"] if s["title"] == "Appendix C Long digression")
    first = big_app.tool_read_section({"section": "Appendix C"}, PAPER_ID)
    total = int(re.search(r"\[Part 1 of (\d+)\.", first).group(1))
    assert total > 2 and "Next: read_section(section='Appendix C Long digression'), part=2." in first
    seen = []
    for part in range(1, total + 1):
        out = big_app.tool_read_section({"section": "Appendix C", "part": part}, PAPER_ID)
        assert engine.count(out) <= 600
        lines = out.splitlines()
        assert lines[0] == "[2608.26762 | Appendix C Long digression | appendix]"
        last = out
        seen += lines[1:-1]   # drop the head repeated on every part and the "[Part n of m]" footer
    # A long line is cut on word boundaries, so compare words rather than lines: none lost, none repeated.
    assert " ".join(seen).split() == section["text"].split()
    assert "no part" in big_app.tool_read_section({"section": "Appendix C", "part": total + 1}, PAPER_ID)
    assert "This is the last part." in last


# ---- get_table --------------------------------------------------------------
def test_get_table_by_number_in_any_spelling(app):
    for n in ("1", "Table 1", "table 1", "Table 1:", " 1 "):
        out = app.tool_get_table({"number": n}, PAPER_ID)
        assert out.startswith("[2608.26762 | 5 Results]\nTable 1: Relative error and effort on Creek-9")
        assert out.count("\n- ") == 3   # every row, nothing from Table 2
        assert "Method = Quadrat; Error (%) = 2.7" in out   # the fixture's table has a single header row


def test_get_table_appendix_number_and_group_label(app):
    out = app.tool_get_table({"number": "B.1"}, PAPER_ID)
    assert out.startswith("[2608.26762 | Appendix B Extra results]\nTable B.1: Per-reach")
    assert "- [Flood year] Reach = Reach C; Error (%) = 3.8" in out


def test_get_table_row_filter_on_a_table_that_fits_returns_the_whole_table(app):
    # The wanted value may sit in a row that does not repeat the name, so a small table is never cut down.
    out = app.tool_get_table({"number": "1", "rows": "transect"}, PAPER_ID)
    for method in ("Full census", "Transect walk", "Quadrat"):
        assert f"Method = {method};" in out
    assert "Table 1:" in out and "whole table is shown" in out and "'transect' was not applied" in out
    out = app.tool_get_table({"number": "1", "rows": "zzz"}, PAPER_ID)   # no match, still the whole table
    assert "Method = Quadrat;" in out and "whole table is shown" in out


def test_get_table_row_filter_on_a_big_table_adds_the_rows_that_continue_the_match(big_app, engine):
    big_app.CFG["tool_cap"] = 500
    out = big_app.tool_get_table({"number": "8", "rows": "m07"}, PAPER_ID)
    assert engine.count(out) <= 500
    assert out.splitlines()[1].startswith("Table 8: Scores")
    assert re.findall(r"^- .*$", out, re.M) == ["- Model = M07; Setting = base; Score = 7.1",
                                                  "- Setting = tuned; Score = 7.2", "- Setting = full; Score = 7.3"]
    assert "117 other row(s) of 120 left out" in out
    # A match in a continuation row brings the row that names its entry, once, and its own followers.
    two = big_app.tool_get_table({"number": "8", "rows": "score = 3.2"}, PAPER_ID)
    assert re.findall(r"^- .*$", two, re.M) == ["- Model = M03; Setting = base; Score = 3.1",
                                                  "- Setting = tuned; Score = 3.2", "- Setting = full; Score = 3.3"]
    # Matches in two rows of one entry still bring its head once.
    twice = big_app.tool_get_table({"number": "8", "rows": "score = 3."}, PAPER_ID)
    assert re.findall(r"^- .*$", twice, re.M).count("- Model = M03; Setting = base; Score = 3.1") == 1
    # Two entries that both match come back in table order, each once.
    big_app.CFG["tool_cap"] = 1200   # room for all thirty rows, still less than the table
    both = big_app.tool_get_table({"number": "8", "rows": "m1"}, PAPER_ID)   # M10..M19
    assert len(re.findall(r"^- ", both, re.M)) == 30 and both.index("M10") < both.index("M19")
    assert "No row contains 'zzz'" in big_app.tool_get_table({"number": "8", "rows": "zzz"}, PAPER_ID)


def test_get_table_row_filter_when_the_first_column_has_no_heading_stays_on_the_matching_entry(big_app, engine):
    # pdfparse writes such a cell as a bare value, so a row's text before its first ' = ' must not be read as a key.
    big_app.CFG["tool_cap"] = 500
    out = big_app.tool_get_table({"number": "9", "rows": "m07"}, PAPER_ID)
    assert re.findall(r"^- .*$", out, re.M) == ["- M07; Setting = base; Score = 7.1", "- Setting = tuned; Score = 7.2"]
    assert "78 other row(s) of 80 left out" in out
    # A match in the continuation row finds the bare head above it.
    out = big_app.tool_get_table({"number": "9", "rows": "score = 12.2"}, PAPER_ID)
    assert re.findall(r"^- .*$", out, re.M) == ["- M12; Setting = base; Score = 12.1", "- Setting = tuned; Score = 12.2"]


def test_matching_rows_reads_a_bare_first_value_as_an_entry_head(app):
    rows = ["- [Group A] Method X; 4.1; Set P = 7.7", "- Set Q = 1.0; Set P = 2.0",
            "- [Group A] Method Y; 4.2; Set P = 7.8", "- Set Q = 1.1; Set P = 2.1"]
    assert app.matching_rows(rows, "method y") == rows[2:]
    assert app.matching_rows(rows, "7.7") == rows[:2]


def test_get_table_does_not_confuse_1_with_10(app):
    # Table 1 and Table 10 must not share a prefix match; only Table 1 exists here.
    assert "not found" in app.tool_get_table({"number": "10"}, PAPER_ID)
    assert "not found" in app.tool_get_table({"number": "3"}, PAPER_ID)
    assert "needs a table number" in app.tool_get_table({"number": "Table"}, PAPER_ID)


def test_get_table_pagination_repeats_caption_and_loses_no_row(big_app, engine):
    big_app.CFG["tool_cap"] = 500
    first = big_app.tool_get_table({"number": "7"}, PAPER_ID)
    total = int(re.search(r"\[Part 1 of (\d+)\.", first).group(1))
    assert total > 3
    rows = []
    for part in range(1, total + 1):
        out = big_app.tool_get_table({"number": "7", "part": part}, PAPER_ID)
        assert out.splitlines()[1].startswith("Table 7: Per-station errors")   # caption on every part
        assert "Note: errors are means of five seeds." in out                  # and the footnote
        assert engine.count(out) <= 500
        rows += re.findall(r"^- Station = (S\d+);", out, re.M)
    assert rows == [f"S{i:03d}" for i in range(250)]


def test_part_below_one_is_part_one(big_app):
    big_app.CFG["tool_cap"] = 600
    first = big_app.tool_read_section({"section": "Appendix C"}, PAPER_ID)
    for bad_part in (0, -3, "abc", None):
        assert big_app.tool_read_section({"section": "Appendix C", "part": bad_part}, PAPER_ID) == first
        assert big_app.tool_get_table({"number": "7", "part": bad_part}, PAPER_ID) == big_app.tool_get_table({"number": "7"}, PAPER_ID)


def test_unknown_tool_and_tool_exceptions_reach_the_model_as_text(app):
    assert "unknown tool 'rm'" in app.run_tool("rm", {}, PAPER_ID)
    assert app.run_tool("read_section", {"section": "3", "part": "x"}, PAPER_ID).startswith("[")   # bad part falls back to 1
    assert app.run_tool("search", {"query": ["not", "a", "string"]}, PAPER_ID)                     # no crash


# ---- chat_turn tool loop ----------------------------------------------------
def test_structured_tool_call_round_trip(app, engine):
    engine.script(call("get_table", number="1"), say("Quadrat has 2.7% error."))
    events = run_turn(app, ask("What is the error in Table 1?"))
    tool = ev(events, "tool_call")[0]
    assert tool["name"] == "get_table" and tool["args"] == {"number": "1"} and "Table 1:" in tool["result"]
    assert [e["type"] for e in events if e["type"] in ("tool_break", "tool_call", "done")] == ["tool_break", "tool_call", "done"]
    first, second = (r["body"] for r in engine.chat_requests())
    assert first["stream"] is True and [t["function"]["name"] for t in first["tools"]] == ["search", "read_section", "get_table"]
    assert first["stream_options"] == {"include_usage": True}
    follow = second["messages"][-2:]
    assert follow[0]["role"] == "assistant" and follow[0]["tool_calls"][0]["id"] == "call_f0"
    assert json.loads(follow[0]["tool_calls"][0]["function"]["arguments"]) == {"number": "1"}   # split deltas reassembled
    assert follow[1] == {"role": "tool", "tool_call_id": "call_f0", "content": tool["result"]}
    assert "".join(e["text"] for e in ev(events, "token")) == "Quadrat has 2.7% error."
    assert ev(events, "done")[0]["tool_calls"] == 1


def test_parallel_structured_calls_run_in_order_and_each_gets_its_result(app, engine):
    engine.script(calls(("get_table", {"number": "1"}), ("get_table", {"number": "2"}), ("read_section", {"section": "3.2"})),
                  say("ok"))
    events = run_turn(app, ask("compare"))
    assert [(t["n"], t["name"]) for t in ev(events, "tool_call")] == [(1, "get_table"), (2, "get_table"), (3, "read_section")]
    follow = engine.chat_requests()[1]["body"]["messages"]
    assert [m["tool_call_id"] for m in follow if m["role"] == "tool"] == ["call_f0", "call_f1", "call_f2"]
    assert len(follow[-4]["tool_calls"]) == 3


def test_tool_call_limit_per_question(app, engine):
    six = calls(*[("search", {"query": f"mussel {i}"}) for i in range(6)])
    engine.script(six, say("done"))
    events = run_turn(app, ask("search a lot"))
    results = [t["result"] for t in ev(events, "tool_call")]
    assert len(results) == 6 and ev(events, "done")[0]["tool_calls"] == 4
    assert all(r.startswith("NOT RUN") for r in results[4:]) and not any(r.startswith("NOT RUN") for r in results[:4])


def test_an_identical_repeated_call_is_not_run_again_and_the_turn_still_answers(app, engine, monkeypatch):
    ran = []
    real = app.run_tool
    monkeypatch.setattr(app, "run_tool", lambda name, args, pid, mode: ran.append((name, args)) or real(name, args, pid, mode))
    engine.script(call("get_table", number="1"),
                  # the same call, spelled differently: another case, extra spacing, an empty option
                  call("get_table", number=" 1 ", rows=""),
                  call("search", query="Snorkel  COUNT"), call("search", query="snorkel count"),
                  say("Quadrat has 2.7% error [Table 1]."))
    events = run_turn(app, ask("What is the error?"))
    results = [t["result"] for t in ev(events, "tool_call")]
    assert len(results) == 4 and len(ran) == 2   # two calls ran, two repeats did not
    assert results[1] == results[3] == app.REPEATED and "already made" in results[1] and "different arguments" in results[1]
    assert results[0].startswith("[2608.26762") and "Snorkel" in results[2]
    done = ev(events, "done")[0]
    assert done["tool_calls"] == 4 and ev(events, "token")   # repeats count toward the cap; the answer still came
    assert "".join(t["text"] for t in ev(events, "token")).endswith("[Table 1].")
    follow = engine.chat_requests()[-1]["body"]["messages"]
    assert [m["content"] for m in follow if m["role"] == "tool"][-1] == app.REPEATED


def test_a_call_rejected_for_its_arguments_is_not_a_made_call_and_a_scope_keeps_its_case(app, engine):
    # 'Notes' is not a scope, so the first call looked nothing up; the corrected one must run, not be called a repeat.
    engine.script(call("search", query="quadrat", scope="Notes"), call("search", query="quadrat", scope="notes"),
                  call("get_table", number=""), call("get_table", number="  "), say("ok"))
    results = [t["result"] for t in ev(run_turn(app, ask("look")), "tool_call")]
    assert results[0].startswith("unknown scope 'Notes'")
    assert results[1] != app.REPEATED and not results[1].startswith("unknown scope")
    assert results[2] == results[3] == "get_table needs a table number."   # rejected twice, never "already made"


def test_only_the_case_of_free_text_arguments_is_ignored_for_a_repeat(app):
    assert app.call_key("search", {"query": "Snorkel  COUNT"}) == app.call_key("search", {"query": "snorkel count"})
    assert app.call_key("search", {"query": "a", "scope": "Notes"}) != app.call_key("search", {"query": "a", "scope": "notes"})
    assert app.call_key("read_section", {"paper": "AbC"}) != app.call_key("read_section", {"paper": "abc"})


def test_a_different_argument_is_a_new_call(app, engine):
    engine.script(call("get_table", number="1"), call("get_table", number="2"), call("search", query="a", scope="notes"),
                  call("search", query="a", scope="papers"), say("ok"))
    results = [t["result"] for t in ev(run_turn(app, ask("compare")), "tool_call")]
    assert app.REPEATED not in results and len(results) == 4


def test_repeats_use_up_the_cap_and_the_turn_ends_with_an_answer(app, engine):
    # Six identical calls in a row, the model never stopping: the cap closes the tools and the loop ends.
    engine.script(*[call("get_table", number="1") for _ in range(6)])
    events = run_turn(app, ask("again and again"))
    done = ev(events, "done")
    assert done and not ev(events, "error") and done[0]["cap_hit"] is True
    assert [t["result"] for t in ev(events, "tool_call")][1:4] == [app.REPEATED] * 3
    assert len(engine.chat_requests()) == 5 and ev(events, "replace")[-1]["text"] == app.NO_ANSWER


def test_after_the_limit_the_last_request_keeps_the_tools_and_may_call_none(app, engine):
    four = calls(*[("search", {"query": f"mussel {i}"}) for i in range(4)])
    engine.script(four, say("done"))
    events = run_turn(app, ask("search a lot"))
    first, last = [r["body"] for r in engine.chat_requests()]
    assert last["tool_choice"] == "none" and last["tools"] == first["tools"]   # the cached prefix still matches
    assert last["messages"][-1] == {"role": "user", "content": app.LAST_ASK}
    assert last["messages"][:len(first["messages"])] == first["messages"]
    assert not ev(events, "replace") and ev(events, "done")[0]["cap_hit"] is False


def test_a_turn_that_stays_under_the_limit_is_sent_as_before(app, engine):
    engine.script(call("search", query="mussel"), say("done"))
    run_turn(app, ask("search once"))
    for r in engine.chat_requests():
        assert "tool_choice" not in r["body"]
        assert all(m.get("content") != app.LAST_ASK for m in r["body"]["messages"])


@pytest.mark.parametrize("reply, shown", [
    (say(""), "NO_ANSWER"),
    (say("<tool_call>\n<function=search>\n<parameter=query>\nmore\n</parameter>\n</function>\n</tool_call>"), "NO_ANSWER"),
    (say("The mussels were counted twice. <tool_call>{\"name\": \"search\"}</tool_call>"), "The mussels were counted twice."),
    (say("The mussels were counted twice.\n<function=search>\n</function>\n</tool_call>"), "The mussels were counted twice."),
    (call("search", query="yet more"), "NO_ANSWER"),
])
def test_the_last_request_never_leaves_the_reader_without_words(app, engine, reply, shown):
    four = calls(*[("search", {"query": f"mussel {i}"}) for i in range(4)])
    engine.script(four, reply)
    events = run_turn(app, ask("search a lot"))
    assert ev(events, "replace")[-1]["text"] == (app.NO_ANSWER if shown == "NO_ANSWER" else shown)
    assert len(ev(events, "tool_call")) == 4 and len(engine.chat_requests()) == 2
    assert ev(events, "done")


def test_silence_after_a_repeated_call_gets_one_last_request(app, engine):
    engine.script(call("get_table", number="1"), call("get_table", number="1"), say(""), say("It is 2.7."))
    events = run_turn(app, ask("error in table 1?"))
    assert engine.chat_requests()[-1]["body"]["tool_choice"] == "none"
    assert "".join(t["text"] for t in ev(events, "token")) == "It is 2.7."


def test_empty_tool_arguments_reach_the_model_as_text(app, engine):
    engine.script(call("search"), say("ok"))
    events = run_turn(app, ask("x"))
    assert ev(events, "tool_call")[0]["result"] == "search needs a query."


@pytest.mark.parametrize("text_call", [
    '<tool_call>{"name": "get_table", "arguments": {"number": "1"}}</tool_call>',
    "<tool_call>\n<function=get_table>\n<parameter=number>\n1\n</parameter>\n</function>\n</tool_call>",
    '<tool_call>{"name": "get_table", "arguments": {"number": "1"}}',   # never closed
])
def test_text_form_tool_call_is_run_and_hidden(app, engine, text_call):
    engine.script(say("Let me check. " + text_call), say("It is 2.7."))
    events = run_turn(app, ask("error in table 1?"))
    tool = ev(events, "tool_call")[0]
    assert tool["name"] == "get_table" and tool["args"] == {"number": "1"}
    assert ev(events, "done")[0]["tool_calls"] == 1
    assistant = engine.chat_requests()[1]["body"]["messages"][-2]
    assert "<tool_call>" not in assistant["content"] and assistant["content"] == "Let me check."


def test_several_text_form_calls_in_one_reply(app, engine):
    two = ('<tool_call>{"name": "get_table", "arguments": {"number": "1"}}</tool_call>'
           '<tool_call>{"name": "get_table", "arguments": {"number": "2"}}</tool_call>')
    engine.script(say(two), say("ok"))
    assert [t["args"] for t in ev(run_turn(app, ask("both")), "tool_call")] == [{"number": "1"}, {"number": "2"}]


def test_garbled_text_tool_call_is_hidden_with_a_notice(app, engine):
    engine.script(say("<tool_call>{not json at all</tool_call>"))
    events = run_turn(app, ask("x"))
    replaced = ev(events, "replace")
    assert replaced and "wrote a tool call as text" in replaced[0]["text"]
    assert not ev(events, "tool_call") and ev(events, "done")


def test_text_tool_call_after_the_limit_is_not_run(app, engine):
    four = calls(*[("search", {"query": f"mussel {i}"}) for i in range(4)])
    engine.script(four, say('<tool_call>{"name": "search", "arguments": {"query": "more"}}</tool_call>'))
    events = run_turn(app, ask("x"))
    assert len(ev(events, "tool_call")) == 4
    assert ev(events, "replace")[0]["text"] == app.NO_ANSWER
    assert ev(events, "done")[0]["cap_hit"] is True      # the limit stopped the model, as with a refused structured call


def test_a_garbled_text_tool_call_below_the_limit_is_not_a_cap_hit(app, engine):
    engine.script(say("<tool_call>{not json at all</tool_call>"))
    assert ev(run_turn(app, ask("x")), "done")[0]["cap_hit"] is False


def test_arguments_that_are_not_a_json_object(app, engine):
    # The fake serializes whatever it is given, so a bare string arrives as the JSON string "{broken".
    engine.script(Turn(tool_calls=[("search", "{broken")]), say("ok"))
    events = run_turn(app, ask("x"))
    assert "not valid JSON" in ev(events, "tool_call")[0]["result"]
    assert ev(events, "done")


# ---- per-request sampling and the totals on done ----------------------------
def test_temperature_and_seed_reach_every_engine_call_of_a_tool_turn(app, engine):
    engine.script(call("get_table", number="1"), say("Quadrat has 2.7% error."))
    events = run_turn(app, {**ask("What is the error in Table 1?"), "temperature": 0, "seed": 7})
    assert ev(events, "done")
    reqs = [r["body"] for r in engine.chat_requests()]
    assert len(reqs) == 2 and all(b["temperature"] == 0 and b["seed"] == 7 for b in reqs)


def test_absent_sampling_fields_leave_the_engine_request_as_before(app, engine):
    engine.script(say("ok"))
    run_turn(app, ask("x"))
    body = engine.chat_requests()[0]["body"]
    assert body["temperature"] == 0.2 and "seed" not in body
    assert set(body) == {"messages", "stream", "temperature", "max_tokens", "stream_options", "tools", "id_slot"}
    engine.reset()
    engine.script(say("ok"))
    run_turn(app, {**ask("x"), "temperature": None, "seed": None})   # null counts as absent
    assert engine.chat_requests()[0]["body"] == body


@pytest.mark.parametrize("extra, field", [
    ({"temperature": "hot"}, "temperature"), ({"temperature": -0.1}, "temperature"),
    ({"temperature": 2.5}, "temperature"), ({"temperature": True}, "temperature"),
    ({"temperature": float("nan")}, "temperature"), ({"temperature": [0.5]}, "temperature"),
    ({"seed": 1.5}, "seed"), ({"seed": "7"}, "seed"), ({"seed": True}, "seed"),
    ({"seed": -1}, "seed"), ({"seed": 2 ** 32}, "seed"),   # llama.cpp reads a negative seed as random
])
def test_bad_sampling_values_end_the_turn_with_an_error_naming_the_field(app, engine, extra, field):
    events = run_turn(app, {**ask("x"), **extra})
    assert events[-1]["type"] == "error" and field in events[-1]["message"]
    assert not ev(events, "done") and engine.chat_requests() == []


def test_edge_values_are_accepted(app, engine):
    engine.script(say("a"), say("b"), say("c"))
    for extra in ({"temperature": 0}, {"temperature": 2.0, "seed": 0}, {"seed": 2 ** 32 - 1}):
        assert ev(run_turn(app, {**ask("x"), **extra}), "done")


def test_done_sums_usage_over_every_engine_call_of_the_turn(app, engine):
    engine.script(Turn(tool_calls=[("get_table", {"number": "1"})], usage={"prompt_tokens": 1000, "completion_tokens": 30}),
                  Turn(text="Answer.", usage={"prompt_tokens": 1200, "completion_tokens": 50}))
    done = ev(run_turn(app, ask("x")), "done")[0]
    assert (done["prompt_tokens"], done["completion_tokens"]) == (1200, 50)   # still the last call
    assert (done["prompt_tokens_total"], done["completion_tokens_total"]) == (2200, 80)
    assert done["engine_calls"] == 2 and done["cap_hit"] is False
    assert done["gen_seconds"] > 0


def test_gen_seconds_covers_the_time_inside_engine_calls(app, engine):
    engine.script(Turn(text="one two three", first_delay=0.3))
    done = ev(run_turn(app, ask("x")), "done")[0]
    assert 0.3 <= done["gen_seconds"] < 5 and done["engine_calls"] == 1


def test_cap_hit_only_when_a_call_was_refused(app, engine):
    six = calls(*[("search", {"query": f"mussel {i}"}) for i in range(6)])
    engine.script(six, say("done"))
    assert ev(run_turn(app, ask("search a lot")), "done")[0]["cap_hit"] is True
    engine.reset()
    four = calls(*[("search", {"query": f"mussel {i}"}) for i in range(4)])
    engine.script(four, say("done"))
    assert ev(run_turn(app, ask("search exactly the limit")), "done")[0]["cap_hit"] is False


@pytest.fixture
def lettered(app, monkeypatch):
    paper = {"id": PAPER_ID, "title": "T", "sections": [
        {"title": t, "text": f"text of {t}", "appendix": a, "sid": sid} for t, a, sid in
        [("Preamble", False, None), ("1 Frost on the fields", False, "s1"), ("A Study of Kilns", False, "s2"),
         ("A Extra proofs", True, "s3"), ("A.1 One more proof", True, "s4"), ("S2 Extra results", True, "s5")]]}
    monkeypatch.setattr(app, "load_paper", lambda pid: paper)
    monkeypatch.setattr(app, "resolve_paper", lambda asked, default: default)
    return paper


@pytest.mark.parametrize("asked", ["A", "a.", "Appendix A"])
def test_a_bare_appendix_letter_is_that_appendix(app, lettered, asked):
    assert app.tool_read_section({"section": asked}, PAPER_ID).startswith(f"[{PAPER_ID} | A Extra proofs | appendix]")


def test_a_letter_that_no_appendix_has_gives_the_list_not_the_first_title_containing_it(app, lettered):
    out = app.tool_read_section({"section": "F"}, PAPER_ID)
    assert out.startswith("No section matching 'F'") and "- 1 Frost on the fields" in out and "text of" not in out
