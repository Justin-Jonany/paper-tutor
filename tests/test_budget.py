"""Prompt budget: what tutor.chat_turn sends to the engine, measured with the fake engine's tokenizer."""
import pytest

from conftest import PAPER_ID, ask, ev, run_turn
from fake_engine import Turn, call, calls, say

FILLER = "alpha beta gamma delta " * 150   # about 600 tokens


def pairs(n, size=FILLER):
    out = []
    for i in range(n):
        out.append({"role": "user", "content": f"TURNQ{i} {size}"})
        out.append({"role": "assistant", "content": f"TURNA{i} {size}"})
    return out


def sent_messages(engine, n=0):
    return engine.chat_requests()[n]["body"]["messages"]


def set_cfg(app, engine, **kw):
    app.CFG.update(kw)
    if "ctx" in kw:
        engine.n_ctx = kw["ctx"]


def full_fixed_tokens(app):
    app.CFG["fixed_limit"] = 10**9
    return app.build_fixed(PAPER_ID)[3]


def test_fixed_prompt_never_above_its_limit(app, engine):
    total = full_fixed_tokens(app)
    for frac in (0.95, 0.8, 0.6, 0.45):
        limit = int(total * frac)
        app.CFG["fixed_limit"] = limit
        text, items, dropped, measured = app.build_fixed(PAPER_ID)
        assert measured <= limit
        assert engine.count(text) == measured   # what is reported is what the engine would count
        assert dropped, f"limit {limit} of {total} should have dropped something"


def test_nothing_dropped_when_it_fits(app):
    total = full_fixed_tokens(app)
    app.CFG["fixed_limit"] = total
    _, items, dropped, measured = app.build_fixed(PAPER_ID)
    assert dropped == [] and measured <= total
    assert not any(i["status"] == "dropped" for i in items)


def test_drops_are_visible_to_the_page_and_to_the_model(app, engine):
    total = full_fixed_tokens(app)
    set_cfg(app, engine, context="whole", fixed_limit=int(total * 0.8), ctx=12000, max_gen=100)
    events = run_turn(app, ask("What is Quadrat?"))
    context = ev(events, "context")[0]
    assert context["dropped"], "the panel needs a list of what was dropped"
    names = [d["name"].replace("paper: ", "") for d in context["dropped"]]
    appendix = {x["title"] for x in app.load_paper(PAPER_ID)["sections"] if x["appendix"]}
    main_names = [n for n in names if n not in appendix]
    assert names[:len(names) - len(main_names)] == [n for n in names if n in appendix]   # the appendix goes before any main text
    assert main_names[0] == "2 Related Work"       # then DROP_ORDER: related work goes first
    assert {i["name"] for i in context["items"] if i["status"] == "dropped"} >= {f"paper: {n}" for n in names}
    system = sent_messages(engine)[0]["content"]
    assert "=== LOADING NOTICE ===" in system
    for n in names:
        assert n in system.split("=== LOADING NOTICE ===")[1]   # the model is told, by name, what is missing
        assert f"## {n}\n" not in system                        # and the text really is gone
    assert engine.count(system) <= context["fixed_limit"]


def test_a_prompt_that_measures_over_the_limit_after_the_first_drops_goes_on_in_the_same_order(app):
    # The loading notice is not part of the per-section sum the first pass uses, so a limit that the main text just
    # fits is still exceeded once the appendix is gone; what goes next must be what the order says, not the end.
    total = full_fixed_tokens(app)
    appendix = {x["title"] for x in app.load_paper(PAPER_ID)["sections"] if x["appendix"]}
    for limit in range(total - 1, 0, -1):   # the largest limit at which that second pass reaches the main text
        app.CFG["fixed_limit"] = limit
        dropped = app.build_fixed(PAPER_ID)[2]
        second = [d["name"].replace("paper: ", "") for d in dropped if d["reason"].startswith("whole prompt measured")]
        if any(n not in appendix for n in second):
            break
    assert appendix <= {d["name"].replace("paper: ", "") for d in dropped}   # the appendix goes before any main text
    assert [n for n in second if n not in appendix][0] == "2 Related Work", dropped   # not "Acknowledgments", the end


def test_last_resort_keeps_the_method_after_the_sections_around_it(app):
    # Once the DROP_ORDER sections are gone, a section that is not a method or results section
    # (3.1, 3.2 here) is dropped before the method is.
    total = full_fixed_tokens(app)
    between = {"3.1 Plot layout", "3.2 Estimator"}
    kept_alone = False
    for limit in range(total, 0, -1):
        app.CFG["fixed_limit"] = limit
        try:
            names = {d["name"].replace("paper: ", "") for d in app.build_fixed(PAPER_ID)[2]}
        except app.EngineError:
            break
        if "3 Method" in names:
            assert between <= names, f"the method was dropped at limit {limit} while {between - names} were kept"
        elif between <= names:
            kept_alone = True
    assert kept_alone, "no limit dropped the sections around the method while keeping it"


def test_missing_notes_are_reported_not_fatal(app, engine):
    set_cfg(app, engine, ctx=12000, max_gen=100)
    events = run_turn(app, ask("hi"))
    items = {i["name"]: i["status"] for i in ev(events, "context")[0]["items"]}
    assert items["profile.md"] == "missing"            # listed in the test notes but not in the fixtures
    assert items["main/map.md"] == "loaded" and items["main/absent.md"] == "missing"
    assert items["main/qa.md"] == "search-only"
    assert "profile.md" in sent_messages(engine)[0]["content"].split("=== LOADING NOTICE ===")[1]
    assert ev(events, "done")


def test_impossible_fixed_limit_is_a_clear_error(app, engine):
    set_cfg(app, engine, context="whole", fixed_limit=20, ctx=12000, max_gen=100)
    events = run_turn(app, ask("hi"))
    assert ev(events, "error") and "fixed prompt is" in ev(events, "error")[0]["message"]
    assert engine.chat_requests() == []   # nothing was sent to the model


@pytest.mark.parametrize("ctx", [7000, 9000, 20000])
def test_whole_request_never_above_context(app, engine, ctx):
    set_cfg(app, engine, ctx=ctx, max_gen=100)
    events = run_turn(app, ask("Final question?", pairs(12)))
    assert ev(events, "done"), events
    body = engine.chat_requests()[0]["body"]
    assert engine.prompt_tokens(body) + app.CFG["max_gen"] <= ctx
    assert engine.overflows == 0


def test_oldest_turns_drop_whole_and_are_reported(app, engine):
    set_cfg(app, engine, ctx=9000, max_gen=100)
    events = run_turn(app, ask("Final question?", pairs(8)))
    context = ev(events, "context")[0]
    gone = context["dropped_turns"]   # one entry per whole question-and-answer turn
    assert gone and all(g["role"] == "user" for g in gone)
    assert gone[0]["preview"].startswith("TURNQ0")
    msgs = sent_messages(engine)[1:]   # after the system message
    texts = " ".join(m["content"] for m in msgs)
    for i in range(len(gone)):
        assert f"TURNQ{i} " not in texts and f"TURNA{i} " not in texts   # the answer goes with its question
    assert msgs[0]["role"] == "user" and msgs[0]["content"].startswith(f"TURNQ{len(gone)} ")   # oldest survivor is next in line
    assert msgs[-1]["content"] == "Final question?"
    assert [m["role"] for m in msgs] == ["user", "assistant"] * ((len(msgs) - 1) // 2) + ["user"]
    assert context["kept_messages"] == len(msgs)


def test_nothing_dropped_when_history_fits(app, engine):
    set_cfg(app, engine, ctx=40000, max_gen=100)
    events = run_turn(app, ask("Final question?", pairs(3)))
    assert ev(events, "context")[0]["dropped_turns"] == []
    assert len(sent_messages(engine)) == 1 + 6 + 1


def test_question_too_big_is_a_clear_error(app, engine):
    set_cfg(app, engine, ctx=9000, max_gen=100)
    events = run_turn(app, ask("word " * 9000))
    assert "does not fit" in ev(events, "error")[0]["message"]
    assert engine.chat_requests() == []


def test_engine_with_smaller_context_wins_over_the_flag(app, engine):
    set_cfg(app, engine, ctx=40000, max_gen=100)
    engine.n_ctx = 9000   # llama-server started with a smaller -c than the page was told
    events = run_turn(app, ask("Final question?", pairs(10)))
    assert ev(events, "context")[0]["ctx"] == 9000
    assert engine.prompt_tokens(engine.chat_requests()[0]["body"]) + 100 <= 9000


def test_one_tool_result_is_capped(big_app, engine):
    set_cfg(big_app, engine, ctx=20000, max_gen=100, tool_cap=400)
    engine.script(call("read_section", section="Appendix C"), say("done"))
    events = run_turn(big_app, ask("Read appendix C"))
    tool = ev(events, "tool_call")[0]
    assert tool["tokens"] <= 400 and engine.count(tool["result"]) <= 400
    assert "[Part 1 of" in tool["result"]   # a long section comes in parts; the model is told how to get the next


def test_capped_cuts_and_says_so(app, engine):
    set_cfg(app, engine, tool_cap=300)
    text, tokens, cut = app.capped("mussel count " * 2000)
    assert cut and tokens <= 300 and engine.count(text) == tokens
    assert "OUTPUT CUT" in text
    assert app.capped("short")[2] is False


def test_one_tool_result_never_overflows_a_full_context(big_app, engine):
    # History fills the budget, so the room left for the result is the 2500 reserved for it.
    ctx = 12000
    set_cfg(big_app, engine, ctx=ctx, max_gen=100)
    engine.script(call("read_section", section="Appendix C"), say("done"))
    events = run_turn(big_app, ask("Read appendix C", pairs(8)))
    assert ev(events, "tool_call")[0]["tokens"] > 1000, "the test needs a big result"
    assert ev(events, "done") and not ev(events, "error")
    for r in engine.chat_requests():
        assert engine.prompt_tokens(r["body"]) + big_app.CFG["max_gen"] <= ctx
    assert engine.overflows == 0


def test_result_is_shrunk_when_the_window_is_nearly_full(big_app, engine):
    ctx = 12000
    set_cfg(big_app, engine, ctx=ctx, max_gen=100)
    # The engine reports a prompt that leaves only ~200 tokens for the result.
    engine.script(
        Turn(tool_calls=[("read_section", {"section": "Appendix C"})],
             usage={"prompt_tokens": ctx - 100 - 300 - 200, "completion_tokens": 0}),
        say("done"))
    events = run_turn(big_app, ask("Read appendix C"))
    tool = ev(events, "tool_call")[0]
    assert tool["cut"] and tool["tokens"] <= 200 + 60   # room plus the notice
    assert "context window is nearly full" in tool["result"]


def test_result_is_withheld_when_no_room_is_left(big_app, engine):
    ctx = 12000
    set_cfg(big_app, engine, ctx=ctx, max_gen=100)
    engine.script(
        Turn(tool_calls=[("read_section", {"section": "Appendix C"})], usage={"prompt_tokens": ctx, "completion_tokens": 0}),
        say("done"))
    tool = ev(run_turn(big_app, ask("Read appendix C")), "tool_call")[0]
    assert "context window full" in tool["result"] and tool["tokens"] == 0


def test_a_result_the_model_never_saw_does_not_make_the_call_a_repeat(big_app, engine):
    ctx = 12000
    set_cfg(big_app, engine, ctx=ctx, max_gen=100)
    same = ("read_section", {"section": "Appendix C"})
    engine.script(Turn(tool_calls=[same], usage={"prompt_tokens": ctx, "completion_tokens": 0}),   # no room: result withheld
                  Turn(tool_calls=[same], usage={"prompt_tokens": 500, "completion_tokens": 10}),
                  say("done"))
    results = [t["result"] for t in ev(run_turn(big_app, ask("Read appendix C")), "tool_call")]
    assert "context window full" in results[0]
    assert big_app.REPEATED not in results and "Appendix C" in results[1]


def test_four_parallel_tool_results_never_overflow(big_app, engine):
    ctx = 9000
    set_cfg(big_app, engine, ctx=ctx, max_gen=100)
    four = calls(*[("read_section", {"section": "Appendix C", "part": i}) for i in (1, 2, 3, 4)])
    engine.script(four, say("done"))
    events = run_turn(big_app, ask("Read appendix C in four parts"))
    assert len(ev(events, "tool_call")) == 4
    assert not ev(events, "error"), events[-1]
    for r in engine.chat_requests():
        assert engine.prompt_tokens(r["body"]) + big_app.CFG["max_gen"] <= ctx
    assert engine.overflows == 0


def test_four_small_parallel_results_fit(app, engine):
    set_cfg(app, engine, ctx=12000, max_gen=100)
    four = calls(*[("get_table", {"number": "1"}), ("get_table", {"number": "2"}),
                   ("read_section", {"section": "3.2"}), ("search", {"query": "scaled sum"})])
    engine.script(four, say("done"))
    events = run_turn(app, ask("Look at several things"))
    assert [t["n"] for t in ev(events, "tool_call")] == [1, 2, 3, 4]
    assert engine.overflows == 0 and ev(events, "done")[0]["tool_calls"] == 4


def test_app_runs_with_no_notes_as_shipped(engine, data_dir, tmp_path, monkeypatch):
    # Every other test gives the paper a notes entry, so this is the only one that would catch
    # a change that breaks a paper without one.
    import tutor
    from collections import Counter
    from conftest import ROOT
    ctx_dir = tmp_path / "context"
    ctx_dir.mkdir()
    (ctx_dir / "system.md").write_text((ROOT / "context" / "system.md").read_text())
    monkeypatch.setattr(tutor, "CFG", {**tutor.CFG, "engine": engine.url, "data_dir": data_dir,
                                       "context_dir": ctx_dir})
    monkeypatch.setattr(tutor, "_tok_cache", {})
    monkeypatch.setattr(tutor, "_lib", None)
    monkeypatch.setattr(tutor, "_index", {"sig": None, "docs": [], "df": Counter(), "avg": 1})
    assert tutor.ALWAYS == ["system.md"] and tutor.NOTES == {}

    entry = next(p for p in tutor.papers_info() if p["id"] == PAPER_ID)
    assert entry["files"] == [{"name": "system.md", "status": "ok"}]

    engine.script(say("Quadrat is a sampling frame."))
    events = run_turn(tutor, ask("What is Quadrat?"))
    context = ev(events, "context")[0]
    names = [i["name"] for i in context["items"]]
    assert "system.md" in names and any(n.startswith("paper: ") for n in names)
    assert not any(i["status"] in ("missing", "error") for i in context["items"])
    assert ev(events, "done") and not ev(events, "error")


def appendix_titles(app):
    return {s["title"] for s in app.load_paper(PAPER_ID)["sections"] if s["appendix"]}


def test_appendix_is_in_the_fixed_prompt_when_the_paper_fits(app):
    total = full_fixed_tokens(app)
    app.CFG["fixed_limit"] = total
    text, items, dropped, _ = app.build_fixed(PAPER_ID)
    loaded = {i["name"].replace("paper: ", "") for i in items if i["status"] == "loaded"}
    assert appendix_titles(app) and appendix_titles(app) <= loaded and not dropped
    assert "## Appendix A Proof of the estimator\n" in text
    assert "References" not in loaded and "Preamble" not in loaded   # references and front matter stay out


def test_appendix_is_dropped_before_any_main_section_and_the_drop_is_listed(app):
    total = full_fixed_tokens(app)
    appendix = appendix_titles(app)
    app.CFG["fixed_limit"] = total - 1
    text, items, dropped, measured = app.build_fixed(PAPER_ID)
    names = [d["name"].replace("paper: ", "") for d in dropped]
    assert names and set(names) <= appendix and measured <= total - 1    # only the appendix went, as little as needed
    assert {i["name"].replace("paper: ", "") for i in items if i["status"] == "dropped"} == set(names)
    notice = text.split("=== LOADING NOTICE ===")[1]
    assert all(n in notice for n in names)
    # Lower still: every appendix section is gone before the first main section is.
    app.CFG["fixed_limit"] = total - 100
    seen_main = False
    dropped = app.build_fixed(PAPER_ID)[2]
    assert "the appendix goes first" in dropped[0]["reason"]
    for d in dropped:
        is_appendix = d["name"].replace("paper: ", "") in appendix
        assert not (is_appendix and seen_main)
        seen_main = seen_main or not is_appendix
