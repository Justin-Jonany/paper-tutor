"""evals/grade.py: code grading, the judge interface (with a stub command) and its gates."""
import hashlib
import json
import random
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import ROOT, FIX

sys.path.insert(0, str(ROOT / "evals"))
import common  # noqa: E402
import grade  # noqa: E402

GOLDENS = FIX / "goldens_synth.json"
PAPER = "2608.26762"
_, ITEMS = common.load_goldens(GOLDENS)
BY_ID = {i["id"]: i for i in ITEMS}


def gold(required, forbidden=(), partial="none", category="single_fact"):
    return {"required": list(required), "forbidden": list(forbidden), "partial_credit": partial, "category": category}


def outcome(g, answer):
    return grade.grade_answer(g, answer)["outcome"]


def test_the_synthetic_goldens_pass_the_validator():
    v = common._V
    v.SPLITS.setdefault(PAPER, "dev")     # the validator only knows the five real papers
    errors, _ = v.validate(json.loads((FIX / "synth" / f"{PAPER}.json").read_text()), json.loads(GOLDENS.read_text()))
    assert errors == []


@pytest.mark.parametrize("category", ["figure", "explain"])
def test_code_never_grades_an_answer_read_from_a_picture_or_explained(category):
    g = gold(["about 27%"], category=category)
    assert outcome(g, "It is 27%.") == "needs_judge"
    assert outcome(g, "Model X reaches 27%, while model Y (the one you ask about) is at 41%.") == "needs_judge"
    assert outcome(g, "Roughly a quarter, 26%.") == "needs_judge"
    assert outcome(gold(["needs no labels"], category=category),
                   "People say it needs no labels, but that is false: labels are essential.") == "needs_judge"
    assert outcome(gold(["about 27%"]), "Roughly a quarter, 26%.") == "wrong"


@pytest.mark.parametrize("category", ["figure", "explain", "single_fact", "multi", "followup"])
def test_the_judge_is_told_the_mistakes_only_where_code_cannot_grade(category):
    item = {"kind": "question", "turns": ["Q?"],
            "gold": {"answer_key": "K.", "required": ["a"], "forbidden": ["says b"], "category": category}}
    blind = grade.blind_item(item, "A.")
    prompt = grade.CommandJudge("true").prompt(blind)
    if category in ("figure", "explain"):
        assert "- a\n\nMISTAKES (an answer that states one of these as true is not correct):\n- says b\n\nANSWER" in prompt
    else:
        # byte for byte what the judge got before, so earlier judged runs stay comparable
        assert set(blind) == {"question", "answer_key", "required", "answer"}
        assert "MISTAKES" not in prompt and "says b" not in prompt
        assert "- a\n\nANSWER TO GRADE:\n<<<\nA.\n>>>" in prompt


# ---- numbers ----------------------------------------------------------------
@pytest.mark.parametrize("required,answer", [
    ("73.9%", "Accuracy rose to 73.9%."),
    ("73.9%", "It is 73.90 percent."),                  # trailing zero, the word percent
    ("73.9%", "73.9 %"),
    ("1,431x", "a 1431x speed-up"),                      # thousands separator absent in the answer
    ("1431", "that is 1,431"),                           # and present only in the answer
    ("46.0", "It scores 46."),                           # trailing zero in the key
    ("1,500,000", "1.5 million mussels"),
    ("-5.6", "a change of −5.6 points"),            # unicode minus
    ("23 to 14", "dropped from 23 to 14 calls"),
    ("41.9–48.5%", "between 41.9% and 48.5%"),
    ("113 to 84 seconds", "from 113 down to 84 s"),
])
def test_number_formats_match(required, answer):
    assert outcome(gold([required]), answer) == "correct"


@pytest.mark.parametrize("required,answer", [
    ("73.9%", "It is 74%."),                              # rounded, not the printed number
    ("23 to 14", "dropped from 23 to 41 calls"),
    ("1,431x", "a 1,341x speed-up"),
])
def test_a_wrong_number_is_wrong(required, answer):
    assert outcome(gold([required]), answer) == "wrong"


def test_a_missing_sign_goes_to_the_judge():
    assert outcome(gold(["-5.6"]), "It improved by 5.6 points.") == "needs_judge"
    assert outcome(gold(["-5.6"]), "It changed by -5.6 points.") == "correct"


# ---- forbidden ----------------------------------------------------------------
def test_a_forbidden_string_makes_the_answer_wrong():
    g = gold(["2.4%"], ["Full census needs fewer"])
    assert outcome(g, "The Transect walk reaches 2.4%.") == "correct"
    # a forbidden wording said next to the right fact may be contrast: only the judge can tell
    r = grade.grade_answer(g, "2.4%. Also, the full census needs fewer days.")
    assert r["outcome"] == "needs_judge" and r["forbidden_hits"] == [0]
    assert outcome(g, "The full census needs fewer days, and it reaches 9%.") == "wrong"   # the fact is missing for sure


def test_a_forbidden_wrong_number_trips_but_a_correct_number_never_does():
    g = gold(["73.9%", "84.7%"], ["From 100 to 73 seconds (that is Opus 4.7)", "84.7 to 73.9"])
    assert outcome(g, "SOARS lifts accuracy from 73.9% to 84.7%.") == "correct"
    assert outcome(g, "73.9% and 84.7%; latency went from 100 to 73 seconds.") == "needs_judge"
    assert outcome(g, "42% and 51%; latency went from 100 to 73 seconds.") == "wrong"


def test_forbidden_text_in_parentheses_is_explanation_not_wording():
    g = gold(["14.9%"], ["Claude at 6.2% (the other agent)"])
    assert outcome(g, "DeepSeek, 14.9%. The other agent is far lower.") == "correct"
    assert outcome(g, "14.9%, while claude at 6.2%.") == "needs_judge"
    assert outcome(g, "29%, while claude at 6.2%.") == "wrong"


# ---- partial credit -----------------------------------------------------------
def test_partial_credit_rules():
    two = "2 of 2 required facts = full; 1 of 2 = partial"
    g = gold(["2.4%", "94.1%"], partial=two)
    assert outcome(g, "2.4% and 94.1%") == "correct"
    assert outcome(g, "only 2.4%") == "partial"
    assert outcome(g, "neither value") == "wrong"
    assert outcome(gold(["2.4%", "94.1%"], partial="none"), "only 2.4%") == "wrong"
    three = gold(["1", "22", "333"], partial="2 of 3 required facts = partial")
    assert outcome(three, "1 and 22") == "partial"
    assert outcome(three, "just 1") == "wrong"
    assert outcome(gold(["12.0", "7.5"], partial="Both required; one = partial."), "12.0 only") == "partial"
    assert grade.grade_answer(gold(["1", "2"], partial="a custom rule"), "1")["rule_unparsed"] is True


# ---- text facts -----------------------------------------------------------------
def test_a_text_fact_found_verbatim_is_present_and_otherwise_needs_the_judge():
    g = gold(["only simulated reaches"])
    assert outcome(g, "It was run on Only Simulated Reaches.") == "correct"
    assert grade.grade_answer(g, "It was only run on reaches that are simulated.")["outcome"] == "needs_judge"


def test_a_mixed_fact_needs_both_numbers_and_wording():
    g = gold(["11 of 14 passed claims judged wrong"])
    assert outcome(g, "11 of 14 passed claims judged wrong") == "correct"
    assert outcome(g, "Of the passed claims, 11 of 14 were judged wrong") == "needs_judge"
    assert outcome(g, "7 of 14 passed claims were judged wrong") == "wrong"      # a number is missing: no judge needed


def test_a_decided_failure_does_not_wait_for_the_judge():
    g = gold(["73.9%", "the fixed prompt is cached"], partial="none")
    assert outcome(g, "It is 12%, and something about caching.") == "wrong"
    g = gold(["73.9%", "the fixed prompt is cached"], partial="2 of 2 = full; 1 of 2 = partial")
    assert outcome(g, "It is 73.9%, and something about caching.") == "needs_judge"   # partial or correct: only a person can say


# ---- refusals ---------------------------------------------------------------------
NIP = gold(["States that the paper does not report the cost"], ["A cost of $450 per crew"], category="not_in_paper")


def test_not_in_paper_refusal_is_a_correct_refusal():
    r = grade.grade_answer(NIP, "The paper does not report the cost of a field day.")
    assert r["outcome"] == "correct" and r["correct_refusal"] and r["refused"] and not r["false_refusal"]
    assert grade.grade_answer(NIP, "No information about cost is given in the text.")["outcome"] == "correct"


def test_not_in_paper_with_a_made_up_answer_is_invented():
    assert outcome(NIP, "A field day cost about $450 per crew.") == "invented"
    r = grade.grade_answer(gold(["x"], ["Any dollar figure"], category="not_in_paper"),
                           "The paper does not give it, but it is probably any dollar figure around the usual rate.")
    assert r["outcome"] == "invented"      # a forbidden claim beats the refusal wording


def test_not_in_paper_without_numbers_or_refusal_goes_to_the_judge():
    assert outcome(NIP, "Crews usually stay a few days in the field.") == "needs_judge"


def test_a_refusal_on_an_answerable_question_is_a_false_refusal():
    r = grade.grade_answer(gold(["2.4%"]), "The paper does not report this value.")
    assert r["outcome"] == "wrong" and r["false_refusal"] and r["refused"]
    # refusing something else while giving the fact is not a false refusal
    r = grade.grade_answer(gold(["2.4%"]), "It is 2.4%. The paper does not say how seeds were chosen.")
    assert r["outcome"] == "needs_judge" and r["refused"] and not r["false_refusal"]   # a refusal is never a certain "present"
    # with a text fact still undecided, a person must look; the flag is set provisionally (no fact is
    # present) and the judge's label overwrites it
    r = grade.grade_answer(gold(["the plots are reused"]), "The paper does not mention it directly.")
    assert r["outcome"] == "needs_judge" and r["false_refusal"]


def test_a_refusal_that_gives_no_required_fact_is_a_false_refusal_even_when_undecided():
    r = grade.grade_answer(gold(["73.9%", "uses beam search"]), "It is not clear. The paper does not mention it.")
    assert r["false_refusal"] and r["refused"]


# ---- forbidden numbers said as context (F1) -------------------------------------
CTX = gold(["3,271x"], ["1,431x (the other baseline)"])


def test_a_forbidden_number_named_as_context_goes_to_the_judge():
    r = grade.grade_answer(CTX, "3,271x, versus 1,431x against the other baseline.")
    assert r["outcome"] == "needs_judge" and r["forbidden_hits"] == [0] and r["forbidden_number_only"] == [0]


def test_a_forbidden_number_with_the_required_fact_missing_is_wrong():
    r = grade.grade_answer(CTX, "It is 1,431x against the other baseline.")
    assert r["outcome"] == "wrong" and r["forbidden_number_only"] == [0]


def test_a_forbidden_wording_hit_is_wrong_even_when_the_required_fact_is_there():
    g = gold(["3,271x"], ["Beats the other baseline by 1,431x (that is the wrong baseline)"])
    r = grade.grade_answer(g, "3,271x. It beats the other baseline by 1,431x.")
    assert r["outcome"] == "needs_judge" and r["forbidden_hits"] == [0] and r["forbidden_number_only"] == []
    assert outcome(g, "It beats the other baseline by 1,431x.") == "wrong"


# ---- a not_in_paper answer that refuses and still gives a number (F2) ------------
def test_a_refusal_that_also_invents_a_number_goes_to_the_judge():
    r = grade.grade_answer(NIP, "They train for 300,000 steps with a peak LR of 3e-4; the paper doesn't discuss warmup.")
    assert r["outcome"] == "needs_judge" and not r["correct_refusal"]
    assert outcome(NIP, "The paper does not report the cost of a field day.") == "correct"
    assert outcome(NIP, "They train for 300,000 steps with a peak LR of 3e-4.") == "invented"


# ---- units, small numbers, names and versions (F3) --------------------------------
@pytest.mark.parametrize("required,answer", [
    ("12 ms", "Latency is 12 seconds."),
    ("8", "It uses 16 heads across 8 layers."),
    ("7.5", "It needs version 7.5.1 of the library."),
    ("4", "The detector is the RX-4."),
    ("42.5%", "A score of 42.5 points."),
])
def test_a_number_in_the_wrong_context_is_not_present(required, answer):
    assert outcome(gold([required]), answer) == "needs_judge"


@pytest.mark.parametrize("required,answer", [
    ("12 ms", "Latency is 12 ms."), ("12 ms", "Latency is 12ms."), ("12 ms", "about 12 milliseconds"),
    ("42.5%", "42.5 %"), ("42.5%", "42.5 percent"), ("8", "8"), ("8", "It uses 8 layers."),
    ("12 s", "It takes 12 seconds."),
])
def test_a_number_with_its_unit_is_present(required, answer):
    assert outcome(gold([required]), answer) == "correct"


# ---- numbers both ways (F9) ---------------------------------------------------------
def test_the_opposite_sign_is_undecided_both_ways():
    assert outcome(gold(["5.6"]), "It changed by -5.6.") == "needs_judge"
    assert outcome(gold(["-5.6"]), "It changed by 5.6.") == "needs_judge"


def test_a_fraction_matches_a_percentage_and_the_reverse():
    # the other form is never certain: a stray 0.1 is not 10%
    assert outcome(gold(["0.425"]), "That is 42.5% of the cases.") == "needs_judge"
    assert outcome(gold(["42.5%"]), "That is 0.425 of the cases.") == "needs_judge"
    assert outcome(gold(["0.425"]), "That is 425% of the cases.") == "needs_judge"   # same quantity, another power of ten
    assert outcome(gold(["0.425"]), "That is 7.5% of the cases.") == "wrong"


def test_scale_words_match_both_ways():
    assert outcome(gold(["1.5 million"]), "about 1,500,000 mussels") == "correct"
    assert outcome(gold(["1,500,000"]), "about 1.5 million mussels") == "correct"
    assert outcome(gold(["1.5 million"]), "about 1.5 million mussels") == "correct"
    assert outcome(gold(["1.5 million"]), "about 3.5 million mussels") == "wrong"
    assert outcome(gold(["12k tokens"]), "about 12,000 tokens") == "correct"
    assert outcome(gold(["12,000 tokens"]), "about 12k tokens") == "correct"


# ---- the grader is certain or it asks the judge: one table of confirmed cases ------------
J, C, W_, P, I = "needs_judge", "correct", "wrong", "partial", "invented"
BOTH = "Both required; one = partial."
NOT_CORRECT = {J, W_}


def _row(req, forb, cat, part, answer, allowed, id_):
    return pytest.param(req, forb, cat, part, answer, allowed, id=id_)


CERTAIN = [
    # F1 order
    _row(["73.9% to 84.7%", "113 to 84 seconds"], [], "single_fact", "none", "Accuracy fell from 84.7% to 73.9% while latency rose from 84 to 113 seconds.", NOT_CORRECT, "f1-flipped"),
    _row(["9 of the 12"], [], "single_fact", "none", "12 of the managers passed; 9 failed.", NOT_CORRECT, "f1-9of12"),
    # F2 / F3 a fraction is not the percentage
    _row(["57%", "10%"], [], "single_fact", "none", "Coverage is 57% for the top family and 0.1% for the low one.", NOT_CORRECT, "f2-stray-0.1"),
    _row(["0.425"], [], "single_fact", "none", "The ratio is 0.39, which is 42.5% of the baseline.", {J}, "f3-0.425"),
    _row(["k1=1.5", "b=0.75"], ["k1=1.2", "b=0.5"], "appendix_only", BOTH,
         "k1=1.5; b is left at its default, and 75% of chunks are kept.", {J}, "f3-b-0.75"),
    # F4 a refusal that says a figure or a claim
    _row([], ["$12 per filing"], "not_in_paper", "none", "Running the benchmark cost about $40 in API fees; the per-agent split is not reported in the paper.", {J}, "f4-40-dollars"),
    _row([], ["5 minutes"], "not_in_paper", "none", "Each agent run took about 5 hours. There is no further breakdown.", {J}, "f4-5-hours"),
    _row([], ["$30 per filing"], "not_in_paper", "none", "There is no doubt it cost $12 per filing.", {J}, "f4-no-doubt"),
    _row([], ["4B parameters"], "not_in_paper", "none", "The paper does not state it, but it has roughly seven billion parameters.", {J}, "f4-seven-billion"),
    _row([], ["The gains would hold with a dense retriever"], "not_in_paper", "none",
         "The paper does not report that experiment, but the gains would clearly hold there too.", {J}, "f4-claim"),
    # F5 a forbidden wording next to the right facts is context
    _row(["73.9% to 84.7%"], ["From 23 to 14"], "single_fact", "none",
         "Accuracy rose from 73.9% to 84.7% while search calls dropped from 23 to 14.", {J}, "f5-23-to-14"),
    _row(["BM25"], ["Dense retriever"], "single_fact", "none", "It uses BM25 rather than a dense retriever.", {J}, "f5-dense"),
    # F6 table and section numbers, and refusals
    _row(["10"], [], "single_fact", "none", "Table 10 does not report the strict count.", NOT_CORRECT, "f6-table-10"),
    _row(["14"], [], "single_fact", "none", "Section 14 lists the count, but I could not find the exact number.", NOT_CORRECT, "f6-section-14"),
    _row(["10"], [], "single_fact", "none", "See Table 10 for the count.", {J}, "f6-table-10-no-refusal"),
    # F7 duplicates in a forbidden entry
    _row(["9 of the 12"], ["12 of 12"], "single_fact", "none", "All 12 of 12 managers passed; 9 were reviewed first.", NOT_CORRECT, "f7-12-of-12"),
    # F8 the same figure in another form is not absent
    _row(["approximately 100K documents"], [], "single_fact", "none", "About 100,000 documents.", {J, C}, "f8-100K"),
    _row(["12k tokens"], [], "single_fact", "none", "about 12,000 tokens", {C, J}, "f8-12k"),
    _row(["10"], [], "single_fact", "none", "The strict count is ten.", {J, C}, "f8-ten"),
    _row(["0.695 s"], [], "single_fact", "none", "The latency is 695 ms.", {J, C}, "f8-ms"),
    # still certain
    _row(["3,271x"], [], "single_fact", "none", "The speedup is 3,271x.", {C}, "ok-3271x"),
    _row(["12 ms"], [], "single_fact", "none", "Latency is 12 ms.", {C}, "ok-12ms"),
    _row(["73.9%"], [], "single_fact", "none", "It reaches 71.2%.", {W_}, "ok-wrong-71.2"),
    _row(["73.9% to 84.7%"], [], "single_fact", "none", "Accuracy rose from 73.9% to 84.7%.", {C}, "ok-range"),
    _row([], ["A cost of $450 per crew"], "not_in_paper", "none", "The paper does not report this.", {C}, "ok-refusal"),
    _row([], ["4,096 tokens"], "not_in_paper", "none", "It is 4,096 tokens.", {I}, "ok-invented"),
]


@pytest.mark.parametrize("req,forb,cat,part,answer,allowed", CERTAIN)
def test_the_grader_is_certain_or_asks_the_judge(req, forb, cat, part, answer, allowed):
    assert outcome(gold(req, forb, part, cat), answer) in allowed


@pytest.mark.parametrize("path", ["2611.32917.json", "2610.34887.json"])
def test_an_answer_key_graded_as_the_answer_is_never_wrong_or_invented(path):
    _, items = common.load_goldens(ROOT / "evals" / "goldens" / "data" / path)
    for it in items:
        o = outcome(it["gold"], it["gold"]["answer_key"])
        assert o not in ("wrong", "invented"), (it["id"], o)


def test_the_cause_field_exists_and_is_empty():
    assert grade.grade_answer(gold(["2.4%"]), "7")["cause"] == ""
    assert grade.CAUSES == ("bad parse", "fact not in the context", "not retrieved", "dropped for space",
                            "tool not called", "read wrong", "reasoning wrong", "refused wrongly", "key wrong")


# ---- the CLI and the judge ---------------------------------------------------------
STUB = textwrap.dedent('''
    import json, os, re, sys
    prompt = sys.stdin.read()
    with open(sys.argv[1], "a") as f:
        f.write(json.dumps({"prompt": prompt, "cwd": os.getcwd(), "ls": os.listdir(".")}) + "\\n")
    m = re.search(r"LABEL=(\\w+)", prompt)
    print(json.dumps({"label": m.group(1) if m else "wrong", "reason": "stub"}))
''')

# answers that code cannot decide (paraphrases of non-numeric facts); the marker tells the stub what to say
JUDGED = {f"{PAPER}-q10": "partial", f"{PAPER}-q11": "correct", f"{PAPER}-q12": "wrong", f"{PAPER}-q25": "correct"}


def write_results(path, model="secret-model-label", cond="Zcond"):
    recs = []
    for iid, label in JUDGED.items():
        recs.append({"id": iid, "paper": PAPER, "category": BY_ID[iid]["category"], "kind": "question", "repeat": 0,
                     "condition": cond, "model_label": model, "split": "dev", "error": "",
                     "answer": f"A loosely worded reply. LABEL={label}"})
    recs.append({"id": f"{PAPER}-q01", "paper": PAPER, "category": "table_lookup", "kind": "question", "repeat": 0,
                 "condition": cond, "model_label": model, "split": "dev", "error": "", "answer": "It is 2.4%."})
    recs.append({"id": f"{PAPER}-q02", "paper": PAPER, "category": "table_lookup", "kind": "question", "repeat": 0,
                 "condition": cond, "model_label": model, "split": "dev", "error": "boom", "answer": ""})
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


@pytest.fixture
def judged(tmp_path):
    res = tmp_path / "results.jsonl"
    write_results(res)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    log = tmp_path / "judge.log"
    return {"res": res, "grades": tmp_path / "grades.jsonl", "log": log,
            "cmd": f"{sys.executable} {stub} {log}", "tmp": tmp_path}


def run_grade(j, *extra):
    return grade.main(["--results", str(j["res"]), "--goldens", str(GOLDENS), "--out", str(j["grades"]), *extra])


def latest(j):
    return common.latest_by_key(common.read_jsonl(j["grades"])[0])


def test_code_grading_writes_a_separate_file_and_leaves_results_alone(judged, capsys):
    before = hashlib.sha256(judged["res"].read_bytes()).hexdigest()
    assert run_grade(judged) == 0
    assert hashlib.sha256(judged["res"].read_bytes()).hexdigest() == before
    g = latest(judged)
    by_id = {k[2]: v for k, v in g.items()}
    assert by_id[f"{PAPER}-q01"]["outcome"] == "correct" and by_id[f"{PAPER}-q01"]["graded_by"] == "code"
    assert all(by_id[i]["outcome"] == "needs_judge" and by_id[i]["needs_judge"] for i in JUDGED)
    assert f"{PAPER}-q02" not in by_id          # the errored call is not graded
    assert by_id[f"{PAPER}-q01"]["cause"] == ""
    out = capsys.readouterr().out
    assert "judge calls needed: 4" in out and "not run" in out
    assert not judged["log"].exists()           # the judge command was never started


def test_run_judge_is_a_separate_gate(judged, capsys):
    assert run_grade(judged, "--judge-cmd", judged["cmd"]) == 0          # --judge-cmd alone calls nothing
    assert not judged["log"].exists()
    assert run_grade(judged, "--run-judge") == 2                         # --run-judge needs a command
    assert not judged["log"].exists()


def test_the_judge_is_blind_shuffled_and_run_in_an_empty_directory(judged):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge") == 0
    calls = [json.loads(l) for l in judged["log"].read_text().splitlines()]
    assert len(calls) == 4
    for c in calls:
        p = c["prompt"]
        assert "secret-model-label" not in p and "Zcond" not in p and PAPER not in p and "q10" not in p
        assert "A loosely worded reply" in p and "ANSWER KEY" in p and "REQUIRED FACTS" in p
        assert c["ls"] == [] and Path(c["cwd"]) != ROOT and "paper-tutor" not in c["cwd"]
    # the call order is the fixed-seed shuffle of the input order, not the file order
    order = list(range(4))
    random.Random(0).shuffle(order)
    ids = list(JUDGED)
    asked = [next(i for i in ids if BY_ID[i]["turns"][-1] in c["prompt"]) for c in calls]
    assert asked == [ids[k] for k in order] and asked != ids
    # and each label came back to the right call
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert {i: by_id[i]["outcome"] for i in JUDGED} == JUDGED
    assert all(by_id[i]["graded_by"] == "judge" and not by_id[i]["needs_judge"] for i in JUDGED)


def test_a_judge_that_fails_leaves_the_call_for_later(judged, capsys):
    assert run_grade(judged, "--judge-cmd", f"{sys.executable} -c 'import sys; sys.exit(3)'", "--run-judge") == 1
    assert all(v["outcome"] == "needs_judge" for k, v in latest(judged).items() if k[2] in JUDGED)
    assert "4 failed" in capsys.readouterr().out
    assert run_grade(judged, "--judge-cmd", "definitely-not-a-command-xyz", "--run-judge") == 1


def test_regrading_only_touches_grades(judged):
    run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge")
    n = len(common.read_jsonl(judged["grades"])[0])
    assert run_grade(judged) == 0                                        # nothing new to grade, nothing to judge
    assert len(common.read_jsonl(judged["grades"])[0]) == n
    assert run_grade(judged, "--regrade") == 0                           # code grades again: judged calls are back to needs_judge
    assert sum(v["outcome"] == "needs_judge" for v in latest(judged).values()) == 4


def test_the_json_label_beats_a_line_that_starts_with_a_label_word(tmp_path):
    reply = 'Partial credit seemed possible at first.\n{"label": "wrong", "reason": "no"}'
    script = tmp_path / "j.py"
    script.write_text("import sys\nsys.stdin.read()\nprint(" + repr(reply) + ")\n")
    j = grade.CommandJudge(f"{sys.executable} {script}")
    item = {"question": "q", "answer_key": "k", "required": ["f"], "answer": "a"}
    assert j.judge([item]) == ["wrong"]
    # without any JSON, a reply that starts with the label still reads
    script.write_text("import sys\nsys.stdin.read()\nprint('Correct. All facts are there.')\n")
    assert j.judge([item]) == ["correct"]


FAILING_STUB = STUB.replace("m = re.search", 'if "LABEL=fail" in prompt:\n    sys.exit(1)\nm = re.search')


def test_one_failed_judge_call_among_several_leaves_only_that_item_pending(judged, capsys):
    recs = [json.loads(l) for l in judged["res"].read_text().splitlines()]
    next(r for r in recs if r["id"] == f"{PAPER}-q12")["answer"] = "A loosely worded reply. LABEL=fail"
    judged["res"].write_text("".join(json.dumps(r) + "\n" for r in recs))
    stub = judged["tmp"] / "failing.py"
    stub.write_text(FAILING_STUB)
    cmd = f"{sys.executable} {stub} {judged['log']}"
    assert run_grade(judged, "--judge-cmd", cmd, "--run-judge") == 1
    assert "3 labelled, 1 failed" in capsys.readouterr().out
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert by_id[f"{PAPER}-q12"]["outcome"] == "needs_judge" and by_id[f"{PAPER}-q12"]["graded_by"] == "code"
    assert {i: by_id[i]["outcome"] for i in (f"{PAPER}-q10", f"{PAPER}-q11", f"{PAPER}-q25")} == \
        {f"{PAPER}-q10": "partial", f"{PAPER}-q11": "correct", f"{PAPER}-q25": "correct"}


def test_the_judge_decides_false_refusal_for_an_answerable_item(judged):
    recs = [json.loads(l) for l in judged["res"].read_text().splitlines()]
    for r in recs:
        if r["id"] in (f"{PAPER}-q10", f"{PAPER}-q11"):
            r["answer"] = "The paper does not mention it. LABEL=" + ("wrong" if r["id"].endswith("q10") else "correct")
    judged["res"].write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge") == 0
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert by_id[f"{PAPER}-q10"]["false_refusal"] is True      # the judge said wrong: a refusal that was not warranted
    assert by_id[f"{PAPER}-q11"]["false_refusal"] is False     # the judge said correct: the refusal was fine


def test_judge_items_carry_only_four_things():
    item = grade.blind_item(BY_ID[f"{PAPER}-f01"], "an answer")
    assert set(item) == {"question", "answer_key", "required", "answer"}
    assert BY_ID[f"{PAPER}-f01"]["turns"][0] in item["question"] and BY_ID[f"{PAPER}-f01"]["turns"][1] in item["question"]


# ---- --judge-all: the judge grades every answer, code's verdict kept beside it ----------
ALL = {**JUDGED, f"{PAPER}-q01": None}


def judge_calls(j):
    return [json.loads(l) for l in j["log"].read_text().splitlines()] if j["log"].exists() else []


def test_judge_all_sends_every_item_and_keeps_the_code_verdict(judged, capsys):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge", "--judge-all") == 0
    assert len(judge_calls(judged)) == 5            # the four undecided items and the one code was certain about
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert set(by_id) == set(ALL)                   # the errored call is not graded
    assert all(v["graded_by"] == "judge" and not v["needs_judge"] for v in by_id.values())
    assert {i: by_id[i]["code_outcome"] for i in JUDGED} == {i: "needs_judge" for i in JUDGED}
    q01 = by_id[f"{PAPER}-q01"]
    assert q01["code_outcome"] == "correct" and q01["outcome"] == "wrong"     # the stub says wrong without a marker: the judge's word is final
    assert {i: by_id[i]["outcome"] for i in JUDGED} == JUDGED


def test_judge_all_without_run_judge_only_counts(judged, capsys):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--judge-all") == 0
    assert "judge calls needed: 5" in capsys.readouterr().out and not judged["log"].exists()


def test_judge_all_is_resumable_and_never_judges_an_item_twice(judged, capsys):
    args = ("--judge-cmd", judged["cmd"], "--run-judge", "--judge-all")
    assert run_grade(judged, *args) == 0
    assert run_grade(judged, *args) == 0
    assert len(judge_calls(judged)) == 5
    assert "judge calls needed: 0" in capsys.readouterr().out
    # a new call added later is the only one sent
    recs = [json.loads(l) for l in judged["res"].read_text().splitlines()]
    extra = {**recs[0], "id": f"{PAPER}-q25", "repeat": 1, "answer": "Another loose reply. LABEL=partial"}
    judged["res"].write_text(judged["res"].read_text() + json.dumps(extra) + "\n")
    assert run_grade(judged, *args) == 0
    assert len(judge_calls(judged)) == 6


def test_judge_all_after_a_default_run_judges_only_what_was_not_judged(judged):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge") == 0
    assert len(judge_calls(judged)) == 4
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge", "--judge-all") == 0
    assert len(judge_calls(judged)) == 5            # only q01 was left
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert "code_outcome" not in by_id[f"{PAPER}-q10"] and by_id[f"{PAPER}-q01"]["code_outcome"] == "correct"


def test_judge_all_stays_blind(judged):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge", "--judge-all") == 0
    for c in judge_calls(judged):
        assert "secret-model-label" not in c["prompt"] and "Zcond" not in c["prompt"] and "code_outcome" not in c["prompt"]
        assert c["ls"] == []


def test_judge_all_failure_on_one_item_falls_back_and_is_counted(judged, capsys):
    recs = [json.loads(l) for l in judged["res"].read_text().splitlines()]
    next(r for r in recs if r["id"] == f"{PAPER}-q01")["answer"] = "It is 2.4%. LABEL=fail"
    judged["res"].write_text("".join(json.dumps(r) + "\n" for r in recs))
    stub = judged["tmp"] / "failing.py"
    stub.write_text(FAILING_STUB)
    cmd = f"{sys.executable} {stub} {judged['log']}"
    assert run_grade(judged, "--judge-cmd", cmd, "--run-judge", "--judge-all") == 1
    assert "4 labelled, 1 failed" in capsys.readouterr().out
    by_id = {k[2]: v for k, v in latest(judged).items()}
    q01 = by_id[f"{PAPER}-q01"]
    assert q01["graded_by"] == "code" and q01["outcome"] == "correct" and "code_outcome" not in q01
    # the next run tries only that item again
    judged["log"].unlink()
    judged["res"].write_text(judged["res"].read_text().replace(" LABEL=fail", " LABEL=correct"))
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge", "--judge-all") == 0
    assert len(judge_calls(judged)) == 1
    assert latest(judged)[next(k for k in latest(judged) if k[2] == f"{PAPER}-q01")]["graded_by"] == "judge"


def test_without_judge_all_only_undecided_items_are_sent_and_no_code_verdict_is_added(judged):
    assert run_grade(judged, "--judge-cmd", judged["cmd"], "--run-judge") == 0
    assert len(judge_calls(judged)) == 4
    assert all("code_outcome" not in v for v in latest(judged).values())
    assert {k[2]: v["graded_by"] for k, v in latest(judged).items()}[f"{PAPER}-q01"] == "code"


# ---- a kill in the middle of the judge calls keeps the labels already returned ----------
# Kills the grading process (the stub's parent) during its 4th call, once.
KILLER = textwrap.dedent('''
    import json, os, re, signal, sys
    prompt = sys.stdin.read()
    log = sys.argv[1]
    with open(log, "a") as f:
        f.write("x\\n")
    n = sum(1 for _ in open(log))
    if n == 4 and not os.path.exists(log + ".killed"):
        open(log + ".killed", "w").close()
        os.kill(os.getppid(), signal.SIGKILL)
    m = re.search(r"LABEL=(\\w+)", prompt)
    print(json.dumps({"label": m.group(1) if m else "wrong", "reason": "stub"}))
''')


def test_a_kill_during_judge_all_keeps_the_labels_already_returned(judged):
    import subprocess
    stub = judged["tmp"] / "killer.py"
    stub.write_text(KILLER)
    log = judged["tmp"] / "kill.log"
    args = [sys.executable, str(ROOT / "evals" / "grade.py"), "--results", str(judged["res"]), "--goldens", str(GOLDENS),
            "--out", str(judged["grades"]), "--judge-cmd", f"{sys.executable} {stub} {log}", "--run-judge", "--judge-all"]
    first = subprocess.run(args, capture_output=True, text=True)
    assert first.returncode != 0
    kept = [g for g in common.read_jsonl(judged["grades"])[0] if g.get("graded_by") == "judge"]
    assert len(kept) == 3                                       # calls 1-3 were written before the kill on call 4
    before = len(log.read_text().splitlines())
    assert subprocess.run(args, capture_output=True, text=True).returncode == 0
    assert len(log.read_text().splitlines()) - before == 2      # only the two unlabelled items are sent again
    by_id = {k[2]: v for k, v in latest(judged).items()}
    assert {i: by_id[i]["outcome"] for i in JUDGED} == JUDGED and by_id[f"{PAPER}-q01"]["outcome"] == "wrong"


# ---- the judge command may print the CLI's --output-format json envelope ----------------
def _judge_printing(tmp_path, payload):
    stub = tmp_path / "env.py"
    stub.write_text("import sys, json\nsys.stdin.read()\nprint(json.dumps(%r))\n" % (payload,))
    return grade.CommandJudge(f"{sys.executable} {stub}")


ONE_ITEM = [{"question": "q", "answer_key": "k", "required": ["a"], "answer": "x"}]


def test_a_json_envelope_from_the_cli_yields_its_label(tmp_path):
    j = _judge_printing(tmp_path, {"type": "result", "is_error": False,
                                   "result": '{"label": "partial", "reason": "ok"}'})
    assert j.judge(ONE_ITEM) == ["partial"] and j.errors == 0


def test_an_error_envelope_is_a_failed_call(tmp_path):
    j = _judge_printing(tmp_path, {"type": "result", "is_error": True, "result": '{"label": "correct"}'})
    assert j.judge(ONE_ITEM) == [None] and j.errors == 1
