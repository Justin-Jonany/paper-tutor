#!/usr/bin/env python3
"""Self-tests for validate.py and freeze.py. Run: python3 -I selftest.py

Uses a synthetic paper (no real paper content) and one mutation per error
class. Also smoke-tests the section parser on the real paper JSONs in
../../papers if present (read-only).
"""
import copy
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = load("validate")
FZ = load("freeze")

BIRDS = """kestrel plover curlew bittern wagtail nuthatch dunlin merlin osprey godwit shrike linnet
siskin twite brambling fieldfare redwing hobby harrier avocet turnstone knot sanderling whimbrel pipit""".split()
COLORS = """amber cobalt crimson ochre teal indigo magenta russet saffron umber azure beige coral
fuchsia jade khaki lilac maroon olive peach plum rose sienna tan violet wheat""".split()
FRUITS = """apricot banana cherry damson elderberry fig guava huckleberry jujube kumquat lychee mango
nectarine papaya quince raspberry satsuma tangerine ugli vanilla walnut yam zucchini bilberry citron""".split()
SHAPES = """cube prism torus helix sphere cone wedge arch spiral lattice ribbon dome pillar disc
oval rhombus cylinder pyramid crescent hexagon octagon ellipse trapezoid star cross""".split()


def val(i):
    return "%d.%d" % (20 + 3 * i, (7 * i) % 10)


def lat(i):
    return "%d.%d" % (200 + i, i % 10)


def fact(i):
    return ("On the held-out suite the %s variant of the %s encoder reached %s points." %
            (BIRDS[i], COLORS[i], val(i)))


def build_paper():
    rows = "\n".join("- Model = %s; Score = %s; Latency = %s" % (BIRDS[i], val(i), lat(i)) for i in range(5))
    t2rows = "\n".join("- Model = %s; Score = %s; Latency = %s" % (BIRDS[i], val(i), lat(i)) for i in (24,))
    long_sentence = ("The study is limited because every run used a single %s seed and a single %s corpus, so "
                     "run-to-run variation cannot be separated from real differences between systems; the "
                     "authors state this plainly in the closing paragraph and note that further seeds would "
                     "be needed to support any claim about small gaps between the compared systems." %
                     (SHAPES[24], FRUITS[24]))
    secs = [
        ("Abstract", False, "We study encoders and report that scale helps."),
        ("1 Introduction", False, "\n\n".join(fact(i) for i in range(5, 9)) + "\n\n" + "Filler sentence. " * 40),
        ("2 Method", False, "\n\n".join(fact(i) for i in range(9, 13)) + "\n\n" + fact(15)),
        ("2.1 Details", False, "Implementation notes follow."),
        ("3 Results", False, rows + "\nTable 1: Scores and latency per model.\n\n" + fact(16)),
        ("Ablations.", False, "Minor ablations changed little."),
        ("4 Discussion", False, "\n\n".join(fact(i) for i in (20, 21, 22)) + "\n\n" + long_sentence),
        ("Appendix A Extras", True, "\n\n".join(fact(i) for i in range(13, 15))),
        ("A.1 More tables", True, "Table 2: Extra ablation.\n" + t2rows),
        ("B.1 Cost", True, fact(17)),
        ("B.2 Two tables", True, "- Model = %s; Score = %s\nTable 3: First.\n\n- Model = %s; Score = %s\nTable 4: Second." %
         (BIRDS[3], "91.1", BIRDS[4], "92.2")),
    ]
    return {"id": "2611.32917", "title": "Synthetic",
            "sections": [{"title": t, "appendix": a, "text": x} for t, a, x in secs], "chunks": []}


def loc(p, idx, quote, role="primary", table=None, part=None):
    d = {"section_index": idx, "section_title": p["sections"][idx]["title"],
         "table": table, "quote": quote, "role": role}
    if part is not None:
        d["part"] = part
    return d


def question(p, n, cat, paraphrased, locs, i):
    para = "What figure came out for the %s %s thing, roughly speaking?" % (FRUITS[i], SHAPES[i])
    plain = "How many points did the %s variant of the %s encoder reach on that suite?" % (BIRDS[i], COLORS[i])
    q = {
        "id": "2611.32917-q%02d" % n, "paper": "2611.32917", "split": "dev", "category": cat,
        "question": para if paraphrased else plain,
        "answer_key": "It reached %s points." % val(i),
        "required": ["%s points" % val(i)],
        "forbidden": ["Any other score."],
        "gold_locations": locs, "partial_credit": "none",
        "cited_single": any(l["role"] == "primary" for l in locs),
        "paraphrased": paraphrased,
    }
    return q


def build_goldens(p):
    qs, n = [], 0

    def add(cat, paraphrased, locs, i):
        nonlocal n
        n += 1
        qs.append(question(p, n, cat, paraphrased, locs, i))
        return qs[-1]

    for i in range(5):
        add("table_lookup", i < 2,
            [loc(p, 4, "Model = %s; Score = %s" % (BIRDS[i], val(i)), table="Table 1")], i)
    for i in range(5, 9):
        add("single_fact", i == 5, [loc(p, 1, fact(i))], i)
    for i in range(9, 13):
        add("method_why", i == 9, [loc(p, 2, fact(i))], i)
    for i in (13, 14, 17):
        sec = 7 if i != 17 else 9
        add("appendix_only", False, [loc(p, sec, fact(i))], i)
    for a, b in ((15, 16), (15, 16), (15, 16)):
        q = add("cross_section", False,
                [loc(p, 2, fact(a), "part", part=1), loc(p, 4, fact(b), "part", part=2)], a)
        q["required"] = ["%s points" % val(a), "%s points" % val(b)]
    # distinct wording so the cross-section trio are not near-duplicates
    qs[-3]["question"] = "Compare the %s %s result with the %s %s result." % (BIRDS[15], COLORS[15], BIRDS[16], COLORS[16])
    qs[-2]["question"] = "Which of the %s and %s systems scored higher, and by how much?" % (BIRDS[16], BIRDS[15])
    qs[-1]["question"] = "Sum up what the %s and %s encoders reached together." % (COLORS[15], COLORS[16])
    for k in (18, 19, 23):
        q = add("not_in_paper", False, [], k)
        q["question"] = "What was the %s %s ratio for the %s model?" % (SHAPES[k], FRUITS[k], BIRDS[k])
        q["required"] = ["States the paper does not report this."]
        q["cited_single"] = False
        q["paraphrased"] = k == 18
    add("false_premise", False, [loc(p, 6, fact(20))], 20)
    add("vague_user", True, [loc(p, 6, fact(21))], 21)
    q = add("critique", False, [loc(p, 6, p["sections"][6]["text"].split("\n\n")[-1][:300])], 22)
    q["required"] = ["A single seed is used."]
    q["question"] = "Is the evidence here as firm as the authors make it sound?"
    followups = []
    for k, (idx, quote, table) in enumerate([
            (2, fact(10), None), (6, fact(22), None),
            (8, "Model = %s; Score = %s" % (BIRDS[24], val(24)), "Table 2")], 1):
        i = (10, 22, 24)[k - 1]
        followups.append({
            "id": "2611.32917-f%02d" % k, "paper": "2611.32917", "split": "dev",
            "turn1": {"question": "Tell me about the %s approach?" % FRUITS[i], "answer_key": "It is an encoder."},
            "turn2": {"question": "And what did that one score on the suite?",
                      "answer_key": "It reached %s points." % val(i),
                      "required": ["%s points" % val(i)], "forbidden": ["Another score."],
                      "gold_locations": [loc(p, idx, quote, table=table)],
                      "partial_credit": "none", "cited_single": True}})
    # make follow-up turn2 questions differ from each other
    followups[1]["turn2"]["question"] = "Why did it end up that way for the other model?"
    followups[2]["turn2"]["question"] = "How slow was the other thing in comparison?"
    return {"schema_version": 1, "paper": "2611.32917", "split": "dev",
            "questions": qs, "followups": followups}


PAPER = build_paper()
GOOD = build_goldens(PAPER)

failures = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else "  " + detail))
    if not cond:
        failures.append(name)


def cat_q(g, cat, k=0):
    return [q for q in g["questions"] if q["category"] == cat][k]


def mutation(name, fn, expect, kind="error", paper_fn=None):
    g = copy.deepcopy(GOOD)
    p = copy.deepcopy(PAPER)
    fn(g)
    if paper_fn:
        paper_fn(p)
    errs, warns = V.validate(p, g)
    lines = errs if kind == "error" else warns
    hit = [l for l in lines if expect in l]
    check("%-44s -> %s %r" % (name, kind.upper(), expect), bool(hit),
          "got errors=%s warnings=%s" % (errs[:3], warns[:3]))
    if kind == "warn":
        check("%-44s    (no errors)" % name, not errs, str(errs[:3]))


def run_mutations():
    errs, warns = V.validate(PAPER, GOOD)
    check("valid synthetic goldens: 0 errors", not errs, "\n".join(errs[:10]))
    check("valid synthetic goldens: 0 warnings", not warns, "\n".join(warns[:10]))

    mutation("unknown question field", lambda g: g["questions"][0].update(bogus=1), "unknown field 'bogus'")
    mutation("missing question field", lambda g: g["questions"][0].pop("forbidden"), "missing field 'forbidden'")
    mutation("wrong type (cited_single str)", lambda g: g["questions"][0].update(cited_single="yes"), "wrong type")
    mutation("bool as int section_index", lambda g: g["questions"][0]["gold_locations"][0].update(section_index=True), "wrong type")
    mutation("unknown top-level field", lambda g: g.update(extra=1), "unknown field 'extra'")
    mutation("schema_version", lambda g: g.update(schema_version=2), "schema_version must be 1")
    mutation("paper id mismatch", lambda g: g.update(paper="2610.34887"), "does not match paper JSON id")
    mutation("wrong split for paper", lambda g: g.update(split="heldout"), "split must be 'dev'")
    mutation("question id wrong", lambda g: g["questions"][3].update(id="2611.32917-q09"), "id must be")
    mutation("question paper wrong", lambda g: g["questions"][3].update(paper="x"), "paper 'x' !=")
    mutation("question split differs", lambda g: g["questions"][3].update(split="heldout"), "!= file split")
    mutation("followup id wrong", lambda g: g["followups"][0].update(id="2611.32917-f09"), "id must be")
    mutation("only 24 questions", lambda g: g["questions"].pop(), "expected 25 questions")
    mutation("only 2 followups", lambda g: g["followups"].pop(), "expected 3 followups")
    mutation("category counts", lambda g: g["questions"][0].update(category="single_fact"), "category table_lookup: expected 5")
    mutation("unknown category", lambda g: g["questions"][0].update(category="trivia"), "unknown category")
    mutation("paper w/o appendix: counts", lambda g: None, "(paper has no appendix)",
             paper_fn=lambda p: [s.update(appendix=False) for s in p["sections"]])
    mutation("section_title mismatch", lambda g: g["questions"][0]["gold_locations"][0].update(section_title="3 Result"), "does not match sections[4].title")
    mutation("section_index out of range", lambda g: g["questions"][0]["gold_locations"][0].update(section_index=99), "out of range")
    mutation("quote not substring", lambda g: g["questions"][5]["gold_locations"][0].update(quote=PAPER["sections"][1]["text"][:30] + "X"), "not an exact substring")
    mutation("quote too short", lambda g: g["questions"][5]["gold_locations"][0].update(quote="Filler sentence."), "outside 20-400")
    mutation("quote too long", lambda g: g["questions"][24]["gold_locations"][0].update(quote=PAPER["sections"][6]["text"][-480:].strip()), "outside 20-400")
    mutation("quote padded with whitespace", lambda g: g["questions"][5]["gold_locations"][0].update(quote=" " + fact(5)), "leading/trailing whitespace")
    mutation("table label not in section", lambda g: g["questions"][0]["gold_locations"][0].update(table="Table 2"), "no caption line 'Table 2:'")
    mutation("bad table label", lambda g: g["questions"][0]["gold_locations"][0].update(table="tbl 1"), "table must be null or 'Table N'")
    mutation("table quote outside table rows", lambda g: g["questions"][0]["gold_locations"][0].update(quote=fact(16)), "not in the rows or caption of Table 1")
    mutation("table row but table null", lambda g: (cat_q(g, "method_why")["gold_locations"][0].update(
        section_index=4, section_title="3 Results", quote="Model = %s; Score = %s" % (BIRDS[0], val(0))),
        cat_q(g, "method_why").update(required=["%s points" % val(0)])),
        "table is null", kind="warn")
    mutation("adjacent tables: row in wrong table",
             lambda g: g["questions"][0].update(gold_locations=[loc(PAPER, 10, "Model = %s; Score = 91.1" % BIRDS[3], table="Table 4")], required=["91.1 points"]),
             "not in the rows or caption of Table 4")
    mutation("table_lookup without table", lambda g: g["questions"][0]["gold_locations"][0].update(table=None), "must name a table")
    mutation("invalid role", lambda g: g["questions"][5]["gold_locations"][0].update(role="main"), "role 'main' not in")
    mutation("no primary", lambda g: g["questions"][5]["gold_locations"][0].update(role="equivalent"), "exactly one 'primary'")
    mutation("two primaries", lambda g: g["questions"][5]["gold_locations"].append(loc(PAPER, 1, fact(6))), "exactly one 'primary'")
    mutation("part outside cross_section", lambda g: g["questions"][5]["gold_locations"][0].update(role="part"), "only for cross_section")
    mutation("duplicate location", lambda g: g["questions"][5]["gold_locations"].append(loc(PAPER, 1, fact(5), "equivalent")), "duplicate gold location")
    mutation("appendix_only location in main", lambda g: cat_q(g, "appendix_only")["gold_locations"].__setitem__(0, loc(PAPER, 2, fact(9))), "is not an appendix section")
    mutation("single_fact primary in appendix", lambda g: cat_q(g, "single_fact")["gold_locations"].__setitem__(0, loc(PAPER, 9, fact(17))), "must be in the main text")
    mutation("single_fact primary is a table", lambda g: cat_q(g, "single_fact")["gold_locations"][0].update(table="Table 1"), "must be prose")
    mutation("cross_section one part", lambda g: cat_q(g, "cross_section")["gold_locations"].pop(), "needs 2+ 'part'")
    mutation("cross_section parts same top-level", lambda g: cat_q(g, "cross_section")["gold_locations"].__setitem__(1, loc(PAPER, 3, "Implementation notes follow.", "part")), "different top-level sections")
    mutation("cross_section unnumbered inherits", lambda g: cat_q(g, "cross_section")["gold_locations"].__setitem__(1, loc(PAPER, 5, "Minor ablations changed little.", "part")) or cat_q(g, "cross_section")["gold_locations"].__setitem__(0, loc(PAPER, 4, fact(16), "part")), "different top-level sections")
    mutation("cross_section cited_single true", lambda g: cat_q(g, "cross_section").update(cited_single=True), "cited_single false")
    cs = lambda g: cat_q(g, "cross_section")
    mutation("cross_section part number missing", lambda g: cs(g)["gold_locations"][0].pop("part"), "needs an integer 'part'")
    mutation("cross_section duplicate part numbers", lambda g: cs(g)["gold_locations"][1].update(part=1), "distinct part numbers 1..2")
    mutation("cross_section part numbers not from 1", lambda g: cs(g)["gold_locations"][1].update(part=3), "distinct part numbers 1..2")
    mutation("cross_section primary forbidden", lambda g: cs(g)["gold_locations"][0].update(role="primary"), "must not have a 'primary'")
    mutation("cross_section equivalent unknown part",
             lambda g: cs(g)["gold_locations"].append(loc(PAPER, 3, "Implementation notes follow.", "equivalent", part=5)),
             "names part 5")
    mutation("cross_section equivalent without part",
             lambda g: cs(g)["gold_locations"].append(loc(PAPER, 3, "Implementation notes follow.", "equivalent")),
             "needs an integer 'part'")
    mutation("part field outside cross_section", lambda g: g["questions"][5]["gold_locations"][0].update(part=1), "only for cross_section locations")
    mutation("part field non-int", lambda g: cs(g)["gold_locations"][0].update(part="1"), "wrong type")
    mutation("followup parts scheme: bad numbers",
             lambda g: g["followups"][0]["turn2"].update(gold_locations=[
                 loc(PAPER, 2, fact(10), "part", part=1), loc(PAPER, 4, fact(16), "part", part=1)],
                 cited_single=False, required=["%s points" % val(10), "%s points" % val(16)]),
             "distinct part numbers")
    mutation("followup: part field without part role",
             lambda g: g["followups"][0]["turn2"]["gold_locations"][0].update(part=1), "only for cross_section locations")
    mutation("not_in_paper with locations", lambda g: cat_q(g, "not_in_paper")["gold_locations"].append(loc(PAPER, 1, fact(5))), "must have gold_locations []")
    mutation("not_in_paper cited_single", lambda g: cat_q(g, "not_in_paper").update(cited_single=True), "cited_single false")
    mutation("cited_single inconsistent", lambda g: g["questions"][5].update(cited_single=False), "cited_single must be true")
    mutation("answer_key 5 sentences", lambda g: g["questions"][0].update(answer_key="One. Two. Three. Four. Five."), "1-4 sentences")
    mutation("answer_key empty", lambda g: g["questions"][0].update(answer_key=""), "1-4 sentences")
    mutation("empty required", lambda g: g["questions"][0].update(required=[]), "'required' must not be empty")
    mutation("empty forbidden entry", lambda g: g["questions"][0].update(forbidden=[""]), "forbidden[0] must be a non-empty")
    mutation("partial_credit junk", lambda g: g["questions"][0].update(partial_credit="x"), "partial_credit must be exactly 'none'")
    mutation("required number not in quote", lambda g: g["questions"][0].update(required=["99.9 points"]), "required number 99.9")
    mutation("derived number needs note", lambda g: g["questions"][0].update(required=["99.9 points"], note="derived: sum of two cells"), "accepted as derived", kind="warn")
    mutation("sign flip caught", lambda g: g["questions"][0].update(required=["-%s points" % val(0)]), "required number -")
    mutation("too few paraphrased", lambda g: [q.update(paraphrased=False) for q in g["questions"]], "paraphrased=true questions")
    mutation("paraphrased in <3 categories",
             lambda g: [q.update(paraphrased=i < 6) for i, q in enumerate(g["questions"])],
             "span at least 3 categories")
    mutation("followup turn2 no locations", lambda g: g["followups"][0]["turn2"].update(gold_locations=[], cited_single=False), "turn2 needs gold_locations")
    mutation("followup turn2 unknown field", lambda g: g["followups"][0]["turn2"].update(paraphrased=True), "unknown field 'paraphrased'")
    mutation("followup turn2 == turn1", lambda g: g["followups"][0]["turn2"].update(question=g["followups"][0]["turn1"]["question"]), "identical to turn1")
    mutation("followup bad quote", lambda g: g["followups"][0]["turn2"]["gold_locations"][0].update(quote="nope nope nope nope nope"), "not an exact substring")
    mutation("exact duplicate question", lambda g: g["questions"][1].update(question=g["questions"][0]["question"]), "duplicate question text")

    # warnings
    mutation("warn: appendix number in main text",
             lambda g: None, "also appear in main-text sections", kind="warn",
             paper_fn=lambda p: p["sections"][0].update(text=p["sections"][0]["text"] + " Reached %s once." % val(13)))
    mutation("warn: equivalent section not listed",
             lambda g: None, "also contain all required numbers", kind="warn",
             paper_fn=lambda p: p["sections"][3].update(text=p["sections"][3]["text"] + " Again %s." % val(5)))
    mutation("warn: paraphrased but high overlap",
             lambda g: g["questions"][5].update(paraphrased=True, question="How many points did the %s variant of the %s encoder reach?" % (BIRDS[5], COLORS[5])),
             "paraphrased=true but", kind="warn")
    mutation("warn: near-duplicate questions",
             lambda g: g["questions"][1].update(question=g["questions"][0]["question"] + " Please."), "near-duplicate", kind="warn")
    mutation("warn: not_in_paper wording hint",
             lambda g: cat_q(g, "not_in_paper").update(question="Is this thing not mentioned in the paper at all?"), "hints that the answer is missing", kind="warn")
    mutation("warn: not_in_paper actually present",
             lambda g: cat_q(g, "not_in_paper").update(question="Variant encoder reached points suite held-out?"), "double-check the answer is really absent", kind="warn")


def run_review_tests():
    import warnings
    with open(os.path.join(HERE, "validate.py"), encoding="utf-8") as fh:
        src = fh.read()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            compile(src, "validate.py", "exec")
            ok = True
        except Exception as e:  # DeprecationWarning/SyntaxWarning for bad escapes
            ok = False
            print(e)
    check("validate.py compiles with warnings as errors (no invalid escapes)", ok)

    q = lambda g, i=0: g["questions"][i]
    # 1. equivalents and parts
    mutation("equivalent holds none of the required numbers",
             lambda g: q(g, 5)["gold_locations"].append(loc(PAPER, 3, "Implementation notes follow.", "equivalent")),
             "holds none of the required numbers")
    mutation("equivalent without numbers excused by note",
             lambda g: (q(g, 5)["gold_locations"].append(loc(PAPER, 3, "Implementation notes follow.", "equivalent")),
                        q(g, 5).update(note="Derived: the equivalent restates it in words.")),
             "accepted because of note", kind="warn")
    mutation("equivalent with weak note still errors",
             lambda g: (q(g, 5)["gold_locations"].append(loc(PAPER, 3, "Implementation notes follow.", "equivalent")),
                        q(g, 5).update(note="see paper")),
             "holds none of the required numbers")
    mutation("equivalent holds only some numbers",
             lambda g: q(g, 5).update(required=["%s points" % val(5), "%s points" % val(6)],
                                      gold_locations=[loc(PAPER, 1, fact(5) + "\n\n" + fact(6)),
                                                      loc(PAPER, 3, fact(5), "equivalent")]),
             "holds only some of the required numbers", kind="warn",
             paper_fn=lambda p: p["sections"][3].update(text=p["sections"][3]["text"] + " " + fact(5)))
    mutation("cross_section equivalent for the wrong part",
             lambda g: cat_q(g, "cross_section")["gold_locations"].append(
                 loc(PAPER, 3, "Implementation notes follow.", "equivalent", part=1)),
             "holds none of the required numbers")
    # 2. crowded table row
    row = "Model = %s; Score = %s; Latency = %s; P = 1.5; R = 2.5" % (BIRDS[0], val(0), lat(0))

    def crowd(p):
        t = p["sections"][4]["text"]
        old = "- Model = %s; Score = %s; Latency = %s" % (BIRDS[0], val(0), lat(0))
        assert old in t
        p["sections"][4]["text"] = t.replace(old, "- " + row)
    mutation("table row with several other numbers",
             lambda g: g["questions"][0]["gold_locations"][0].update(quote=row),
             "matched column(s): ['Score']", kind="warn", paper_fn=crowd)
    # 3. forbidden contains the required number
    mutation("forbidden contains all required numbers",
             lambda g: q(g, 0).update(forbidden=["It reached %s points exactly." % val(0)]),
             "could trip it", kind="warn")
    # 5. notes
    mutation("note too short", lambda g: q(g, 0).update(required=["99.9 points"], note="derived"), "required number 99.9")
    mutation("note without derivation word", lambda g: q(g, 0).update(required=["99.9 points"], note="this number looks right to me"), "required number 99.9")
    mutation("note derived, long enough", lambda g: q(g, 0).update(required=["99.9 points"], note="Computed as the difference of two cells."),
             "accepted as derived", kind="warn")
    # 6. follow-up collisions
    mutation("followup turn2 collision warning", lambda g: None, "also contain all required numbers", kind="warn",
             paper_fn=lambda p: p["sections"][3].update(text=p["sections"][3]["text"] + " Again " + fact(10)))
    check("followup collision warning is attributed to turn2",
          any("f01.turn2" in w and "also contain" in w
              for w in V.validate(_with(lambda p: p["sections"][3].update(
                  text=p["sections"][3]["text"] + " " + fact(10))), GOOD)[1]))


def run_equivalent_tests():
    def dup_paper(p):  # the part-2 fact is also stated in section 6, a third top-level section
        p["sections"][6]["text"] += " " + fact(16)
    g = copy.deepcopy(GOOD)
    q = cat_q(g, "cross_section")
    errs, warns = V.validate(_with(dup_paper), g)
    check("cross_section: unlisted duplicate warns per part",
          any("of part 2" in w for w in warns) and not errs, str((errs, warns)))
    for q in g["questions"]:
        if q["category"] == "cross_section":
            q["gold_locations"].append(loc(PAPER, 6, fact(16), "equivalent", part=2))
    errs, warns = V.validate(_with(dup_paper), g)
    check("cross_section: listed equivalent is valid and silences warning", not errs and not warns, str((errs, warns)))
    # follow-up turn2 may use the parts scheme, with an equivalent
    g = copy.deepcopy(GOOD)
    g["followups"][0]["turn2"].update(
        gold_locations=[loc(PAPER, 2, fact(10), "part", part=1), loc(PAPER, 4, fact(16), "part", part=2),
                        loc(PAPER, 6, fact(16), "equivalent", part=2)],
        cited_single=False, required=["%s points" % val(10), "%s points" % val(16)])
    errs, _ = V.validate(_with(dup_paper), g)
    check("followup turn2: parts scheme with equivalent is valid", not errs, str(errs))
    # equivalent for a non-numeric part (river content is invented)
    depth = "The Alder river gauge recorded a depth of 4.8 metres at the upper station."
    source = "The Alder river is fed mostly by snowmelt from the northern ridge."
    reworded = "Snowmelt from the northern ridge is the main supply of the Alder river."
    flow = "The Alder river gauge recorded a flow of 31.5 cubic metres per second at the lower station."

    def river_paper(p):
        p["sections"][1]["text"] += "\n\n" + depth
        p["sections"][4]["text"] += "\n\n" + source + "\n\n" + flow
        p["sections"][3]["text"] = reworded + " " + p["sections"][3]["text"]

    def river_item(parts, extra, required):
        g = copy.deepcopy(GOOD)
        q = cat_q(g, "cross_section")
        q["required"] = required
        q["gold_locations"] = [loc(PAPER, 1, parts[0], "part", part=1),
                               loc(PAPER, 4, parts[1], "part", part=2)] + extra
        return g

    def river_run(g):
        p = _with(river_paper)
        return V.validate(p, g)

    def river_locs(g):
        return cat_q(g, "cross_section")["gold_locations"]

    new_warn = "replaces part 2, whose own quote holds none of the required numbers"
    g = river_item([depth, source], [loc(PAPER, 3, reworded, "equivalent", part=2)], ["4.8 metres"])
    errs, warns = river_run(g)
    check("equivalent for non-numeric part: 0 errors, no note", not errs, str(errs))
    check("equivalent for non-numeric part: gives the new warning", any(new_warn in w for w in warns), str(warns))
    # a numeric part's equivalent that lacks that part's number is still an error
    g = river_item([depth, flow], [loc(PAPER, 3, reworded, "equivalent", part=2)], ["4.8 metres", "31.5 cubic metres"])
    errs, warns = river_run(g)
    check("equivalent for numeric part without its number: still an error",
          any("holds none of the required numbers ['31.5']" in e for e in errs), str((errs, warns)))
    check("equivalent for numeric part: no new warning", not any(new_warn in w for w in warns), str(warns))
    # a role=part quote with none of the required numbers keeps the old warning
    g = river_item([depth, source], [], ["4.8 metres"])
    errs, warns = river_run(g)
    check("part without required numbers: old warning kept",
          not errs and any("part in sections[4] holds none of the required numbers ['4.8']" in w
                           and "a part may carry a non-numeric fact" in w for w in warns), str((errs, warns)))
    c = V.collision_numbers
    check("collision: bare year ignored", c("published in 2024") == set())
    check("collision: year with decimals kept", c("2024.5 points") == {"2024.5"})
    check("collision: model-name digits ignored", c("Sensor-5.5 was best") == set() and c("Zeta3 was best") == set())
    check("collision: other numbers kept next to a model name", c("Sensor-5.5 scored 61.4%") == {"61.4"})
    # an equivalent can make one top-level section cover every part
    def with_equiv(sec, extra_text=None):
        g = copy.deepcopy(GOOD)
        cat_q(g, "cross_section")["gold_locations"].append(loc(PAPER, sec, fact(15), "equivalent", part=1))
        p = _with(lambda p: p["sections"][sec].update(text=p["sections"][sec]["text"] + " " + fact(15)))
        return V.validate(p, g)
    one_section = "covers every part"
    errs, warns = with_equiv(4)  # same top-level section as part 2 (section 4)
    check("cross_section: equivalent in a part's section -> one section answers it",
          any(one_section in e for e in errs), str((errs, warns)))
    errs, warns = with_equiv(6)  # a third section
    check("cross_section: equivalent in a third section is fine", not any(one_section in e for e in errs), str(errs))
    errs, _ = V.validate(PAPER, GOOD)
    check("cross_section: baseline has 0 errors", not errs, str(errs))


def _with(fn):
    p = copy.deepcopy(PAPER)
    fn(p)
    return p


def build_long(paper_id="2607.27584"):
    """The long set on the same synthetic paper: (paper, goldens)."""
    p = copy.deepcopy(PAPER)
    p["id"] = paper_id
    p["sections"][8]["text"] += "\n\nFigure 1: Scores of the variants over the training steps."
    qs = []

    def add(cat, locs, i, **over):
        q = question(p, len(qs) + 1, cat, len(qs) in (0, 2, 4, 6), locs, i)
        q.update(id="%s-q%02d" % (paper_id, len(qs) + 1), paper=paper_id, **over)
        qs.append(q)

    def two(a, b, idx_a=2, idx_b=4):
        return [loc(p, idx_a, fact(a), "part", part=1), loc(p, idx_b, fact(b), "part", part=2)]

    for i in (5, 6):
        add("single_fact", [loc(p, 1, fact(i))], i)
    for i in (0, 1):
        add("table_lookup", [loc(p, 4, "Model = %s; Score = %s" % (BIRDS[i], val(i)), table="Table 1")], i)
    for i in (9, 10):
        add("method_why", [loc(p, 2, fact(i))], i)
    for i, (a, b) in enumerate(((15, 16), (11, 17))):
        add("cross_section", two(a, b, 2, 4 if i == 0 else 9), a, required=["%s points" % val(a), "%s points" % val(b)])
    qs[-1]["question"] = "Which of the %s and %s systems scored higher, and by how much?" % (BIRDS[11], BIRDS[17])
    add("appendix_only", [loc(p, 7, fact(13))], 13)
    add("not_in_paper", [], 18, required=["States the paper does not report this."], cited_single=False,
        question="What was the %s %s ratio for the %s model?" % (SHAPES[18], FRUITS[18], BIRDS[18]))
    for i in (19, 20):
        add("figure", [loc(p, 8, "Figure 1: Scores of the variants over the training steps.")], i,
            required=["about %s points" % val(i)], note="Read the height of the %s bar." % BIRDS[i])
    for i, (a, b) in enumerate(((21, 22), (12, 14))):
        # both parts in one section: an explanation need not reach across the paper
        add("explain", two(a, b, 6, 6) if i == 0 else two(a, b, 2, 7), a, required=["Says what the variant does."])
    qs[-1]["question"] = "Walk me through how the %s and %s runs differ." % (FRUITS[12], FRUITS[14])
    add("multi", two(22, 8, 6, 1), 22,
        required=["Part A: %s points" % val(22), "Part B: %s points" % val(8)],
        question="Two things: the %s score, and also the %s one?" % (BIRDS[22], BIRDS[8]))
    return p, {"schema_version": 1, "paper": paper_id, "split": V.LONG_SPLITS[paper_id],
               "questions": qs, "followups": []}


def run_long_tests():
    paper, good = build_long()
    errs, warns = V.validate(paper, good)
    check("long set: valid goldens, 0 errors", not errs, "\n".join(errs[:10]))

    def bad(name, fn, expect):
        g = copy.deepcopy(good)
        fn(g)
        errs, _ = V.validate(paper, g)
        check("long: %-38s -> %r" % (name, expect), any(expect in e for e in errs), str(errs[:3]))

    bad("14 questions", lambda g: g["questions"].pop(), "expected 15 questions")
    bad("a followup", lambda g: g["followups"].append(GOOD["followups"][0]), "expected 0 followups")
    bad("short-set category", lambda g: cat_q(g, "figure").update(category="critique"), "unknown category")
    bad("counts", lambda g: cat_q(g, "figure").update(category="explain"), "category figure: expected 2")
    bad("wrong split", lambda g: g.update(split="heldout"), "split must be 'dev'")
    bad("figure without note", lambda g: cat_q(g, "figure").pop("note"), "figure needs a 'note'")
    bad("figure not on a caption",
        lambda g: cat_q(g, "figure")["gold_locations"][0].update(section_index=1, section_title=paper["sections"][1]["title"],
                                                                 quote=fact(5)), "figure's caption")
    bad("explain with one part", lambda g: cat_q(g, "explain")["gold_locations"].pop(), "explain needs 2+ 'part'")
    bad("explain with no mistakes", lambda g: cat_q(g, "explain").update(forbidden=[]), "'forbidden' must not be empty")
    bad("multi point without its part", lambda g: cat_q(g, "multi")["required"].__setitem__(1, "%s points" % val(8)),
        "multi: every required entry")
    bad("multi part without a point", lambda g: cat_q(g, "multi")["required"].pop(), "multi: every required entry")
    bad("multi with its parts swapped",
        lambda g: cat_q(g, "multi").update(required=["Part A: %s points" % val(8), "Part B: %s points" % val(22)]),
        "quoted only for another part")
    for caption in ("Figure 3: Loss.", "Fig. 3. Loss.", "Fig 2: Loss.", "FIGURE 2: LOSS.", "Figure A.1: Loss.",
                    "Figure S3: Loss.", "Figure 3 | Loss.", "(a) (b) Figure 3: Loss."):
        check("long: caption accepted %r" % caption, bool(V._CAPTION.match(caption)))
    for prose in ("As Figure 3 shows, the loss falls quickly.", "Figure 3 shows the loss.",
                  "The loss is in Figure 3."):
        check("long: not a caption %r" % prose, not V._CAPTION.match(prose))
    bad("cross_section in one section",
        lambda g: cat_q(g, "cross_section")["gold_locations"].__setitem__(
            1, loc(paper, 3, "Implementation notes follow.", "part", part=2)), "different top-level sections")
    g = copy.deepcopy(GOOD)
    g["questions"][0]["category"] = "figure"
    check("short set still refuses a long category",
          any("unknown category" in e for e in V.validate(PAPER, g)[0]))


def run_number_tests():
    f = V.extract_numbers
    cases = [
        ("2,718 $\\times$ more", {"2718"}),
        ("Delta = $-$ 4.2", {"-4.2"}),
        ("drop of −4.2 points", {"-4.2"}),
        ("($+$3.7)", {"3.7"}),
        ("$61.4\\%$ to $88.3\\%$", {"61.4", "88.3"}),
        ("12.5–47.3%", {"12.5", "47.3"}),
        ("RX-200 Mini", {"200"}),
        ("10-20 items", {"10", "20"}),
        ("cost $263 vs. $0.07", {"263", "0.07"}),
        ("\\text{0.25}", {"0.25"}),
        ("up .5 pts", {"0.5"}),
        ("5 - 3 = 2", {"5", "3", "2"}),
        ("accuracy 75%-5", {"75", "5"}),
        ("score +/-2 and \u00b13", {"2", "3"}),
        ("gap \u20134.2 points", {"-4.2"}),
        ("range 12.5\u201347.3", {"12.5", "47.3"}),
        ("took 1,2345 and 12,5", {"1", "2345", "12", "5"}),
        ("gain ($-$4.2)", {"-4.2"}),
        ("a \u2212 b = 3", {"3"}),
    ]
    for text, want in cases:
        check("numbers %-28r" % text, f(text) == want, "got %s want %s" % (sorted(f(text)), sorted(want)))
    check("75% differs from 0.75", f("75%") != f("0.75"))


def run_freeze_tests():
    ids = sorted(V.SPLITS)

    def fill(d, names):
        for n in names:
            with open(os.path.join(d, n), "w") as fh:
                fh.write('{"n": "%s"}' % n)
    with tempfile.TemporaryDirectory() as d:
        fill(d, [i + ".json" for i in ids])
        check("freeze: writes manifest", FZ.main(["--dir", d]) == 0)
        check("freeze: refuses to overwrite manifest", FZ.main(["--dir", d]) == 2)
        check("freeze: --force re-freezes", FZ.main(["--dir", d, "--force"]) == 0)
        check("freeze: --check passes unchanged", FZ.main(["--dir", d, "--check"]) == 0)
        with open(os.path.join(d, ids[0] + ".json"), "a") as fh:
            fh.write(" ")
        check("freeze: --check catches edit", FZ.main(["--dir", d, "--check"]) == 1)
        FZ.main(["--dir", d, "--force"])
        fill(d, ["notes.txt"])
        check("freeze: --check catches uncovered non-json file", FZ.main(["--dir", d, "--check"]) == 1)
        os.remove(os.path.join(d, "notes.txt"))
        os.mkdir(os.path.join(d, "sub"))
        check("freeze: --check rejects a directory", FZ.main(["--dir", d, "--check"]) == 1)
        os.rmdir(os.path.join(d, "sub"))
        os.remove(os.path.join(d, ids[1] + ".json"))
        check("freeze: --check catches deletion", FZ.main(["--dir", d, "--check"]) == 1)
    with tempfile.TemporaryDirectory() as d:
        fill(d, [i + ".json" for i in ids[:4]])
        FZ.main(["--dir", d])
        check("freeze: --check requires all 5 papers", FZ.main(["--dir", d, "--check"]) == 1)
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as outside:
        fill(d, [i + ".json" for i in ids])
        target = os.path.join(outside, "target.txt")
        os.symlink(target, os.path.join(d, FZ.MANIFEST))
        check("freeze: write refuses a symlinked manifest", FZ.main(["--dir", d, "--force"]) == 1)
        check("freeze: symlink target not created by write", not os.path.exists(target))
        with open(target, "w") as fh:
            fh.write("untouched")
        check("freeze: --check refuses a symlinked manifest", FZ.main(["--dir", d, "--check"]) == 1)
        check("freeze: write over existing symlink target leaves it unchanged",
              FZ.main(["--dir", d, "--force"]) == 1 and open(target).read() == "untouched")


def dump(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def run_cli_test():
    with tempfile.TemporaryDirectory() as d:
        pp, gp = os.path.join(d, "paper.json"), os.path.join(d, "g.json")
        dump(PAPER, pp)
        dump(GOOD, gp)
        check("cli: valid file exits 0", V.main(["--paper", pp, gp]) == 0)
        bad = copy.deepcopy(GOOD)
        bad["schema_version"] = 7
        dump(bad, gp)
        check("cli: invalid file exits 1", V.main(["--paper", pp, gp]) == 1)
        with open(gp, "w") as fh:
            fh.write("{not json")
        check("cli: unparsable goldens exits 1", V.main(["--paper", pp, gp]) == 1)


def run_real_papers():
    root = os.path.abspath(os.path.join(HERE, "..", "..", "papers"))
    ids = sorted(V.SPLITS)
    if not os.path.isdir(root):
        print("skip real papers: %s not found" % root)
        return
    for pid in ids:
        path = os.path.join(root, pid + ".json")
        if not os.path.exists(path):
            print("skip %s: missing" % pid)
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            p = V.load_paper(d)
            ok = len(p.keys) == len(p.sections)
        except Exception as e:  # report, don't crash the run
            check("real paper %s parses" % pid, False, repr(e))
            continue
        groups = []
        for i, k in enumerate(p.keys):
            if not groups or groups[-1][0] != k:
                groups.append([k, i, 0])
            groups[-1][2] += 1
        check("real paper %s parses (%d sections, %d top-level groups, appendix=%s)" %
              (pid, len(p.sections), len(groups), p.has_appendix), ok)
        odd = [(k, i, n, p.sections[i]["title"]) for k, i, n in groups if k.startswith("U:")]
        for k, i, n, t in odd:
            print("     oddity %s: group starts at sections[%d] %r (%d sections), no numbered parent" % (pid, i, t, n))
        # unnumbered headings stuck under a numbered group in a different main/appendix state would show as U:


if __name__ == "__main__":
    run_number_tests()
    run_mutations()
    run_equivalent_tests()
    run_review_tests()
    run_long_tests()
    run_freeze_tests()
    run_cli_test()
    run_real_papers()
    print("\n%s" % ("ALL PASSED" if not failures else "%d FAILED: %s" % (len(failures), failures)))
    sys.exit(1 if failures else 0)
