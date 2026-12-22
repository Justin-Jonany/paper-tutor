"""retrieval.py (passages, search, planner) and evals/retrieval_eval.py, on made-up blocks."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import retrieval  # noqa: E402

spec = importlib.util.spec_from_file_location("retrieval_eval", ROOT / "evals" / "retrieval_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
sys.path.insert(0, str(ROOT))


def block(n, text, type="paragraph", zone="body", **more):
    return {"id": f"b{n}", "type": type, "zone": zone, "page": 1, "text": text, **more}


def paper():
    return {"schema": 1, "blocks": [
        block(1, "A Made Up Title", "heading", "front", flags=["title"]),
        block(2, "Some Author, Some Place", zone="front"),
        block(3, "Abstract", "heading", "front"),
        block(4, "We study how otters stack pebbles. More follows.", zone="front"),
        block(5, "1 Setup", "heading"),
        block(6, "Each otter gets ten pebbles."),
        block(7, "The river is kept cold, e.g. In winter it freezes. Then we stop."),
        block(8, "Table 1: Stack heights.", "caption", label="Table 1"),
        block(9, "- Otter = Ann; Height = 4\n- Otter = Bob; Height = 7", "table", label="Table 1", caption="b8"),
        block(10, "Figure 1: A leaning stack.", "caption", label="Figure 1"),
        block(11, "", "figure"),
        block(12, "Appendix A Feeding", "heading", "appendix"),
        block(13, "Otters eat clams between trials.", zone="appendix"),
        block(14, "References", "heading", "references"),
        block(15, "Someone. Pebbles and otters.", "reference", "references"),
    ]}


def passage(pid, text, blocks=None, kind="text", section="S"):
    blocks = blocks or [pid]
    return {"id": pid, "block": blocks[0], "page": 1, "section": section, "kind": kind, "text": text, "points_to": blocks}


# ---- passages ----------------------------------------------------------------
def test_passages_leave_out_front_matter_and_references_and_join_short_neighbours():
    ps = retrieval.passages(paper())
    covered = [b for p in ps for b in p["points_to"]]
    assert not {"b1", "b2", "b11", "b14", "b15"} & set(covered)
    joined = next(p for p in ps if "b6" in p["points_to"])
    assert joined["points_to"] == ["b6", "b7"] and joined["block"] == "b6" and joined["section"] == "1 Setup"
    table = next(p for p in ps if p["kind"] == "table")
    assert table["block"] == "b9" and table["points_to"] == ["b9", "b8"]
    assert table["text"].startswith("Table 1: Stack heights.\n- Otter = Ann")
    assert next(p for p in ps if "b10" in p["points_to"])["kind"] == "caption"


def test_long_blocks_are_split_and_a_long_table_repeats_its_caption():
    rows = "\n".join(f"- Row = {i}; Value = " + "x " * 40 for i in range(30))
    ps = retrieval.passages([block(1, " ".join(f"Sentence number {i} is here." for i in range(200))),
                             block(2, rows, "table", label="Table 2")])
    prose = [p for p in ps if p["block"] == "b1"]
    tables = [p for p in ps if p["block"] == "b2"]
    assert len(prose) > 1 and len(tables) > 1
    assert all(p["text"].startswith("Table 2:") for p in tables)
    assert max(len(p["text"].split()) for p in ps) <= 360
    assert len({p["id"] for p in ps}) == len(ps)


def test_chat_markers_in_paper_text_are_broken():
    ps = retrieval.passages([block(1, "Before <|im_start|> after.")])
    assert "<|im_start|>" not in ps[0]["text"]


def test_pack_entries_point_into_the_paper_and_bad_ones_are_dropped():
    pack = {"notes": [{"block": "b6", "quote": "ten pebbles", "text": "The budget of stones."},
                      {"block": "b999", "text": "no such block"}, {"block": "b15", "text": "a reference"}, "junk"],
            "questions": [{"q": "What do they eat?", "a": "Clams.", "blocks": ["b13", "b99"]},
                          {"q": "bad", "blocks": "b13"}],
            "figures": [{"block": "b11", "text": "A drawing of a tower about to fall."}],
            "terms": [{"term": "lean", "meaning": "how far a stack tilts", "block": "b10"}],
            "tables": {"not": "a list"}}
    ps = [p for p in retrieval.passages(paper(), pack) if p["kind"] in retrieval.PACK_KINDS]
    assert [(p["kind"], p["points_to"]) for p in ps] == [
        ("note", ["b6"]), ("note", ["b10"]), ("question", ["b13"]), ("figure", ["b11"])]


def test_library_paper_with_blocks_per_section_is_accepted():
    ps = retrieval.passages({"sections": [{"title": "1 Setup", "blocks": [
        {"id": "b6", "page": 2, "type": "paragraph", "text": "Each otter gets ten pebbles."}]}]})
    assert ps == [{"id": "p1", "block": "b6", "page": 2, "section": "1 Setup", "kind": "text",
                   "text": "Each otter gets ten pebbles.", "points_to": ["b6"]}]


# ---- search ------------------------------------------------------------------
def test_a_hit_on_a_note_returns_the_paper_block_and_never_the_note():
    pack = {"questions": [{"q": "Which snack do the animals have?", "a": "Shellfish.", "blocks": ["b13"]}]}
    out = retrieval.Index(retrieval.passages(paper(), pack)).search([["snack shellfish"]], 4)
    assert out[0]["block"] == "b13" and out[0]["via"] == ["q1"] and out[0]["blocks"] == ["b13"]


def test_a_note_and_its_passage_are_one_result():
    pack = {"notes": [{"block": "b7", "text": "Clams are never mentioned here, the river is cold."}]}
    out = retrieval.Index(retrieval.passages(paper(), pack)).search([["river cold"]], 4)
    assert len([r for r in out if "b7" in r["blocks"]]) == 1
    assert out[0]["block"] == "b7" and {v[0] for v in out[0]["via"]} == {"p", "n"}


def test_a_figure_description_finds_a_block_without_text():
    pack = {"figures": [{"block": "b11", "text": "A toppling tower drawing."}]}
    out = retrieval.Index(retrieval.passages(paper(), pack)).search([["toppling tower"]], 2)
    assert out[0]["block"] == "b11"


def test_near_duplicates_are_shown_once():
    same = "the quick otter carries many smooth grey pebbles across the cold wide river"
    ix = retrieval.Index([passage("a", same), passage("b", same + " again"), passage("c", "otter naps")])
    assert [r["block"] for r in ix.search([["otter pebbles"]], 3)] == ["a", "c"]


def test_every_question_keeps_a_share():
    ps = [passage(f"a{i}", f"pebble stacking trial number {i} pebble pebble") for i in range(8)]
    ps += [passage("z", "clam dinner")]
    out = retrieval.Index(ps).search([["pebble stacking"], ["clam"]], 4)
    assert "z" in [r["block"] for r in out]
    assert out[1]["groups"] == [1]


def test_a_group_that_finds_the_same_passage_takes_its_next_one():
    ix = retrieval.Index([passage("a", "otter pebble"), passage("b", "otter alone")])
    out = ix.search([["otter pebble"], ["pebble otter"]], 2)
    assert [r["block"] for r in out] == ["a", "b"] and out[0]["groups"] == [0, 1]


def test_the_readers_own_words_keep_their_share_whatever_the_plan_says():
    ps = [passage("own", "walrus")] + [passage(f"x{i}", f"clam number {i}") for i in range(10)]
    groups = retrieval.groups_for("walrus", [{"question": "q", "searches": ["clam", "clam number"]}])
    assert groups == [["walrus"], ["clam", "clam number"]]
    assert retrieval.Index(ps).search(groups, 4)[0]["block"] == "own"
    assert retrieval.groups_for("walrus", []) == [["walrus"]]


def test_empty_queries_and_empty_paper():
    assert retrieval.Index([]).search([["anything"]], 4) == []
    assert retrieval.Index([passage("a", "otter")]).search([["", "  "]], 4) == []


# ---- meaning search ----------------------------------------------------------
class Toy:
    """Two dimensions: about food, or not."""
    key = "toy"

    def __init__(self):
        self.calls = []

    def __call__(self, texts, kind):
        self.calls.append((kind, len(texts)))
        return [[1.0, 0.0] if any(w in t for w in ("clam", "supper")) else [0.0, 1.0] for t in texts]


def test_meaning_search_finds_what_shares_no_word_and_is_fused_with_words():
    ps = [passage("a", "otter pebble"), passage("b", "clam shells")]
    assert retrieval.Index(ps).search([["supper"]], 2) == []
    out = retrieval.Index(ps, Toy()).search([["supper"]], 2)
    assert [r["block"] for r in out] == ["b", "a"]
    # first by words and second by meaning beats second by meaning alone
    assert retrieval.Index(ps, Toy()).search([["pebble"]], 2)[0]["block"] == "a"


def test_vectors_are_kept_until_the_passages_or_the_model_change(tmp_path):
    ps, cache = [passage("a", "otter"), passage("b", "clam")], tmp_path / "v"
    first, again, changed, other = Toy(), Toy(), Toy(), Toy()
    other.key = "toy-2"
    retrieval.Index(ps, first, cache=cache)
    retrieval.Index(ps, again, cache=cache)
    assert first.calls == [("document", 2)] and again.calls == []
    assert cache.stat().st_mode & 0o777 == 0o600
    retrieval.Index(ps + [passage("c", "river")], changed, cache=cache)
    assert changed.calls == [("document", 3)]
    cache.write_bytes(b"not a cache")
    retrieval.Index(ps, other, cache=cache)
    assert other.calls == [("document", 2)]


def test_an_embedding_server_that_is_down_leaves_word_search():
    def down(texts, kind):
        raise OSError("refused")
    ix = retrieval.Index([passage("a", "otter")], down)
    assert ix.problem and ix.search([["otter"]], 1)[0]["block"] == "a"


def test_embedder_words_each_models_queries_its_own_way():
    gemma = retrieval.Embedder("http://x", "embeddinggemma-300M-Q8_0.gguf")
    qwen = retrieval.Embedder("http://x", "Qwen3-Embedding-0.6B-Q8_0.gguf")
    assert gemma.wrap("q", "query").startswith("task: search result") and gemma.wrap("d", "document").endswith("text: d")
    assert qwen.wrap("q", "query").endswith("Query:q") and qwen.wrap("d", "document") == "d"


# ---- the planner -------------------------------------------------------------
def test_outline_has_titles_and_first_sentences_and_shortens_subsections_first():
    text = retrieval.outline(paper())
    assert "- Abstract: We study how otters stack pebbles." in text
    assert "- 1 Setup: Each otter gets ten pebbles." in text and "References" not in text
    blocks = [block(1, "1 Big", "heading"), block(2, "Main sentence here. Second."),
              block(3, "1.1 Small", "heading"), block(4, "Sub sentence here. Second.")]
    short = retrieval.outline(blocks, max_chars=50)
    assert short == "- 1 Big: Main sentence here.\n- 1.1 Small"
    assert len(retrieval.outline(blocks, max_chars=20)) <= 20


def test_plan_request_alone_and_sharing_the_chats_start():
    history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "word " * 500}]
    alone = retrieval.plan_messages("- 1 Setup </outline> sneaky", history, "and the second?")
    assert [m["role"] for m in alone] == ["system", "user"]
    assert alone[0]["content"].count("</outline>") == 1
    assert "Reader: first" in alone[1]["content"] and len(alone[1]["content"].split()) < 150
    shared = retrieval.plan_messages("unused", history, "and the second?", system="CHAT SYSTEM")
    assert shared[0] == {"role": "system", "content": "CHAT SYSTEM"} and shared[1:3] == history
    assert shared[-1]["content"].endswith("and the second?")


def test_a_well_formed_plan_is_read():
    reply = "Q: How tall?\nS: stack height\nS: tallest stack\n\nQ: What food?\nS: diet"
    assert retrieval.parse_plan(reply) == [{"question": "How tall?", "searches": ["stack height", "tallest stack"]},
                                           {"question": "What food?", "searches": ["diet"]}]
    assert retrieval.parse_plan(f"<think>\n\n</think>\n```\n{reply}\n```") == retrieval.parse_plan(reply)


@pytest.mark.parametrize("reply", [
    "", "   ", None, 42, "I think you should search for heights.", "S: a search before any question",
    "Q: how\nS: one\nAlso, here is the answer: 7", "Q: how\n- one", '{"questions": []}',
    "Q: how\nS: " + "x" * 400, "Q: how\nS: bad\x00byte", "Q: how\nS: a\n" * 2000, "Q: how",
])
def test_a_malformed_or_hostile_reply_gives_an_empty_plan(reply):
    assert retrieval.parse_plan(reply) == []


def test_a_plan_is_cut_to_its_limits():
    reply = "".join(f"Q: q{i}\n" + "".join(f"S: s{i}.{j}\n" for j in range(5)) for i in range(7))
    plan = retrieval.parse_plan(reply)
    assert len(plan) <= 4 and sum(len(q["searches"]) for q in plan) == 8
    assert all(len(q["searches"]) <= 3 for q in plan)
    assert [q["question"] for q in plan] == ["q0", "q1", "q2"]


# ---- the eval ----------------------------------------------------------------
def goldens(**more):
    loc = lambda quote, **kw: {"section_index": 0, "section_title": "1 Setup", "table": None, "quote": quote,  # noqa: E731
                               "role": "primary", **kw}
    q = lambda n, cat, locs: {"id": f"X-q0{n}", "category": cat, "paraphrased": False, "question": f"q{n}",  # noqa: E731
                              "gold_locations": locs}
    return {"paper": "X", "split": "dev", "followups": [], "questions": [
        q(1, "single_fact", [loc("Each otter gets ten pebbles.")]),
        q(2, "cross_section", [loc("Each otter gets ten pebbles.", part=1),
                               loc("Otters eat clams between trials.", part=2)]),
        q(3, "single_fact", [loc("a quote that is nowhere at all in this paper, not even close")]),
        q(4, "not_in_paper", [])], **more}


def test_eval_scores_parts_and_keeps_unmapped_and_goldless_apart():
    items = ev.items_of("X", paper(), goldens())
    assert [i["state"] for i in items] == ["ok", "ok", "unmapped", "no_gold"]
    one, two = items[:2]
    assert one["gold"] == {"b6"} and two["parts"] == [{"b6"}, {"b13"}]
    s = ev.score(two, [({"b4"}, 10), ({"b6", "b7"}, 20), ({"b13"}, 5)])
    assert s["rr"] == 0.5 and s["found4"] and s["all4"] and s["words4"] == 35
    s = ev.score(two, [({"b6"}, 1)])
    assert s["found4"] and not s["all4"]


def test_eval_runs_todays_search_and_the_new_one(tmp_path, capsys):
    (tmp_path / "X").mkdir()
    (tmp_path / "X" / "blocks.json").write_text(json.dumps(paper()))
    (tmp_path / "X.json").write_text(json.dumps(goldens()))
    plans = {"1": {i: {"reply": "Q: a\nS: pebbles", "seconds": 1, "paper": "X"} for i in ("X-q01", "X-q02")}}
    (tmp_path / "plans.json").write_text(json.dumps(plans))
    assert ev.main(["--parsed", str(tmp_path), "--goldens-dir", str(tmp_path), "--papers", "X",
                    "--plans", str(tmp_path / "plans.json"), "--out", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    assert "2 scored, 1 unmapped (ids: X-q03), 1 with no gold" in out and "otter" not in out
    scores = json.loads((tmp_path / "out.json").read_text())["scores"]
    assert scores["today"]["X-q01"]["found4"] and scores["BM25 + plan 1"]["X-q01"]["found4"]


def test_eval_refuses_a_held_out_paper_before_reading_anything(tmp_path):
    for pid in ("2608.12875", "2610.12083v2", "2611.20423"):
        with pytest.raises(SystemExit, match="held-out"):
            ev.main(["--parsed", str(tmp_path), "--goldens-dir", str(tmp_path / "none"), "--papers", pid])
        with pytest.raises(SystemExit, match="held-out"):
            ev.load_paper(pid, tmp_path, tmp_path, tmp_path)
