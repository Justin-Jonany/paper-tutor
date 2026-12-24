#!/usr/bin/env python3
"""How often is a gold passage among the first search results? Retrieval alone: no answering model, no judge.

    uv run python evals/retrieval_eval.py --parsed DIR                      # today's search and the new one
    ... --embed-url http://127.0.0.1:8302 --embed-model FILE.gguf           # add meaning search

Short and long papers are reported apart. DIR holds <paper id>/blocks.json (made from papers/<id>.pdf when it is missing). Only dev papers: a held-out id is
refused before any file is opened. Output has ids and counts, never question or answer text.

Found@k: a gold block is in one of the first k results (a passage, or for today's search a chunk; the word columns
say how much text those k results are, since the two are not the same size). Gold quotes are put on blocks by
map_gold.py; a question none of whose gold quotes can be put anywhere is counted as unmapped, not as a miss.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))   # ahead of evals/, so `retrieval` is the app's module
import common  # noqa: E402
import library  # noqa: E402
import map_gold  # noqa: E402
import retrieval  # noqa: E402
import tutor  # noqa: E402

KS = (4, 8)
DEEP = 20        # MRR looks this far
PAIRS = 6        # two-in-one messages made per paper


def refuse(pids):
    """Only the listed dev papers are opened: anything else, held-out or unknown, is refused."""
    other = [p for p in pids if p not in common.DEV_PAPERS or common.split_of(p) == "heldout"]
    if other:
        raise SystemExit(f"not a dev paper (held-out or unknown), refused: {', '.join(other)}")


def load_paper(pid, parsed, goldens_dir, papers_dir):
    refuse([pid])
    path = Path(parsed) / pid / "blocks.json"
    if not path.is_file():
        subprocess.run([sys.executable, str(ROOT / "pdfparse.py"), str(Path(papers_dir) / f"{pid}.pdf"),
                        str(path.parent), "--id", pid], check=True, stdout=subprocess.DEVNULL)
    goldens = json.loads((Path(goldens_dir) / f"{pid}.json").read_text(encoding="utf-8"))
    if common.split_of(str(goldens.get("paper"))) == "heldout" or goldens.get("split") != "dev":
        raise SystemExit(f"{pid}: its goldens are not dev goldens: refused")
    return json.loads(path.read_text(encoding="utf-8")), goldens


def items_of(pid, blocks, goldens):
    """Questions and follow-ups with their gold blocks: `parts` is one set of block ids per part the answer needs
    (one part unless the golden splits it); an empty set is a part whose quote is on no block."""
    mapped = {}
    for e in map_gold.map_goldens(goldens, blocks):
        mapped.setdefault((e["item"], e["loc"]), set()).update(e["blocks"] + e["alternatives"])
    appendix = {b["id"] for b in blocks["blocks"] if b.get("zone") == "appendix"}
    rows = [(q["id"], q["category"], q.get("paraphrased"), q, []) for q in goldens["questions"]]
    rows += [(f["id"], "followup", f["turn2"].get("paraphrased"), f["turn2"], [f["turn1"]["question"]])
             for f in goldens["followups"]]
    out = []
    for iid, category, paraphrased, turn, earlier in rows:
        parts = {}
        for n, loc in enumerate(turn["gold_locations"]):
            parts.setdefault(loc.get("part", 0), set()).update(mapped.get((iid, n), set()))
        gold = set().union(*parts.values()) if parts else set()
        out.append({"id": iid, "paper": pid, "category": category, "paraphrased": paraphrased,
                    "question": turn["question"], "earlier": earlier, "parts": list(parts.values()),
                    "gold": gold, "state": "ok" if gold else "unmapped" if parts else "no_gold",
                    "table": any(loc.get("table") for loc in turn["gold_locations"]),
                    "zone": "appendix" if gold and gold <= appendix else "main text"})
    return out


def pairs_of(items):
    """Two questions of one paper in one message: the i-th with the i-th of the second half, so no one picks them."""
    single = sorted((i for i in items if i["state"] == "ok" and not i["earlier"] and len(i["parts"]) == 1),
                    key=lambda i: i["id"])
    half = len(single) // 2
    out = []
    for a, b in list(zip(single[:half], single[half:]))[:PAIRS]:
        second = b["question"]
        if second[1:2].islower():   # keep an acronym's capital
            second = second[0].lower() + second[1:]
        out.append({"id": f"{a['id']}+{b['id'].rsplit('-', 1)[1]}", "paper": a["paper"], "earlier": [],
                    "question": f"{a['question']} Also, {second}", "answers": [a["gold"], b["gold"]]})
    return out


# ---- today's search ----------------------------------------------------------
def today_index(blocks, pid):
    """library's chunks ranked by tutor.bm25, as auto_search does with every section searchable, and the blocks each
    chunk holds text of (every piece of a long block counts: generous to today's search)."""
    paper = library.paper_from_blocks(blocks, pid)
    docs = []
    for c in paper["chunks"]:
        tf = Counter(tutor.terms(c["section"] + " " + c["text"]))
        docs.append({"title": c["section"], "text": c["text"], "tf": tf, "len": sum(tf.values()), "blocks": set()})
    for r in retrieval._records(blocks):
        if r["text"]:
            for unit in library.units(library.defuse_markers(r["text"])):
                for d in docs:
                    if d["title"] == library.defuse_markers(r["section"]) and unit in d["text"]:
                        d["blocks"].update(r["blocks"])
    df = Counter()
    for d in docs:
        df.update(d["tf"].keys())
    return {"docs": docs, "df": df, "avg": sum(d["len"] for d in docs) / len(docs)}


def today_search(ix, question):
    ranked = [(d["blocks"], len(d["text"].split())) for _, d in tutor.bm25(question, ix["docs"], ix)[:DEEP]]
    return lambda k: ranked[:k]


def new_search(index, groups):
    """k -> [(blocks, words)]. Searched anew for each k: a result found again further down adds blocks to an
    earlier one, so a deeper search would count blocks the first k do not hold."""
    words = {p["id"]: len(p["text"].split()) for p in index.passages}
    return lambda k: [(set(r["blocks"]), sum(words[v] for v in r["via"] if v.startswith("p")))
                      for r in index.search(groups, k)]


# ---- scoring -----------------------------------------------------------------
def score(item, search):
    """{found4, found8, rr, all4, all8, parts8, words4, words8} of one item; `search(k)` gives its first k results."""
    out = {}
    for k in (*KS, DEEP):
        results = search(k)
        seen = set().union(*[b for b, _ in results]) if results else set()
        if k == DEEP:
            first = next((n for n in range(1, DEEP + 1)
                          if any(b & item["gold"] for b, _ in search(n))), None) if seen & item["gold"] else None
            out["rr"] = 1 / first if first else 0.0
            break
        out[f"found{k}"] = bool(seen & item["gold"])
        out[f"all{k}"] = all(part & seen for part in item["parts"]) if all(item["parts"]) else None
        out[f"parts{k}"] = sum(bool(part & seen) for part in item["parts"])
        out[f"words{k}"] = sum(w for _, w in results)
    return out


def pct(values):
    values = [v for v in values if v is not None]
    return f"{sum(values)}/{len(values)}" if values else "-"


def report(title, conditions, items, pairs, scores, pair_scores):
    scored = [i for i in items if i["state"] == "ok"]
    states = Counter(i["state"] for i in items)
    print(f"\n## {title}: {len(items)} items, {states['ok']} scored, {states['unmapped']} unmapped (ids: "
          f"{', '.join(i['id'] for i in items if i['state'] == 'unmapped') or '-'}), "
          f"{states['no_gold']} with no gold passage (not in the paper)")
    if not scored:
        return
    several = [i["id"] for i in scored if len(i["parts"]) > 1 and all(i["parts"])]
    parts = sum(len(i["parts"]) for i in scored if i["id"] in several)
    print("\n| condition | found@4 | found@8 | MRR | words in 4 | words in 8 |\n|---|---|---|---|---|---|")
    for c in conditions:
        s = [scores[c][i["id"]] for i in scored]
        print(f"| {c} | {pct(x['found4'] for x in s)} | {pct(x['found8'] for x in s)} | "
              f"{statistics.mean(x['rr'] for x in s):.3f} | {statistics.mean(x['words4'] for x in s):.0f} | "
              f"{statistics.mean(x['words8'] for x in s):.0f} |")
    groups = [(f"category {c}", lambda i, c=c: i["category"] == c) for c in sorted({i["category"] for i in scored})]
    groups += [(z, lambda i, z=z: i["zone"] == z) for z in ("main text", "appendix")]
    groups += [("table", lambda i: i["table"]), ("paraphrased", lambda i: i["paraphrased"] is True),
               ("not paraphrased", lambda i: i["paraphrased"] is False)]
    groups += [(f"paper {p}", lambda i, p=p: i["paper"] == p) for p in sorted({i["paper"] for i in scored})]
    print("\nfound@4 ; found@8 by group\n\n| group | " + " | ".join(conditions) + " |\n|---"
          + "|---" * len(conditions) + "|")
    for name, want in groups:
        members = [i["id"] for i in scored if want(i)]
        if members:
            print(f"| {name} ({len(members)}) | " + " | ".join(
                f"{sum(scores[c][m]['found4'] for m in members)} ; {sum(scores[c][m]['found8'] for m in members)}"
                for c in conditions) + " |")
    if several:
        print(f"\nquestions with several parts ({len(several)}, {parts} parts): all found@4 ; all found@8 ; parts found@8")
        for c in conditions:
            s = [scores[c][m] for m in several]
            print(f"  {c}: {sum(x['all4'] for x in s)} ; {sum(x['all8'] for x in s)} ; {sum(x['parts8'] for x in s)}")
    if pairs:
        print(f"\ntwo questions in one message ({len(pairs)}): both found@4 ; both found@8 ; "
              f"answers found@8 of {2 * len(pairs)}")
        for c in conditions:
            s = [pair_scores[c][p["id"]] for p in pairs]
            print(f"  {c}: {sum(all(x[4]) for x in s)} ; {sum(all(x[8]) for x in s)} ; {sum(sum(x[8]) for x in s)}")

    # The joined messages and a golden's own `multi` questions: the ones that ask several things at once.
    multi = [i for i in scored if i["category"] == "multi"]
    total = 2 * len(pairs) + sum(len(i["parts"]) for i in multi)
    if total:
        print(f"\nall several-questions messages ({len(pairs)} joined, {len(multi)} multi): parts found@8 of {total}: "
              + "; ".join(f"{c}: {sum(sum(pair_scores[c][p['id']][8]) for p in pairs) + sum(scores[c][i['id']]['parts8'] for i in multi)}"
                          for c in conditions))

    def cell(c, item):
        if item in scores[c]:
            x = scores[c][item]
            text = "".join("y" if x[f"found{k}"] else "n" for k in KS)
            return text + (f" {x['parts8']}" if item in several else "")
        x = pair_scores[c][item]
        return "".join("y" if all(x[k]) else "n" for k in KS) + f" {sum(x[8])}"

    differ = [i for i in [x["id"] for x in scored] + [p["id"] for p in pairs]
              if len({cell(c, i) for c in conditions}) > 1]
    print("\nitems on which the conditions differ (found@4, found@8 as y/n; then parts found@8)\n\n| item | "
          + " | ".join(conditions) + " |\n|---" + "|---" * len(conditions) + "|")
    for item in differ:
        print(f"| {item} | " + " | ".join(cell(c, item) for c in conditions) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parsed", required=True)
    ap.add_argument("--papers", default=",".join(common.papers_of("dev")),
                    help="default: the short dev papers; name a long one to run its set")
    ap.add_argument("--papers-dir", default=ROOT / "papers")
    ap.add_argument("--goldens-dir", default=common.GOLDENS_DIR / "data")
    ap.add_argument("--embed-url")
    ap.add_argument("--embed-model", default="", help="the embedding model's file name")
    ap.add_argument("--out", type=Path, help="write every item's scores here")
    a = ap.parse_args(argv)

    pids = a.papers.split(",")
    refuse(pids)
    if a.embed_url and not a.embed_model:
        raise SystemExit("--embed-url needs --embed-model: the name decides how queries are worded and cached")
    embed = retrieval.Embedder(a.embed_url, a.embed_model) if a.embed_url else None
    papers = []   # (items, pairs) of each
    searches = {}
    for pid in pids:
        blocks, goldens = load_paper(pid, a.parsed, a.goldens_dir, a.papers_dir)
        items = items_of(pid, blocks, goldens)
        passages = retrieval.passages(blocks)
        index = retrieval.Index(passages)
        papers.append((items, pairs_of(items)))
        searches[pid] = {"today": today_index(blocks, pid), "words": index}
        if embed:
            t = time.monotonic()
            both = retrieval.Index(passages, embed, cache=Path(a.parsed) / pid / f"vectors-{a.embed_model}")
            if both.problem:
                raise SystemExit(f"embedding failed: {both.problem}")
            print(f"{pid}: {len(passages)} passages embedded or loaded in {time.monotonic() - t:.2f} s", file=sys.stderr)
            searches[pid]["meaning"] = both

    items = [i for its, _ in papers for i in its]
    pairs = [p for _, ps in papers for p in ps]
    conditions = ["today", "words"] + (["words + meaning"] if embed else [])
    scores, pair_scores = {}, {}
    for name in conditions:
        def search(item):
            if name == "today":
                return today_search(searches[item["paper"]]["today"], item["question"])
            index = searches[item["paper"]]["meaning" if name == "words + meaning" else "words"]
            return new_search(index, [[item["question"]]])
        scores[name] = {i["id"]: score(i, search(i)) for i in items if i["state"] == "ok"}
        pair_scores[name] = {}
        for p in pairs:
            found = search(p)
            pair_scores[name][p["id"]] = {
                k: [bool(set().union(*[b for b, _ in found(k)]) & gold) for gold in p["answers"]] for k in KS}
    for pid in pids:   # a query that failed would have been scored as words alone under the name "meaning"
        meaning = searches[pid].get("meaning")
        if meaning and meaning.problem:
            raise SystemExit(f"embedding failed while scoring, no result: {meaning.problem}")
    for title, want in (("short papers", False), ("long paper", True)):
        its = [i for i in items if (i["paper"] in common.LONG_PAPERS) == want]
        if its:
            ps = [p for p in pairs if (p["paper"] in common.LONG_PAPERS) == want]
            report(title, conditions, its, ps, scores, pair_scores)
    if a.out:
        a.out.write_text(json.dumps({"scores": scores, "pairs": pair_scores}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
