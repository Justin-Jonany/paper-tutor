#!/usr/bin/env python3
"""Answer the golden questions with a frontier model through the Claude CLI, in run.py's result format.

    python3 evals/run_frontier.py --library results/x/data/library --model-label frontier --out results/x --only ID1,ID2   # pilot
    python3 evals/run_frontier.py --library ... --model-label frontier --out results/x                                    # all dev items

The comparison arm for the local models: the same system prompt (context/system.md) and the same parsed
paper text as the app's baseline, one question, no tools, no notes. Each call is
`claude -p --tools "" ...` run in an empty directory, prompt on stdin; the paper is untrusted text. Only the
paper and the question go to the cloud (the app's baseline has no notes either, but none could be added by mistake).
Unlike the app's fixed prompt, nothing is dropped for space and the appendix is included, because this model
cannot call read_section.

Results are appended to <out>/results.jsonl, one line per call, so evals/grade.py and evals/report.py read them
unchanged. A call that finished is never repeated; a failed one is retried once (on the spot), and a rerun retries
an item only if it has failed once so far. --max-calls caps every call ever made for this label in the folder.
A rate or usage limit stops the run (exit 3); rerun later and it resumes (a limit is not held against the item).
A CLI that cannot be started stops the run at once (exit 3); --max-consecutive-errors failed calls in a row
stop it too. Neither counts against an item's two tries or against --max-calls, so once the CLI is fixed a rerun works.
Logs print item ids only, never question or answer text.
"""
import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import run  # noqa: E402

sys.path.insert(0, str(common.HERE.parent))
import library  # noqa: E402

CLAUDE_CMD = ["claude", "-p", "--tools", "", "--no-session-persistence", "--output-format", "json",
              "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands"]
LIMIT_WORDS = ("rate limit", "usage limit", "rate_limit", "overloaded", "quota", "429")
SYSTEM_MD = common.HERE.parent / "context" / "system.md"
# system.md tells the model to use tools; this arm has none, so the prompt says what it has instead.
NO_TOOLS = "In this session you have no tools: the whole paper is above, so read it directly instead of searching."


def paper_text(paper):
    """The paper as the app's fixed prompt lays it out: header, then '## title' and text per section."""
    head = f"=== PAPER: {paper['title']} (id {paper['id']}) ==="
    return "\n\n".join([head] + [f"## {s['title']}\n{s['text']}" for s in paper["sections"]])


def build_prompt(system, paper, turns, answers):
    """turns: the user's questions so far; answers: the model's replies to all but the last."""
    convo = []
    for i, q in enumerate(turns):
        convo.append(f"USER: {q}")
        if i < len(answers):
            convo.append(f"ASSISTANT: {answers[i]}")
    return (f"{system.strip()}\n\n{NO_TOOLS}\n\n{paper_text(paper)}\n\n=== CONVERSATION ===\n"
            + "\n\n".join(convo) + "\n\nWrite the assistant's next reply to the last USER message.")


def claude_call(cmd, prompt, timeout):
    """One CLI call from an empty directory. Returns the fields of one turn; never raises for CLI trouble."""
    out = {"answer": "", "error": "", "error_kind": "", "total_s": None, "model": None, "usage": None,
           "prompt_tokens": None, "completion_tokens": None, "cost_usd": None}
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run(cmd, input=prompt, cwd=d, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            out.update(error=f"{type(e).__name__}: {e}", error_kind="timeout" if isinstance(e, subprocess.TimeoutExpired) else "start")
            out["total_s"] = time.monotonic() - t0
            return out
    out["total_s"] = time.monotonic() - t0
    data = common.cli_envelope(r.stdout)
    text = (r.stderr or "") + (r.stdout if data is None else str(data.get("result", "")))
    if r.returncode != 0 or data is None or data.get("is_error"):
        limited = any(w in text.lower() for w in LIMIT_WORDS)
        out.update(error=f"exit {r.returncode}: {text.strip()[:300]}", error_kind="limit" if limited else "cli")
        return out
    u = data.get("usage") or {}
    out["usage"] = {k: u.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    # the CLI's own system prompt is counted in these too, so they run a few thousand above the paper's size
    out["prompt_tokens"] = sum(out["usage"][k] or 0 for k in list(out["usage"])[:3])
    out["completion_tokens"] = out["usage"]["output_tokens"]
    out["cost_usd"] = data.get("total_cost_usd")
    models = list((data.get("modelUsage") or {}))
    out["model"] = models[0] if len(models) == 1 else ",".join(models) or None
    out["answer"] = str(data.get("result") or "")
    if not out["answer"].strip():
        out.update(error="the model returned an empty answer", error_kind="empty")
    return out


def answer_item(cmd, system, paper, item, timeout):
    """All turns of an item. Returns (fields of the record, ok, calls made)."""
    t0 = time.monotonic()
    answers, turns, calls = [], [], 0
    last = None
    for n in range(len(item["turns"])):
        last = claude_call(cmd, build_prompt(system, paper, item["turns"][:n + 1], answers), timeout)
        calls += 1
        turns.append({"answer": last["answer"], "error": last["error"], "total_s": last["total_s"],
                      "prompt_tokens": last["prompt_tokens"], "completion_tokens": last["completion_tokens"],
                      "tool_calls": 0})
        if last["error"]:
            break
        answers.append(last["answer"])
    ok = not last["error"]
    tot = lambda k: sum(t[k] or 0 for t in turns)  # noqa: E731
    rec = {"answer": last["answer"], "tool_calls": [], "context": None, "error": last["error"],
           "error_kind": last["error_kind"], "ttft_s": None, "total_s": last["total_s"],
           "prompt_tokens": last["prompt_tokens"], "completion_tokens": last["completion_tokens"],
           "prompt_tokens_total": tot("prompt_tokens"), "completion_tokens_total": tot("completion_tokens"),
           "gen_seconds": None, "engine_calls": calls, "finish": "stop" if ok else None, "truncated": None,
           "unverified": None, "cap_hit": False, "model": last["model"], "seed_sent": False,
           "temperature_sent": False, "temperature": None, "usage": last["usage"], "cost_usd": last["cost_usd"],
           "wall_s": time.monotonic() - t0, "turns": turns}
    return rec, ok, calls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", required=True, help="a library folder (<data dir>/library) holding the parsed papers")
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--model", default="fable", help="model alias or id passed to claude --model (default: fable)")
    ap.add_argument("--condition", default="A", help="same label as the local models' cell, so the report lines them up")
    ap.add_argument("--goldens", nargs="*", help="goldens files (default: every file of the split)")
    ap.add_argument("--split", choices=["dev", "heldout"], default="dev")
    ap.add_argument("--set", choices=["short", "long"], default="short", dest="which")
    ap.add_argument("--final-run", action="store_true", help="required for --split heldout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated item ids to run")
    ap.add_argument("--limit", type=int, help="run at most this many items")
    ap.add_argument("--max-calls", type=int, default=70, help="stop before the call that would pass this many for the label")
    ap.add_argument("--max-consecutive-errors", type=int, default=3,
                    help="stop after this many failed calls in a row (0 = never); a CLI that is logged out fails every call")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--papers-dir", default=str(run.REPO_ROOT / "papers"))
    ap.add_argument("--claude-cmd", help="replaces the CLI command (tests); the model flag is not added")
    a = ap.parse_args(argv)

    if a.split == "heldout" and not a.final_run:
        print("REFUSED: --split heldout needs --final-run.", file=sys.stderr)
        return 2
    if a.split == "dev" and a.final_run:
        print("--final-run only applies to --split heldout", file=sys.stderr)
        return 2
    if a.split == "dev" and "heldout" in Path(a.out).parts:
        print("REFUSED: a dev run may not write into a heldout folder", file=sys.stderr)
        return 2
    try:
        items = run.collect_goldens(a.goldens, a.split, a.which)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    if a.only:
        want = set(a.only.split(","))
        items = [i for i in items if i["id"] in want]
    figures = sum(i["category"] == "figure" for i in items)
    if figures:   # the picture is never sent here, so these would only measure that
        items = [i for i in items if i["category"] != "figure"]
        print(f"left out {figures} figure question(s): this arm sends text only")
    if not items:
        print("no items selected", file=sys.stderr)
        return 2
    cmd = a.claude_cmd.split() if a.claude_cmd else CLAUDE_CMD[:2] + ["--model", a.model] + CLAUDE_CMD[2:]

    out_dir = run.out_dir_for(a.out, a.split)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("REFUSED: another runner is writing to this folder", file=sys.stderr)
        return 2

    lib = library.Library(Path(a.library))
    try:
        keys = run.resolve_papers(lib.list_papers(), {it["paper"] for it in items}, a.papers_dir)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    papers = {arxiv: lib.load_paper(pid) for arxiv, pid in keys.items()}
    system = SYSTEM_MD.read_text(encoding="utf-8")

    results = out_dir / "results.jsonl"
    recs, bad = common.read_jsonl(results)
    mine = [r for r in recs if r.get("model_label") == a.model_label and r.get("condition") == a.condition]
    finished = {common.call_key(r) for r in mine if not r.get("error")}
    # A limit says nothing about the item, and a start error never reached the CLI: neither uses up a try or the cap.
    failures = {}
    for r in mine:
        if r.get("error") and r.get("error_kind") not in ("limit", "start"):
            failures[r["id"]] = failures.get(r["id"], 0) + 1
    used = sum(r.get("engine_calls") or 1 for r in mine if r.get("error_kind") != "start")
    todo = [(it, rep) for it, rep in run.plan(items, a.condition, 1)
            if (a.model_label, a.condition, it["id"], rep) not in finished]
    print(f"{len(items) - len(todo)}/{len(items)} items already finished, {len(todo)} to run; {used} calls used of {a.max_calls}")
    if a.limit is not None:
        todo = todo[:a.limit]

    writer = common.JsonlAppender(results)
    ok_n = failed = 0
    stopped = streak = 0
    try:
        for i, (it, rep) in enumerate(todo, 1):
            for _ in range(max(0, 2 - failures.get(it["id"], 0))):
                if used + len(it["turns"]) > a.max_calls:
                    print(f"stopping: the next item could pass the cap of {a.max_calls} calls", file=sys.stderr)
                    stopped = 4
                    break
                started = run.now()
                fields, ok, calls = answer_item(cmd, system, papers[it["paper"]], it, a.timeout)
                if fields["error_kind"] != "start":
                    used += calls
                fields["model_requested"] = a.model
                writer.append({"runner_version": run.RUNNER_VERSION, "id": it["id"], "paper": it["paper"],
                               "split": a.split, "category": it["category"], "kind": it["kind"], "repeat": rep,
                               "condition": a.condition, "model_label": a.model_label, "seed": None,
                               "library_id": keys[it["paper"]], "arm": "frontier-no-tools", "started": started, **fields})
                if ok:
                    ok_n += 1
                    streak = 0
                    print(f"[{i}/{len(todo)}] {it['id']} ok {fields['wall_s']:.1f}s in {fields['prompt_tokens_total']} out {fields['completion_tokens_total']}", flush=True)
                    break
                print(f"[{i}/{len(todo)}] {it['id']} ERROR ({fields['error_kind']})", flush=True)
                if fields["error_kind"] == "start":
                    print(f"stopping: the CLI could not be started ({fields['error'][:200]}); install it or fix --claude-cmd, "
                          "then rerun", file=sys.stderr)
                    stopped = 3
                    break
                if fields["error_kind"] == "limit":
                    print("stopping: a rate or usage limit; rerun later to resume", file=sys.stderr)
                    stopped = 3
                    break
                failures[it["id"]] = failures.get(it["id"], 0) + 1
                streak += 1
                if a.max_consecutive_errors and streak >= a.max_consecutive_errors:
                    print(f"stopping: {streak} failed calls in a row; the CLI looks broken (logged out?). "
                          "Failed items are retried on the next start.", file=sys.stderr)
                    stopped = 3
                    break
            else:
                failed += 1
            if stopped:
                break
    finally:
        writer.close()
    remaining = sum(1 for it, rep in run.plan(items, a.condition, 1)
                    if (a.model_label, a.condition, it["id"], rep) not in
                    {common.call_key(r) for r in common.read_jsonl(results)[0] if not r.get("error")})
    print(f"done: {ok_n} ok, {failed} failed items, {remaining} items remaining, {used} calls used")
    return stopped or (1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())
