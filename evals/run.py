#!/usr/bin/env python3
"""Run golden questions against a running paper-tutor and record every answer.

    python3 evals/run.py --tutor http://127.0.0.1:8765 --model-label qwen-a --goldens evals/goldens/data/2611.32917.json --out results/run1 --pilot
    python3 evals/run.py --tutor ... --model-label qwen-a --out results/run1            # full dev run, after the pilot
    python3 evals/run.py ... --split heldout --final-run                                 # held-out, once, at the very end

Each call goes through POST /api/chat as the web page sends it ({paper, messages}), plus a seed
(base + repeat) and, with --temperature, a temperature. A call whose GET /api/health has no
temperature is recorded as an error ("no health") and retried on the next start, so no call is ever
answered at the app's own sampling by accident; seed_sent / temperature_sent in each result line
say what was sent.
Goldens are keyed by arXiv id, the app's library by its own id (an upload is <slug>-<hash>). Before the
first call the runner maps each paper it needs to the library: by the sha256 of papers/<id>.pdf, else by
arXiv id, else by the uploaded file's name, or as --paper-map says; a library paper found by id or name whose
bytes differ from a local papers/<id>.pdf is refused unless --paper-map names it. A paper that is missing,
ambiguous or not `ready` refuses the run (exit 2) naming the id; each result line records "paper" (arXiv id) and "library_id".
A two-turn follow-up sends turn 1, then turn 2 with turn 1's real answer in the history.
One JSON line per finished call is appended to <out>/results.jsonl and fsynced. A call that
finished (no error) is never repeated; a call with an error is retried on the next start.

Each record also has "answer_model" ({id, label}, from the app's done event; absent from older apps) and each
turn its own "model". The model that wrote the run's first answer is the run's model; at the end the runner counts
the answers written by another one (the model was switched during the run) and warns. With --strict-model that is
also exit code 3.

Exit code: 0 all calls fine, 1 at least one call failed, 2 refused to start (bad arguments,
held-out guard, no pilot, another runner on the same folder), 3 --strict-model and a mixed run.
Logs print item ids only, never question or answer text.
"""
import argparse
import fcntl
import hashlib
import http.client
import json
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

RUNNER_VERSION = 1
REPO_ROOT = common.HERE.parent   # the folder that contains evals/
SAFE = str.maketrans({c: "_" for c in '/\\ :*?"<>|'})


# ------------------------------------------------------------ one chat call

def parse_sse(resp):
    """Yield the JSON events of the app's event stream; a torn event raises ValueError."""
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            yield json.loads(line[5:])


def chat_turn(tutor_url, paper_key, messages, timeout, sampling=None):
    """One POST /api/chat. Returns the turn dict; never raises for app or network trouble.
    `sampling` ({temperature, seed}, either optional) goes into the request body as given."""
    u = urllib.parse.urlparse(tutor_url)
    out = {"answer": "", "tool_calls": [], "context": None, "done": None, "error": "", "error_kind": "",
           "ttft_s": None, "total_s": None}
    t0 = time.monotonic()
    cur = ""
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        body = json.dumps({"paper": paper_key, "messages": messages, **(sampling or {})})
        conn.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            out["error_kind"] = f"http {resp.status}"
            out["error"] = f"HTTP {resp.status}: {resp.read()[:300].decode('utf-8', 'replace')}"
            out["total_s"] = time.monotonic() - t0
            return out
        for ev in parse_sse(resp):
            t = ev.get("type")
            if t == "context":
                out["context"] = {k: v for k, v in ev.items() if k != "type"}
            elif t == "token":
                if out["ttft_s"] is None:
                    out["ttft_s"] = time.monotonic() - t0
                cur += ev.get("text", "")
            elif t == "tool_break":
                cur = ""   # the web page also drops the remark made before a tool call
            elif t == "replace":
                cur = ev.get("text", "")
            elif t == "tool_call":
                out["tool_calls"].append({k: ev.get(k) for k in ("n", "name", "args", "result", "tokens", "cut")})
            elif t == "error":
                out["error_kind"], out["error"] = "app error", str(ev.get("message", ""))
                break
            elif t == "done":
                out["done"] = {k: v for k, v in ev.items() if k != "type"}
                break
        if not out["error"]:
            if out["done"] is None:
                out["error_kind"], out["error"] = "stream ended early", "the stream ended without a done event"
            elif out["done"].get("finish") is None:
                # The engine stream stopped without a finish reason: the answer may be cut mid-way.
                out["error_kind"], out["error"] = "stream ended early", "the engine stream ended without a finish reason"
    except (OSError, http.client.HTTPException) as e:
        out["error_kind"], out["error"] = "connection", f"{type(e).__name__}: {e}"
    except ValueError as e:   # a torn or non-JSON event
        out["error_kind"], out["error"] = "bad stream", f"unreadable event: {e}"
    finally:
        conn.close()
    out["answer"] = cur
    out["total_s"] = time.monotonic() - t0
    return out


def app_papers(tutor_url, timeout=30):
    """The library entries from GET /api/papers (a list of dicts)."""
    u = urllib.parse.urlparse(tutor_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("GET", "/api/papers")
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise OSError(f"HTTP {r.status}")
        entries = json.loads(data)
        if not isinstance(entries, list):
            raise ValueError("not a list")
        return [e for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str)]
    finally:
        conn.close()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_paper_map(path):
    """--paper-map file: {golden paper id: library id}."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read --paper-map {path}: {type(e).__name__}: {e}")
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise SystemExit("--paper-map must be a JSON object of golden paper id -> library id")
    return data


def resolve_papers(entries, wanted, papers_dir, override=None):
    """{golden paper id: library id} for every id in `wanted`, or SystemExit naming the ones that cannot be resolved.

    Goldens are keyed by arXiv id; the library stores an upload under <slug>-<hash>. Tried in order, the first
    rule that finds anything wins: the explicit map; the PDF bytes (sha256 of <papers_dir>/<id>.pdf equals the
    library's); a paper added by arXiv id (its library id is the arXiv id); the uploaded file's name (<id>.pdf).
    When <papers_dir>/<id>.pdf exists but no library paper has its hash, a match by id or name is refused (its
    bytes are known to differ) unless --paper-map names it. Two papers matching one rule is an error rather than a guess. A match must be `ready`."""
    by_id = {e["id"]: e for e in entries}
    out, problems = {}, []
    for arxiv in sorted(wanted):
        if override and arxiv in override:
            hits = [by_id[override[arxiv]]] if override[arxiv] in by_id else []
            how = f"--paper-map names {override[arxiv]!r}"
        else:
            hits, how = [], "no hash, arXiv id or file name matches"
            pdf = Path(papers_dir) / f"{arxiv}.pdf"
            rules = []
            if pdf.is_file():
                sha = file_sha256(pdf)
                rules.append(lambda e: e.get("sha256") == sha)
            rules.append(lambda e: e.get("source") == "arxiv" and e["id"] == arxiv)
            rules.append(lambda e: isinstance(e.get("filename"), str) and Path(e["filename"]).name.lower() == f"{arxiv}.pdf")
            for rule in rules:
                hits = [e for e in entries if rule(e)]
                if hits:
                    break
            # a local PDF no library paper matches by hash: a paper found by id or name has other bytes
            if hits and pdf.is_file() and rule is not rules[0]:
                problems.append(f"{arxiv}: {', '.join(h['id'] for h in hits)} matches by id or file name, but its PDF "
                                f"differs from {pdf}; name it with --paper-map if it is the right paper")
                continue
        if not hits:
            problems.append(f"{arxiv}: not in the app's library ({how})")
        elif len(hits) > 1:
            problems.append(f"{arxiv}: matches {len(hits)} library papers ({', '.join(h['id'] for h in hits)}); "
                            "name the right one with --paper-map")
        elif hits[0].get("state") != "ready":
            problems.append(f"{arxiv}: library paper {hits[0]['id']} is {hits[0].get('state')}, not ready")
        else:
            out[arxiv] = hits[0]["id"]
    if problems:
        raise SystemExit("cannot start, no call was made:\n  " + "\n  ".join(problems))
    return out


def app_health(tutor_url, timeout=30):
    """GET /api/health as a dict, or {} when the app cannot be reached or does not answer sensibly."""
    u = urllib.parse.urlparse(tutor_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        conn.request("GET", "/api/health")
        r = conn.getresponse()
        data = json.loads(r.read())
        return data if r.status == 200 and isinstance(data, dict) else {}
    except (OSError, ValueError, http.client.HTTPException):
        return {}
    finally:
        conn.close()


def failed_fields(kind, message, t0, key=None):
    return {"answer": "", "tool_calls": [], "context": None, "error": message, "error_kind": kind,
            "ttft_s": None, "total_s": None, "prompt_tokens": None, "completion_tokens": None, "finish": None,
            "prompt_tokens_total": None, "completion_tokens_total": None, "gen_seconds": None, "engine_calls": None,
            "truncated": None, "unverified": None, "cap_hit": False, "wall_s": time.monotonic() - t0, "turns": [],
            "model": None, "answer_model": None, "library_id": key, "seed_sent": False, "temperature_sent": False, "temperature": None}, False


def run_call(tutor_url, keys, item, timeout, seed=None, temperature=None):
    """Run every turn of an item. Returns (fields of the record, ok).

    /api/health must report a temperature: that is how this runner knows the app takes the seed and
    the temperature fields. Without it the call is not sent, because it would be answered at the
    app's own sampling with no seed and then recorded as finished for good."""
    t0 = time.monotonic()
    key = keys.get("library", {}).get(item["paper"])
    health = keys.get("health")
    if not health:   # an app whose engine was ok once is not asked again; any other reply is retried
        health = app_health(tutor_url)
        # Without the model name (the app's lookup gave up after 2 s) the reply is not kept: caching it would
        # record "model": null for the whole run.
        if health.get("engine") == "ok" and health.get("model"):
            keys["health"] = health
    if "temperature" not in health:
        return failed_fields("no health", "/api/health gave no temperature (app unreachable, or too old)", t0, key)
    sampling = {}
    if seed is not None:
        sampling["seed"] = seed
    if temperature is not None:
        sampling["temperature"] = temperature
    if key is None:
        return failed_fields("unknown paper", "the app has no parsed paper with this id", t0)
    messages, turns, last = [], [], None
    for q in item["turns"]:
        messages.append({"role": "user", "content": q})
        last = chat_turn(tutor_url, key, list(messages), timeout, sampling)
        turns.append(last)
        if last["error"]:
            break
        messages.append({"role": "assistant", "content": last["answer"]})
    done = last["done"] or {}
    rec = {"library_id": key, "answer": last["answer"], "tool_calls": last["tool_calls"], "context": last["context"],
           "error": last["error"], "error_kind": last["error_kind"],
           "ttft_s": last["ttft_s"], "total_s": last["total_s"],
           "prompt_tokens": done.get("prompt_tokens"), "completion_tokens": done.get("completion_tokens"),
           "prompt_tokens_total": done.get("prompt_tokens_total"),
           "completion_tokens_total": done.get("completion_tokens_total"),
           "gen_seconds": done.get("gen_seconds"), "engine_calls": done.get("engine_calls"),
           "finish": done.get("finish"), "truncated": done.get("truncated"),
           "unverified": done.get("unverified"),
           # older apps send no cap_hit: fall back to the refusal text the model was shown
           "cap_hit": done["cap_hit"] if "cap_hit" in done else
           any(str(c.get("result") or "").startswith("NOT RUN: the limit") for c in last["tool_calls"]),
           "model": health.get("model"), "answer_model": done.get("model"), "seed_sent": "seed" in sampling,
           "temperature_sent": "temperature" in sampling,
           "temperature": sampling["temperature"] if "temperature" in sampling else health["temperature"],
           "wall_s": time.monotonic() - t0,
           "turns": [{"answer": t["answer"], "error": t["error"], "ttft_s": t["ttft_s"], "total_s": t["total_s"],
                      "tool_calls": len(t["tool_calls"]), "model": (t["done"] or {}).get("model")} for t in turns]}
    return rec, not last["error"]


# ------------------------------------------------------------------ planning

def plan(items, condition, repeats):
    """Calls in the order they run: by paper, then condition, then repeat, so the engine's
    prompt cache for one paper's fixed prompt is reused for as long as possible."""
    return sorted(((it, r) for it in items for r in range(repeats)),
                  key=lambda ir: (ir[0]["paper"], condition, ir[1], ir[0]["kind"] != "question", ir[0]["id"]))


def seed_for(base, repeat):
    return base + repeat


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pilot_path(out_dir, label, condition):
    return out_dir / f"pilot-{label.translate(SAFE)}-{condition.translate(SAFE)}.json"


def fmt_dur(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def out_dir_for(out, split):
    p = Path(out)
    if split == "heldout":
        # Always the git-ignored results/ of this repo, whatever --out says, so held-out answers cannot be committed.
        return REPO_ROOT / "results" / "heldout" / p.name
    return p


def collect_goldens(paths, split, which="short"):
    """Load the goldens files for a split. Refuses a file whose paper belongs to the other split."""
    if not paths:
        paths = [common.DATA_DIR / f"{p}.json" for p in common.papers_of(split, which)]
    items = []
    for p in map(Path, paths):
        # By file name first, so a held-out file is not even opened by a dev run.
        stem = common.strip_version(p.stem)
        if split == "dev" and stem in common.HELDOUT_PAPERS:
            raise SystemExit(f"refusing: {p.name} is a held-out paper; use --split heldout --final-run")
        if split == "heldout" and stem in common.DEV_PAPERS:
            raise SystemExit(f"refusing: {p.name} is a dev paper, not held out")
        try:
            paper, its = common.load_goldens(p)
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f"cannot read goldens file {p.name}: {type(e).__name__}: {e}")
        if common.split_of(paper) != split:
            raise SystemExit(f"refusing: the paper in {p.name} belongs to the {common.split_of(paper)} split")
        items.extend(its)
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tutor", required=True, help="URL of the running tutor, e.g. http://127.0.0.1:8765")
    ap.add_argument("--model-label", required=True, help="your label for the model behind the tutor (the engine's own name is recorded as 'model')")
    ap.add_argument("--condition", default="A", help="label of the prompt/context condition the app runs with")
    ap.add_argument("--goldens", nargs="*", help="goldens files (default: every file of the split)")
    ap.add_argument("--split", choices=["dev", "heldout"], default="dev")
    ap.add_argument("--set", choices=["short", "long"], default="short", dest="which",
                    help="which goldens to take when --goldens is not given: the short papers' or the long ones'")
    ap.add_argument("--final-run", action="store_true", help="required for --split heldout")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="base seed; call seed = base + repeat (sent when the app accepts it)")
    ap.add_argument("--temperature", type=float, help="temperature to send with every call, 0 to 2 "
                    "(default: not sent, the app's own is used and recorded from /api/health)")
    ap.add_argument("--out", required=True, help="results folder, e.g. results/run1 (held-out runs: only its last "
                    "name is used, the folder is always results/heldout/<name> in the repo)")
    ap.add_argument("--pilot", nargs="?", type=int, const=10, default=None, metavar="N",
                    help="run N calls (default 10), print seconds per call and the full-run estimate, stop")
    ap.add_argument("--no-pilot", action="store_true", help="allow a full run without a completed pilot")
    ap.add_argument("--paper-map", metavar="FILE", help="JSON {golden paper id: library id} for papers the automatic "
                    "match (PDF hash, arXiv id, file name) cannot find or gets wrong")
    ap.add_argument("--papers-dir", default=str(REPO_ROOT / "papers"), help="where <arXiv id>.pdf live, for the hash match")
    ap.add_argument("--only", help="comma-separated item ids to run")
    ap.add_argument("--limit", type=int, help="run at most this many calls")
    ap.add_argument("--timeout", type=float, default=900, help="seconds the stream may stay silent")
    ap.add_argument("--strict-model", action="store_true",
                    help="exit 3 when some answers were written by another model than the run's (the model menu was "
                    "used during the run); without it the run only warns")
    ap.add_argument("--max-consecutive-errors", type=int, default=20,
                    help="stop after this many failed calls in a row (the app is probably down); 0 = never")
    a = ap.parse_args(argv)

    if a.split == "heldout":
        if not a.final_run:
            print("REFUSED: --split heldout needs --final-run. Held-out questions are run once, at the very end, "
                  "never while tuning.", file=sys.stderr)
            return 2
        print("WARNING: HELD-OUT RUN. These questions must not be used to tune prompts, retrieval or models. "
              "Results go to a separate folder.", file=sys.stderr)
    elif a.final_run:
        print("--final-run only applies to --split heldout", file=sys.stderr)
        return 2
    if a.repeats < 1 or (a.pilot is not None and a.pilot < 1):
        print("--repeats and --pilot must be at least 1", file=sys.stderr)
        return 2
    if a.temperature is not None and not 0 <= a.temperature <= 2:
        print("--temperature must be from 0 to 2", file=sys.stderr)
        return 2
    if a.seed < 0:
        print("--seed must be 0 or more (llama.cpp reads a negative seed as random)", file=sys.stderr)
        return 2
    if a.seed + a.repeats - 1 > 2 ** 32 - 1:
        print("--seed + repeats - 1 must be at most 2**32 - 1: the engine rejects a larger seed with a 400", file=sys.stderr)
        return 2
    if a.split == "heldout" and Path(a.out).name in ("", ".", ".."):
        print("--out needs a folder name, e.g. --out run1", file=sys.stderr)
        return 2
    if a.split == "dev" and "heldout" in Path(a.out).parts:
        print("REFUSED: a dev run may not write into a heldout folder", file=sys.stderr)
        return 2
    try:
        items = collect_goldens(a.goldens, a.split, a.which)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    if a.only:
        want = set(a.only.split(","))
        items = [i for i in items if i["id"] in want]
    if not items:
        print("no items selected", file=sys.stderr)
        return 2
    # from the items, not --set: long goldens can also be named with --goldens
    which = "long" if any(common.strip_version(i["paper"]) in common.LONG_PAPERS for i in items) else "short"

    out_dir = out_dir_for(a.out, a.split)
    if a.split == "heldout":
        print(f"held-out results go to {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("REFUSED: another runner is writing to this folder", file=sys.stderr)
        return 2

    results = out_dir / "results.jsonl"
    recs, bad = common.read_jsonl(results)
    if bad:
        print(f"note: ignored {bad} unreadable line(s) in results.jsonl (a torn last line after a kill)")
    finished = {common.call_key(r) for r in recs if not r.get("error")}
    calls = plan(items, a.condition, a.repeats)
    todo = [(it, r) for it, r in calls
            if (a.model_label, a.condition, it["id"], r) not in finished]
    total_calls = len(calls)
    print(f"{total_calls - len(todo)}/{total_calls} calls "
          f"already finished, {len(todo)} to run  (model {a.model_label}, condition {a.condition}, split {a.split})")

    if a.pilot is not None:
        n = min(a.pilot, len(todo))
        todo = [todo[int(i * len(todo) / n)] for i in range(n)] if n else []   # spread over the whole list
    else:
        pf = pilot_path(out_dir, a.model_label, a.condition)
        ok_pilot = False
        if pf.exists():
            try:
                p = json.loads(pf.read_text())
                ok_pilot = (p.get("model_label") == a.model_label and p.get("condition") == a.condition
                            and p.get("ok") == p.get("n") and p.get("n", 0) >= 1
                            and p.get("set", "short") == which)   # pilots from before the long set were short
            except ValueError:
                pass
        if not ok_pilot and not a.no_pilot and todo:
            print(f"REFUSED: no completed pilot for model label {a.model_label!r}, condition {a.condition!r} in {out_dir}. "
                  "Run with --pilot first, or pass --no-pilot.", file=sys.stderr)
            return 2
    if a.limit is not None:
        todo = todo[:a.limit]

    keys = {}
    if todo:
        # Before any call: a paper the app lacks would otherwise fail every one of its questions one by one.
        try:
            override = load_paper_map(a.paper_map) if a.paper_map else None
            entries = app_papers(a.tutor)
            keys["library"] = resolve_papers(entries, {it["paper"] for it, _ in todo}, a.papers_dir, override)
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 2
        except (OSError, ValueError, http.client.HTTPException) as e:
            print(f"cannot list the app's papers at {a.tutor}: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        # a library paper removed and re-added gets another id: its old answers and the new ones would mix in one file
        moved = sorted({(r["paper"], r["library_id"], keys["library"][r["paper"]]) for r in recs
                        if not r.get("error") and r.get("library_id") and r.get("paper") in keys["library"]
                        and r["library_id"] != keys["library"][r["paper"]]})
        if moved:
            for paper, old, new in moved:
                print(f"REFUSED: {paper} was answered by library paper {old} in {out_dir} but now resolves to {new}. "
                      "Use a new --out folder.", file=sys.stderr)
            return 2
        print("papers: " + ", ".join(f"{k} -> {v}" for k, v in sorted(keys["library"].items())))

    writer = common.JsonlAppender(results)
    failed, streak, walls, mixed = 0, 0, [], 0
    try:
        for i, (it, rep) in enumerate(todo, 1):
            started = now()
            fields, ok = run_call(a.tutor, keys, it, a.timeout, seed_for(a.seed, rep), a.temperature)
            rec = {"runner_version": RUNNER_VERSION, "id": it["id"], "paper": it["paper"], "split": a.split,
                   "category": it["category"], "kind": it["kind"], "repeat": rep, "condition": a.condition,
                   "model_label": a.model_label, "seed": seed_for(a.seed, rep),
                   "temperature_note": "temperature is the value sent, else the app's own setting from /api/health; "
                                       "*_sent says which",
                   "started": started, **fields}
            writer.append(rec)
            # The run's model is the one that wrote the first answer that names one.
            for t in fields["turns"]:
                if not t.get("model"):
                    continue   # an older app names no model
                if keys.get("run_model") is None:
                    keys["run_model"] = t["model"]
                if t["model"]["id"] != keys["run_model"]["id"]:
                    mixed += 1
                    break
            if ok:
                streak = 0
                walls.append(fields["wall_s"])
                print(f"[{i}/{len(todo)}] {it['id']} r{rep} ok {fields['wall_s']:.1f}s", flush=True)
            else:
                failed += 1
                streak += 1
                print(f"[{i}/{len(todo)}] {it['id']} r{rep} ERROR ({fields['error_kind']})", flush=True)
                if a.max_consecutive_errors and streak >= a.max_consecutive_errors:
                    print(f"stopping: {streak} failed calls in a row; the app or engine looks down. "
                          "Failed calls are retried on the next start.", file=sys.stderr)
                    break
    finally:
        writer.close()

    if a.pilot is not None:
        if walls:
            per = sum(walls) / len(walls)
            print(f"pilot: {len(walls)} ok call(s), {per:.1f} s per call; full run of {total_calls} calls "
                  f"~ {fmt_dur(per * total_calls)} (calls already done are not repeated)")
        complete = bool(todo) and len(walls) == len(todo)
        if complete:
            pilot_path(out_dir, a.model_label, a.condition).write_text(json.dumps(
                {"model_label": a.model_label, "condition": a.condition, "set": which, "n": len(todo), "ok": len(walls),
                 "seconds_per_call": sum(walls) / len(walls), "total_calls": total_calls, "finished": now()}))
        else:
            print("pilot not completed: a full run stays blocked until a pilot finishes without errors")
    print(f"done: {len(walls)} ok, {failed} failed")
    if mixed:
        print(f"WARNING: {mixed} answers were written by another model than the run's: the model was switched "
              "during the run", file=sys.stderr)
    if failed:
        return 1
    return 3 if mixed and a.strict_model else 0


if __name__ == "__main__":
    sys.exit(main())
