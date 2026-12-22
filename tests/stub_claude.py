"""A stand-in for the `claude` program, put on PATH as `claude` by the prepare tests. It records what it was given
(arguments, environment, the files of its folder, the prompt) in $HOME/claude/calls.jsonl and answers as
$HOME/claude/mode says ("ok" when the file is absent). A file $HOME/claude/<kind>.json (text, tables, summary)
replaces the answer it would give."""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

home = Path(os.environ["HOME"]) / "claude"
prompt = sys.stdin.read()
schema = json.loads(sys.argv[sys.argv.index("--json-schema") + 1])
kind = "tables" if "tables" in schema["properties"] else "text" if "notes" in schema["properties"] else "summary"
files = {p.name: p.read_bytes().decode("utf-8", "replace") for p in Path.cwd().iterdir() if p.suffix == ".txt"}
with open(home / "calls.jsonl", "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ), "cwd": str(Path.cwd()), "kind": kind, "prompt": prompt,
                        "listing": sorted(p.name for p in Path.cwd().iterdir()), "files": files,
                        "pdf": hashlib.sha256(Path("paper.pdf").read_bytes()).hexdigest() if Path("paper.pdf").exists() else "", "pid": os.getpid()}) + "\n")
mode = (home / "mode").read_text().strip() if (home / "mode").exists() else "ok"
SAID = {"logged-out": "Not logged in · Please run /login", "limit": "You've hit your usage limit · resets 5pm",
        "offline": "API Error: Connection error.", "crash": "something odd happened", "ssl": "API Error: Unable to connect to API: SSL certificate has expired"}
if mode in SAID:
    print(json.dumps({"type": "result", "is_error": True, "result": SAID[mode] + " SECRET-CLI-WORDS"}))
    sys.exit(1)
if mode == "garbage":
    print("this is not json")
    sys.exit(0)
if mode == "misshapen":
    print(json.dumps({"is_error": False, "result": '{"summary": 3}'}))
    sys.exit(0)
if mode == "hang":
    time.sleep(120)
if (home / f"{kind}.json").exists():
    answer = json.loads((home / f"{kind}.json").read_text())
elif kind == "summary":
    answer = {"summary": "The parts fit together."}
elif kind == "tables":
    answer = {"tables": [], "equations": []}
else:   # one faithful note per block of text
    text = files["blocks.txt"]
    blocks = [(b, t) for b, t in re.findall(r"^\[(\w+)\] (.+)$", text, re.M) if len(t.split()) >= 6 and not t.startswith("(")]
    notes = [{"block": b, "quote": " ".join(t.split()[:6]), "text": "A fact stated here."} for b, t in blocks]
    sids = re.findall(r"^## \[(\w+)\]", text, re.M)
    answer = {"summary": "A short paper about something.", "sections": [{"sid": s, "text": "What it covers."} for s in sids],
              "notes": notes, "terms": [], "questions": [], "figures": []}
print(json.dumps({"type": "result", "is_error": False, "result": json.dumps(answer), "structured_output": answer,
                  "num_turns": 2, "usage": {"input_tokens": 3, "output_tokens": 4}, "modelUsage": {"claude-stub-1": {}}}))
