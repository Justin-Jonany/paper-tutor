"""A stand-in for `llama-server` for the model-manager tests: the fake engine's endpoints on the port it is given,
started the way llama-server is (`-m FILE --port P ...`). What it does is set by files in $STAND_IN_DIR named after
the model file, so a test decides per model without touching the command line:

    <model>.mode   "exit": stop at once with an error; "never": never become healthy; "slow:N": healthy after N
                   seconds; "gate": healthy once <model>.go exists; "deaf": healthy at once but ignores SIGTERM
                   (a program slow to stop), writing <model>.term when one arrives; anything else (or none): healthy at once
    <model>.pid / <model>.args   written at start, so a test can find the process and see its flags

Answers say which model wrote them. $STAND_IN_ANSWER_DELAY (seconds per word) makes answers slow to write.
With `--slot-save-path DIR` it serves the slot save and restore calls, writing one JSON line per call to
<model>.slots.log (action, filename, and how many answers were being written at that moment); a file <model>.slot_fail
holding "save" and/or "restore" makes those calls fail, and $STAND_IN_BUILD is the build it reports in /props.
$STAND_IN_ANSWER_HOLD=N makes every answer stop after N words and wait (at most 60 s) until <model>.release exists,
so a test decides when an answer ends instead of racing a clock.
"""
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_engine import FakeEngine  # noqa: E402

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
model = Path(args[args.index("-m") + 1]).name
ctl = Path(os.environ["STAND_IN_DIR"])
(ctl / f"{model}.pid").write_text(str(os.getpid()))
(ctl / f"{model}.args").write_text(json.dumps(args))
mode_file = ctl / f"{model}.mode"
mode = mode_file.read_text().strip() if mode_file.exists() else ""
if mode == "exit":
    print("error: failed to load model", file=sys.stderr, flush=True)
    sys.exit(3)

if mode == "deaf":
    signal.signal(signal.SIGTERM, lambda *_: (ctl / f"{model}.term").write_text(""))

e = FakeEngine()
e.port, e.model = port, model
if "--slot-save-path" in args:
    e.slot_dir = args[args.index("--slot-save-path") + 1]
    e.slot_log = str(ctl / f"{model}.slots.log")
    fail_file = ctl / f"{model}.slot_fail"
    e.slot_fault = lambda action: f"{action} failed (simulated: no space left on device)" \
        if fail_file.exists() and action in fail_file.read_text().split() else None
e.build_info = os.environ.get("STAND_IN_BUILD")
e.default_text = f"Answer from {model}. " + "More words follow in this answer. " * 12
e.default_delay = float(os.environ.get("STAND_IN_ANSWER_DELAY") or 0)
hold = os.environ.get("STAND_IN_ANSWER_HOLD")
if hold:
    class _Release:
        def wait(self, timeout):
            end = time.monotonic() + 60
            while time.monotonic() < end and not (ctl / f"{model}.release").exists():
                time.sleep(0.02)
    e.default_pause_after, e.default_gate = int(hold), _Release()
if mode in ("never", "gate") or mode.startswith("slow:"):
    e.health_status = 503
    start = time.monotonic()

    def ready():
        if mode == "never":
            return False
        if mode == "gate":
            return (ctl / f"{model}.go").exists()
        return time.monotonic() - start >= float(mode[5:])

    def watch():
        while not ready():
            time.sleep(0.05)
        e.health_status = 200
    threading.Thread(target=watch, daemon=True).start()
e.start()
threading.Event().wait()
