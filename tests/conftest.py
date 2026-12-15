"""Shared fixtures. Nothing here touches the real papers/, models or the
personal profile files: every test runs on tests/fixtures and a fake engine."""
import http.client
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_engine import FakeEngine  # noqa: E402

# tutor.py hardcodes its paper ids, so the synthetic paper has to carry the id of "main".
PAPER_ID = "2608.26762"


# The shipped notes lists are empty, so the tests give tutor.py a list that matches
# tests/fixtures/context: profile.md and absent.md do not exist, to exercise the
# missing-file notices; qa.md is search-only.
TEST_ALWAYS = ["system.md", "profile.md"]
TEST_NOTES = {"loaded": ["map.md", "numbers.md", "absent.md"], "search_only": ["qa.md"]}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def engine():
    e = FakeEngine()
    e.start()
    yield e
    e.stop()


@pytest.fixture(autouse=True)
def _clean_engine(request):
    if "engine" not in request.fixturenames:
        yield
        return
    e = request.getfixturevalue("engine")
    if e._srv is None:
        e.start()
    e.reset()
    yield
    if e._srv is None:   # a test that took the engine down must not leave it down
        e.start()


@pytest.fixture(scope="session")
def papers_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("papers")
    shutil.copy(FIX / "synth" / f"{PAPER_ID}.json", d)
    return d


@pytest.fixture(scope="session")
def context_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("context")
    shutil.copytree(FIX / "context", d, dirs_exist_ok=True)
    return d


@pytest.fixture
def app(engine, papers_dir, context_dir, monkeypatch):
    """tutor.py imported in-process, pointed at the fake engine and the fixtures, with clean caches."""
    import tutor
    from collections import Counter
    monkeypatch.setattr(tutor, "CFG", {**tutor.CFG, "engine": engine.url, "papers_dir": papers_dir,
                                       "context_dir": context_dir})
    monkeypatch.setattr(tutor, "ALWAYS", TEST_ALWAYS)
    monkeypatch.setattr(tutor, "PAPERS", {**tutor.PAPERS, "main": {**tutor.PAPERS["main"], **TEST_NOTES}})
    monkeypatch.setattr(tutor, "_tok_cache", {})
    monkeypatch.setattr(tutor, "_paper_cache", {})
    monkeypatch.setattr(tutor, "_index", {"sig": None, "docs": [], "df": Counter(), "avg": 1})
    return tutor


def run_turn(tutor, payload):
    """Run one chat turn in-process; returns every emitted event, an error becoming an 'error' event."""
    events = []
    try:
        tutor.chat_turn(payload, events.append)
    except tutor.EngineError as e:
        events.append({"type": "error", "message": str(e)})
    return events


def ev(events, kind):
    return [e for e in events if e["type"] == kind]


class Tutor:
    def __init__(self, proc, port):
        self.proc, self.port = proc, port
        self.base = f"http://127.0.0.1:{port}"

    def request(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        data = raw if raw is not None else (json.dumps(body) if body is not None else None)
        h = {"Content-Type": "application/json", **(headers or {})}
        c.request(method, path, data, h)
        r = c.getresponse()
        return c, r

    def get(self, path, headers=None):
        c, r = self.request("GET", path, headers=headers)
        try:
            return r.status, r.read()
        finally:
            c.close()

    def chat(self, payload=None, headers=None, raw=None):
        """POST /api/chat; returns (status, events or the error body)."""
        c, r = self.request("POST", "/api/chat", payload, headers, raw)
        try:
            body = r.read()
        finally:
            c.close()
        if r.status != 200:
            return r.status, json.loads(body)
        return r.status, [json.loads(l[6:]) for l in body.decode().split("\n\n") if l.startswith("data: ")]


def ask(question, history=()):
    return {"paper": "main", "messages": [*history, {"role": "user", "content": question}]}


# Runs tutor.py's main() with the fixture notes lists, since a separate process cannot be monkeypatched.
LAUNCH = """
import json, sys
sys.path.insert(0, sys.argv[1])
import tutor
always, notes = json.loads(sys.argv[2])
tutor.ALWAYS[:] = always
tutor.PAPERS["main"].update(notes)
sys.argv = ["tutor.py", *sys.argv[3:]]
tutor.main()
"""


@pytest.fixture(scope="session")
def start_tutor(engine, papers_dir, context_dir):
    procs = []

    def start(*extra, engine_url=None, port_tries=3):
        for attempt in range(port_tries):
            port = free_port()
            proc = subprocess.Popen(
                [sys.executable, "-c", LAUNCH, str(ROOT), json.dumps([TEST_ALWAYS, TEST_NOTES]),
                 "--engine", engine_url or engine.url, "--port", str(port),
                 "--papers-dir", str(papers_dir), "--context-dir", str(context_dir), "--quiet", *extra],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            procs.append(proc)
            for _ in range(100):
                if proc.poll() is not None:
                    break   # most likely the port was taken between probing and binding: try another
                try:
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                    c.request("GET", "/api/papers")
                    c.getresponse().read()
                    c.close()
                    return Tutor(proc, port)
                except OSError:
                    time.sleep(0.1)
            else:
                break
        raise RuntimeError("tutor.py did not start: " + (proc.stdout.read() if proc.poll() is not None else "timeout"))

    yield start
    for p in procs:   # only processes this fixture started
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


@pytest.fixture(scope="session")
def tutor_server(start_tutor):
    return start_tutor()


@pytest.fixture(scope="session")
def big_papers_dir(tmp_path_factory):
    """The synthetic paper plus a long section and a long table, for cutting and pagination."""
    d = tmp_path_factory.mktemp("big_papers")
    paper = json.loads((FIX / "synth" / f"{PAPER_ID}.json").read_text())
    sents = [f"Sentence number {i} records mussel count {i * 7 + 3} at reach {i % 9}." for i in range(400)]
    rows = [f"- Station = S{i:03d}; Error (%) = {i % 10}.{(i * 3) % 10}; Effort (days) = {i + 1}.0" for i in range(250)]
    table = ("Table 7: Per-station errors on the invented long run.\n" + "\n".join(rows)
             + "\nNote: errors are means of five seeds.")
    # An appendix, so it stays out of the fixed prompt and is reachable only through the tools.
    paper["sections"].append({"title": "Appendix C Long digression", "text": " ".join(sents) + "\n\n" + table,
                              "appendix": True})
    paper["chunks"].append({"section": "Appendix C Long digression", "text": " ".join(sents[:20])})
    (d / f"{PAPER_ID}.json").write_text(json.dumps(paper))
    return d


@pytest.fixture
def big_app(app, big_papers_dir, monkeypatch):
    monkeypatch.setitem(app.CFG, "papers_dir", big_papers_dir)
    return app
