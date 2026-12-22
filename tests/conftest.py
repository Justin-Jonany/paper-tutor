"""Shared fixtures. Nothing here touches the real papers/, models or notes:
every test runs on tests/fixtures and a fake engine."""
import hashlib
import http.client
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from playwright.sync_api import expect

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_engine import FakeEngine  # noqa: E402

# The default 5 s for every expect() is too tight when the machine runs other suites at once (PDF.js's first load alone
# can take longer); a passing check still returns the moment its condition holds, so this only costs time on a failure.
expect.set_options(timeout=20_000)

# The synthetic paper's package in the fixture library; its blocks.json is tests/fixtures/synth/blocks.json.
PAPER_ID = "2608.26762"


# No notes ship, so the tests give tutor.py a notes entry that matches
# tests/fixtures/context: profile.md and absent.md do not exist, to exercise the
# missing-file notices; qa.md is search-only.
TEST_ALWAYS = ["system.md", "profile.md"]
TEST_NOTES = {"dir": "main", "loaded": ["map.md", "numbers.md", "absent.md"], "search_only": ["qa.md"]}

# A 1x1 PNG, the stand-in for a figure crop.
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4890000000d49444154789c6360f8cfc000"
                    "000301010018dd8db00000000049454e44ae426082")


def make_pdf(pages=("A page of text.",)):
    """A real, small PDF with one text line per page, made with PyMuPDF."""
    import pymupdf
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 100), text)
    data = doc.tobytes()
    doc.close()
    return data


def make_doc_pdf(pages, marks=None, toc=None, title="Kiln log", link=None):
    """A text PDF of `pages` pages on an invented subject (a pottery kiln's firing log). `marks` maps a page number to
    one extra line; `toc` is PyMuPDF's [[level, title, page], ...]; `link` = (from_page, to_page) adds a clickable
    line on the first. Every page also carries its own number."""
    import pymupdf
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 80), f"{title}, page {n}", fontsize=18)
        for i in range(6):
            page.insert_text((72, 130 + 22 * i), f"Firing {n}.{i}: the glaze matured after {n * 3 + i} hours at cone six.", fontsize=11)
        if marks and n in marks:
            page.insert_text((72, 300), marks[n], fontsize=14)
        if link and n == link[0]:
            page.insert_text((72, 400), f"See the table on page {link[1]}", fontsize=12)
    if link:   # the target page has to exist
        doc[link[0] - 1].insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, 388, 260, 406),
                                      "page": link[1] - 1, "to": pymupdf.Point(0, 0)})
    if toc:
        doc.set_toc(toc)
    data = doc.tobytes()
    doc.close()
    return data


def make_package(root, pid, blocks=None, state="ready", pdf=None, **meta):
    """Write a library package by hand: a ready one carries blocks.json and a figure crop."""
    pkg = Path(root) / pid
    pkg.mkdir(parents=True)
    pdf = pdf or make_pdf()
    (pkg / "paper.pdf").write_bytes(pdf)
    if blocks is not None:
        (pkg / "blocks.json").write_text(json.dumps(blocks))
        (pkg / "figures").mkdir()
        (pkg / "figures" / "b3.png").write_bytes(PNG)
    full = {"id": pid, "title": (blocks or {}).get("title") or pid, "source": "upload", "filename": f"{pid}.pdf",
            "sha256": hashlib.sha256(pdf).hexdigest(), "added": "2026-01-01T00:00:00+00:00", "pages": 4,
            "state": state, "progress": None, "error": None, "low_quality": False, "flagged_pages": 0, **meta}
    (pkg / "meta.json").write_text(json.dumps(full))
    return pkg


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
def data_dir(tmp_path_factory):
    """A data dir whose library holds the synthetic paper and nothing else. Tests that change a library use their own."""
    d = tmp_path_factory.mktemp("data")
    make_package(d / "library", PAPER_ID, json.loads((FIX / "synth" / "blocks.json").read_text()))
    return d


@pytest.fixture(scope="session")
def context_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("context")
    shutil.copytree(FIX / "context", d, dirs_exist_ok=True)
    return d


@pytest.fixture
def app(engine, data_dir, context_dir, monkeypatch):
    """tutor.py imported in-process, pointed at the fake engine and the fixtures, with clean caches."""
    import tutor
    from collections import Counter
    monkeypatch.setattr(tutor, "CFG", {**tutor.CFG, "engine": engine.url, "data_dir": data_dir,
                                       "context_dir": context_dir})
    monkeypatch.setattr(tutor, "ALWAYS", TEST_ALWAYS)
    monkeypatch.setattr(tutor, "NOTES", {PAPER_ID: TEST_NOTES})
    monkeypatch.setattr(tutor, "_tok_cache", {})
    monkeypatch.setattr(tutor, "_lib", None)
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
    return {"paper": PAPER_ID, "messages": [*history, {"role": "user", "content": question}]}


# Runs tutor.py's main() with the fixture notes, since a separate process cannot be monkeypatched.
LAUNCH = """
import json, sys
sys.path.insert(0, sys.argv[1])
import tutor
always, pid, notes = json.loads(sys.argv[2])
tutor.ALWAYS[:] = always
tutor.NOTES[pid] = notes
sys.argv = ["tutor.py", *sys.argv[3:]]
tutor.main()
"""


@pytest.fixture(scope="session")
def start_tutor(engine, data_dir, context_dir):
    procs = []

    def start(*extra, engine_url=None, port_tries=3, data=None, env=None, managed=False):
        """`managed`: no --engine, so the app launches the llama-server on PATH itself (pass --llama-port and
        --models-dir in `extra`, and an `env` whose PATH and HOME hold the stand-in)."""
        if managed and "--table-reader" not in extra:   # a background reader would put its pictures between the questions these tests count
            extra = (*extra, "--table-reader", "off")
        if managed and "--warm-up" not in extra:   # nor may a warm-up put a read of the paper before the first question these tests ask
            extra = (*extra, "--warm-up", "off")
        for attempt in range(port_tries):
            port = free_port()
            proc = subprocess.Popen(
                [sys.executable, "-c", LAUNCH, str(ROOT), json.dumps([TEST_ALWAYS, PAPER_ID, TEST_NOTES]),
                 *([] if managed else ["--engine", engine_url or engine.url]), "--port", str(port),
                 "--data-dir", str(data or data_dir), "--context-dir", str(context_dir), "--quiet", *extra],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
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
def _shared_tutor(start_tutor):
    return start_tutor()


@pytest.fixture
def tutor_server(_shared_tutor):
    """The shared server, with the saved chats and highlights of earlier tests removed: a page opened now would
    otherwise open the chat the last test left behind."""
    t = _shared_tutor
    for c in json.loads(t.get("/api/chats")[1])["chats"]:
        t.request("DELETE", "/api/chats/" + c["id"])[0].close()
    for h in json.loads(t.get(f"/api/papers/{PAPER_ID}/highlights")[1])["highlights"]:
        t.request("DELETE", f"/api/papers/{PAPER_ID}/highlights/{h['id']}")[0].close()
    return t


@pytest.fixture(scope="session")
def big_data_dir(tmp_path_factory):
    """A library with the synthetic paper plus a long section and a long table, for cutting and pagination."""
    d = tmp_path_factory.mktemp("big_data")
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    sents = [f"Sentence number {i} records mussel count {i * 7 + 3} at reach {i % 9}." for i in range(400)]
    rows = [f"- Station = S{i:03d}; Error (%) = {i % 10}.{(i * 3) % 10}; Effort (days) = {i + 1}.0" for i in range(250)]
    table = ("Table 7: Per-station errors on the invented long run.\n" + "\n".join(rows)
             + "\nNote: errors are means of five seeds.")
    # Entries of three rows each: only the first row names the entry, the other two continue it.
    entry_rows = []
    for i in range(40):
        entry_rows += [f"- Model = M{i:02d}; Setting = base; Score = {i}.1",
                       f"- Setting = tuned; Score = {i}.2", f"- Setting = full; Score = {i}.3"]
    table8 = "Table 8: Scores per model and setting.\n" + "\n".join(entry_rows)
    # The first column has no heading, so pdfparse writes each entry's name as a bare value.
    bare_rows = []
    for i in range(40):
        bare_rows += [f"- M{i:02d}; Setting = base; Score = {i}.1", f"- Setting = tuned; Score = {i}.2"]
    table9 = "Table 9: Scores where the first column has no heading.\n" + "\n".join(bare_rows)
    title = "Appendix C Long digression"
    # An appendix too long for the fixed prompt (big_app lowers its limit), so it is reachable only through the tools.
    blocks["sections"].append({"id": "s99", "title": title, "level": 1, "zone": "appendix", "page": 4, "parent": None})
    for i, (typ, text) in enumerate([("heading", title), ("paragraph", " ".join(sents)), ("paragraph", table),
                                     ("paragraph", table8),
                                     ("paragraph", table9)]):
        blocks["blocks"].append({"id": f"b{900 + i}", "type": typ, "zone": "appendix", "section": "s99", "page": 4,
                                 "bbox": [72, 100, 540, 130], "text": text, "label": None, "caption": None,
                                 "crop": None, "flags": []})
    make_package(d / "library", PAPER_ID, blocks)
    return d


@pytest.fixture
def big_app(app, big_data_dir, monkeypatch):
    monkeypatch.setitem(app.CFG, "data_dir", big_data_dir)
    monkeypatch.setitem(app.CFG, "context", "whole")   # "auto" would go lean for this paper
    monkeypatch.setitem(app.CFG, "fixed_limit", 4000)   # the long appendix is dropped; the rest of the paper fits
    return app


@pytest.fixture
def watched(page):
    """Collect everything the page logs as an error, including blocked requests and uncaught exceptions."""
    problems = []
    page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    return problems


DROP = """async (files) => {
  const dt = new DataTransfer();
  for (const f of files) dt.items.add(new File([Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0))], f.name, { type: f.type }));
  const el = document.getElementById("library");
  for (const t of ["dragenter", "dragover", "drop"]) el.dispatchEvent(new DragEvent(t, { dataTransfer: dt, bubbles: true, cancelable: true }));
}"""


def drop_files(page, files):
    """Drop [(name, bytes)] on the library panel as a real drag-and-drop would."""
    import base64
    page.evaluate(DROP, [{"name": n, "type": "application/pdf", "b64": base64.b64encode(b).decode()} for n, b in files])


def open_ready(page, tutor_server):
    """Open the page and wait until the library has listed the paper and the page has opened it for chatting."""
    page.goto(tutor_server.base)
    expect(page.locator(".paper")).to_have_count(1)
    expect(page.locator(".paper[aria-current]")).to_have_count(1)
    expect(page.locator("#engine")).to_contain_text("ok, context")
