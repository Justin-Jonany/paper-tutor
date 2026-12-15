"""library.py: packages, ids, the worker, arXiv adds and the blocks.json adapter."""
import hashlib
import io
import json
import os
import re
import threading
import time
from urllib.error import HTTPError, URLError

import pytest

import library
import pdfparse
from conftest import FIX, PAPER_ID, make_package, make_pdf

GOOD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


@pytest.fixture
def lib(tmp_path):
    return library.Library(tmp_path / "library")


def wait_for(cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def synth():
    return json.loads((FIX / "synth" / "blocks.json").read_text())


# ---- ids -----------------------------------------------------------------------
@pytest.mark.parametrize("name, expected", [
    ("Quadrat Paper v2.pdf", "quadrat-paper-v2"),
    ("UPPER_case--and__symbols!!.PDF", "upper-case-and-symbols"),
    ("../../etc/passwd.pdf", "passwd"),
    ("C:\\Users\\me\\thesis.pdf", "thesis"),
    ("", "paper"), ("日本語.pdf", "paper"), ("---.pdf", "paper"),
    ("x" * 200 + ".pdf", "x" * 60),
])
def test_upload_id_is_a_slug_plus_eight_hash_chars(lib, name, expected):
    data = make_pdf([name or "empty"])
    meta = lib.add_pdf(data, name)
    assert meta["id"] == f"{expected}-{hashlib.sha256(data).hexdigest()[:8]}"
    assert GOOD.match(meta["id"]) and ".." not in meta["id"]


@pytest.mark.parametrize("pid, ok", [
    ("2401.00001", True), ("2401.00001v2", True), ("a", True), ("a" * 80, True), ("a" * 81, False),
    ("", False), (".hidden", False), ("-x", False), ("a..b", False), ("..", False), ("a/b", False),
    ("a\\b", False), ("a b", False), ("a\x00b", False), ("é", False), ("a\n", False), (None, False), (5, False)])
def test_valid_id(pid, ok):
    assert library.valid_id(pid) is ok


def test_every_id_taking_function_refuses_what_is_not_a_package(lib, tmp_path):
    lib.add_pdf(make_pdf(), "real.pdf")
    (tmp_path / "secret.txt").write_text("outside")
    (tmp_path / "library" / "afile").write_text("a file, not a folder")
    (tmp_path / "library" / "linked").symlink_to(tmp_path, target_is_directory=True)
    for pid in ["..", "../", "../secret.txt", "afile", "linked", "linked/secret.txt", "nope", "a\x00b", "", None, 7]:
        assert lib.get(pid) is None
        assert lib.pdf_path(pid) is None and lib.blocks_path(pid) is None and lib.load_paper(pid) is None
        assert lib.figure_path(pid, "b1.png") is None
        with pytest.raises(library.LibraryError) as e:
            lib.remove(pid)
        assert e.value.status == 404
    assert (tmp_path / "secret.txt").read_text() == "outside"
    assert [m["id"] for m in lib.list_papers()][0].startswith("real-")


def test_figure_names_are_checked(lib):
    pdf = make_pdf()
    make_package(lib.root, PAPER_ID, synth(), pdf=pdf)
    assert lib.figure_path(PAPER_ID, "b3.png").is_file()
    for name in ["../meta.json", "b3.png/../../meta.json", "b3.PNG", "b3.png\x00", "meta.json", "b.png",
                 "b3.png.tmp", "b3", "%2e%2e", "b3.png\n", None, "figures/b3.png", "b99.png"]:
        assert lib.figure_path(PAPER_ID, name) is None, name


# ---- adding a PDF ----------------------------------------------------------------
def test_add_pdf_stores_the_file_and_queues_it(lib):
    data = make_pdf()
    meta = lib.add_pdf(data, "My Paper.pdf")
    assert meta["state"] == "queued" and meta["source"] == "upload" and meta["filename"] == "My Paper.pdf"
    assert meta["sha256"] == hashlib.sha256(data).hexdigest() and meta["pages"] is None and meta["error"] is None
    assert meta["low_quality"] is False and meta["flagged_pages"] == 0 and meta["progress"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", meta["added"])
    assert (lib.root / meta["id"] / "paper.pdf").read_bytes() == data
    assert lib.get(meta["id"]) == meta
    assert not list((lib.root / meta["id"]).glob("*.tmp"))   # written atomically


def test_add_pdf_checks_the_magic_and_the_size(lib, monkeypatch):
    for bad in (b"", b"hello", b"<html>%PDF-</html>", b" %PDF-1.4", "text"):
        with pytest.raises(library.LibraryError, match="not a PDF") as e:
            lib.add_pdf(bad, "x.pdf")
        assert e.value.status == 400
    monkeypatch.setattr(library, "MAX_PDF", 1000)
    with pytest.raises(library.LibraryError, match="larger than") as e:
        lib.add_pdf(b"%PDF-1.4\n" + b"0" * 1000, "big.pdf")
    assert e.value.status == 413
    assert lib.list_papers() == []   # nothing half-stored


def test_the_same_bytes_twice_is_one_paper(lib):
    data = make_pdf()
    first = lib.add_pdf(data, "one.pdf")
    again = lib.add_pdf(data, "one.pdf")
    other_name = lib.add_pdf(data, "renamed.pdf")
    assert again["id"] == other_name["id"] == first["id"] and again["duplicate"] and "duplicate" not in first
    assert len(lib.list_papers()) == 1 and "duplicate" not in lib.get(first["id"])


def test_list_is_sorted_by_added_time(lib):
    a = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    b = lib.add_pdf(make_pdf(["b"]), "b.pdf")
    lib._update(a["id"], added="2026-02-01T00:00:00+00:00")
    lib._update(b["id"], added="2026-01-01T00:00:00+00:00")
    assert [m["id"] for m in lib.list_papers()] == [b["id"], a["id"]]


def test_a_folder_without_meta_is_not_a_paper(lib):
    (lib.root / "half").mkdir(parents=True)
    (lib.root / "broken").mkdir()
    (lib.root / "broken" / "meta.json").write_text("{not json")
    assert lib.list_papers() == [] and lib.get("half") is None and lib.get("broken") is None


# ---- remove ----------------------------------------------------------------------
def test_remove_deletes_the_package_and_only_that(lib, tmp_path):
    a = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    b = lib.add_pdf(make_pdf(["b"]), "b.pdf")
    lib.remove(a["id"])
    assert not (lib.root / a["id"]).exists() and (lib.root / b["id"] / "paper.pdf").is_file()
    assert [m["id"] for m in lib.list_papers()] == [b["id"]]
    with pytest.raises(library.LibraryError):
        lib.remove(a["id"])


def test_remove_is_refused_while_parsing(lib):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    lib._update(meta["id"], state="parsing")
    with pytest.raises(library.LibraryError, match="being parsed") as e:
        lib.remove(meta["id"])
    assert e.value.status == 409 and (lib.root / meta["id"]).is_dir()
    lib._update(meta["id"], state="failed")
    lib.remove(meta["id"])
    assert lib.list_papers() == []


# ---- parsing ---------------------------------------------------------------------
def test_parse_next_makes_a_paper_ready(lib):
    meta = lib.add_pdf(make_pdf(["First page", "Second page", "Third page"]), "three.pdf")
    seen = []
    assert lib.parse_next(lambda d, t: seen.append((d, t))) == meta["id"]
    got = lib.get(meta["id"])
    assert got["state"] == "ready" and got["pages"] == 3 and got["error"] is None
    assert got["progress"] == {"done": 3, "total": 3} and seen == [(1, 3), (2, 3), (3, 3)]
    assert got["low_quality"] is False and got["flagged_pages"] == 0
    pkg = lib.root / meta["id"]
    assert (pkg / "blocks.json").is_file() and (pkg / "figures").is_dir() and (pkg / "paper.pdf").is_file()
    assert lib.blocks_path(meta["id"]) == pkg / "blocks.json"
    assert lib.parse_next() is None   # nothing else queued


def test_a_failing_pdf_does_not_block_the_next_one(lib):
    bad = lib.add_pdf(b"%PDF-1.4\nthis is not really a pdf\n" + b"x" * 50, "bad.pdf")
    good = lib.add_pdf(make_pdf(), "good.pdf")
    lib._update(bad["id"], added="2026-01-01T00:00:00+00:00")   # the bad one is first in line
    assert lib.parse_next() == bad["id"] and lib.parse_next() == good["id"]
    failed = lib.get(bad["id"])
    assert failed["state"] == "failed" and failed["error"] and "\n" not in failed["error"] and failed["progress"] is None
    assert lib.get(good["id"])["state"] == "ready"
    assert lib.load_paper(bad["id"]) is None and lib.blocks_path(bad["id"]) is None
    assert not (lib.root / bad["id"] / "blocks.json").exists()


def test_any_exception_from_the_parser_fails_only_that_paper(lib, monkeypatch):
    first = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    second = lib.add_pdf(make_pdf(["b"]), "b.pdf")
    lib._update(first["id"], added="2026-01-01T00:00:00+00:00")
    real = pdfparse.parse_pdf

    def flaky(pdf, out, pid, progress=None, repair=None):
        if pid == first["id"]:
            raise RuntimeError("boom\nwith a second line")
        return real(pdf, out, pid, progress=progress)
    monkeypatch.setattr(pdfparse, "parse_pdf", flaky)
    lib.parse_next()
    lib.parse_next()
    assert lib.get(first["id"])["state"] == "failed"
    assert lib.get(first["id"])["error"] == "parsing failed: RuntimeError: boom with a second line"
    assert lib.get(second["id"])["state"] == "ready"


def test_a_pdf_error_message_is_kept(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")

    def refuse(*a, **k):
        raise pdfparse.PdfError("the PDF needs a password")
    monkeypatch.setattr(pdfparse, "parse_pdf", refuse)
    lib.parse_next()
    assert lib.get(meta["id"])["error"] == "the PDF needs a password"


def test_progress_is_written_at_most_about_twice_a_second(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    writes = []
    real_update = lib._update

    def spy(pid, **fields):
        if "progress" in fields:
            writes.append(fields["progress"])
        return real_update(pid, **fields)

    def fast(pdf, out, pid, progress=None, repair=None):
        for i in range(1, 201):
            progress(i, 200)
        return {"title": "", "pages": [{}] * 200, "quality": {"low_quality": False, "flagged_pages": []}}
    monkeypatch.setattr(lib, "_update", spy)
    monkeypatch.setattr(pdfparse, "parse_pdf", fast)
    lib.parse_next()
    progress_writes = [w for w in writes if w]
    assert 1 <= len(progress_writes) <= 4 and progress_writes[-1] == {"done": 200, "total": 200}   # the first, the last, maybe one between


def test_low_quality_and_flagged_pages_are_copied_from_the_parse(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    monkeypatch.setattr(pdfparse, "parse_pdf", lambda *a, **k: {
        "title": "A Real Title", "pages": [{}] * 4,
        "quality": {"low_quality": True, "flagged_pages": [{"page": 1, "reasons": ["low_text"]}, {"page": 3, "reasons": ["low_text"]}]}})
    lib.parse_next()
    got = lib.get(meta["id"])
    assert got["state"] == "ready" and got["low_quality"] is True and got["flagged_pages"] == 2
    assert got["title"] == "A Real Title" and got["pages"] == 4


def test_the_title_falls_back_to_the_file_name(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "My Notes.pdf")
    monkeypatch.setattr(pdfparse, "parse_pdf", lambda *a, **k: {
        "title": "", "pages": [{}], "quality": {"low_quality": False, "flagged_pages": []}})
    lib.parse_next()
    assert lib.get(meta["id"])["title"] == "My Notes"


def test_a_restart_queues_again_what_was_left_half_done(lib, tmp_path):
    a = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    b = lib.add_pdf(make_pdf(["b"]), "b.pdf")
    c = lib.add_pdf(make_pdf(["c"]), "c.pdf")
    lib._update(a["id"], state="parsing", progress={"done": 1, "total": 5}, pages=5)   # the process died here
    lib._update(c["id"], state="failed", error="old failure")
    again = library.Library(lib.root)   # a new process
    again.start()
    try:
        assert wait_for(lambda: all(again.get(x["id"])["state"] in ("ready", "failed") for x in (a, b)))
    finally:
        again.stop()
    assert again.get(a["id"])["state"] == "ready" and again.get(b["id"])["state"] == "ready"
    assert again.get(c["id"])["state"] == "failed"   # failures stay failed


def test_the_worker_parses_papers_added_while_it_runs(lib):
    lib.start()
    try:
        first = lib.add_pdf(make_pdf(["a"]), "a.pdf")
        assert wait_for(lambda: lib.get(first["id"])["state"] == "ready")
        second = lib.add_pdf(make_pdf(["b"]), "b.pdf")   # the worker was idle and wakes up
        assert wait_for(lambda: lib.get(second["id"])["state"] == "ready")
    finally:
        lib.stop()
    assert lib._thread.is_alive() is False


def test_the_worker_parses_one_paper_at_a_time(lib, monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()
    real = pdfparse.parse_pdf

    def slow(pdf, out, pid, progress=None, repair=None):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.15)
        with lock:
            running[0] -= 1
        return real(pdf, out, pid, progress=progress)
    monkeypatch.setattr(pdfparse, "parse_pdf", slow)
    ids = [lib.add_pdf(make_pdf([str(i)]), f"p{i}.pdf")["id"] for i in range(3)]
    lib.start()
    try:
        assert wait_for(lambda: all(lib.get(i)["state"] == "ready" for i in ids))
    finally:
        lib.stop()
    assert peak[0] == 1


def test_load_paper_is_only_for_ready_papers_and_follows_the_file(lib):
    meta = lib.add_pdf(make_pdf(["Some text on a page."]), "a.pdf")
    assert lib.load_paper(meta["id"]) is None   # queued
    lib.parse_next()
    first = lib.load_paper(meta["id"])
    assert first["id"] == meta["id"] and lib.load_paper(meta["id"]) is first   # cached
    path = lib.blocks_path(meta["id"])
    data = json.loads(path.read_text())
    data["title"] = "Changed"
    path.write_text(json.dumps(data))
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert lib.load_paper(meta["id"])["title"] == "Changed"   # the mtime changed, so it was read again


def test_ready_signature_lists_only_ready_papers(lib):
    ready = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    lib.add_pdf(make_pdf(["b"]), "b.pdf")
    assert lib.ready_signature() == ()
    lib.parse_next()
    assert [s[0] for s in lib.ready_signature()] == [ready["id"]]


# ---- arXiv -----------------------------------------------------------------------
class Reply:
    def __init__(self, data, length="auto"):
        self.buf = io.BytesIO(data)
        self.headers = {} if length is None else {"Content-Length": str(len(data) if length == "auto" else length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n=-1):
        return self.buf.read(n)


@pytest.fixture
def net(monkeypatch):
    """library.urlopen stubbed: net.reply is what arxiv.org answers (a Reply, or an exception to raise)."""
    class Net:
        reply = None
        urls = []
    n = Net()

    def fake(req, timeout=None):
        n.urls.append((req.full_url, timeout))
        if isinstance(n.reply, BaseException):
            raise n.reply
        return n.reply
    monkeypatch.setattr(library, "urlopen", fake)
    return n


def test_add_arxiv_downloads_and_queues(lib, net):
    data = make_pdf(["from arxiv"])
    net.reply = Reply(data)
    meta = lib.add_arxiv(" 2401.00001v2 ")
    assert net.urls == [("https://arxiv.org/pdf/2401.00001v2", 60)]
    assert meta["id"] == "2401.00001v2" and meta["source"] == "arxiv" and meta["state"] == "queued"
    assert meta["filename"] == "2401.00001v2.pdf" and (lib.root / meta["id"] / "paper.pdf").read_bytes() == data
    again = lib.add_arxiv("2401.00001v2")
    assert again["duplicate"] and len(net.urls) == 1   # known: no second download


def test_arxiv_bytes_already_uploaded_are_the_same_paper(lib, net):
    data = make_pdf(["same"])
    up = lib.add_pdf(data, "mine.pdf")
    net.reply = Reply(data)
    assert lib.add_arxiv("2401.00002")["id"] == up["id"]


@pytest.mark.parametrize("bad", ["", "abc", "../x", "2401.000", "2401.123456", "2401.00001v", "2401.00001/../x",
                                 "hep-th/9901001", "2401.00001\n2402.00002", None, 5])
def test_add_arxiv_rejects_bad_ids_without_touching_the_network(lib, net, bad):
    net.reply = AssertionError("must not be called")
    with pytest.raises(library.LibraryError, match="not an arXiv id") as e:
        lib.add_arxiv(bad)
    assert e.value.status == 400 and net.urls == [] and lib.list_papers() == []


@pytest.mark.parametrize("failure", [URLError("no route"), TimeoutError("timed out"), ConnectionResetError(),
                                     OSError("network is unreachable")])
def test_add_arxiv_when_the_network_is_down(lib, net, failure):
    net.reply = failure
    with pytest.raises(library.LibraryError) as e:
        lib.add_arxiv("2401.00001")
    assert str(e.value) == "could not reach arxiv.org; add the PDF file instead" and "\n" not in str(e.value)
    assert lib.list_papers() == []


def test_add_arxiv_http_errors(lib, net):
    net.reply = HTTPError("u", 404, "Not Found", {}, None)
    with pytest.raises(library.LibraryError, match="has no paper 2401.00001") as e:
        lib.add_arxiv("2401.00001")
    assert e.value.status == 404
    net.reply = HTTPError("u", 503, "Unavailable", {}, None)
    with pytest.raises(library.LibraryError, match="HTTP 503"):
        lib.add_arxiv("2401.00001")


def test_add_arxiv_answer_that_is_not_a_pdf(lib, net):
    net.reply = Reply(b"<html>Rate limited</html>")
    with pytest.raises(library.LibraryError, match="did not return a PDF"):
        lib.add_arxiv("2401.00001")
    assert lib.list_papers() == []


def test_add_arxiv_too_large(lib, net, monkeypatch):
    monkeypatch.setattr(library, "MAX_PDF", 5000)
    body = b"%PDF-1.4\n" + b"0" * 6000
    for reply in (Reply(body), Reply(body, length=None), Reply(body, length="not a number")):   # declared, and not declared
        net.reply = reply
        with pytest.raises(library.LibraryError, match="larger than") as e:
            lib.add_arxiv("2401.00001")
        assert e.value.status == 413
    assert lib.list_papers() == []


def test_add_arxiv_does_not_read_past_the_cap(lib, net, monkeypatch):
    monkeypatch.setattr(library, "MAX_PDF", 3 * (1 << 20))
    read = []

    class Endless(Reply):
        def read(self, n=-1):
            read.append(n)
            return b"%PDF-" + b"0" * (n - 5)
    net.reply = Endless(b"", length=None)
    with pytest.raises(library.LibraryError, match="larger than"):
        lib.add_arxiv("2401.00001")
    assert len(read) <= 5 and all(n == 1 << 20 for n in read)   # in bounded chunks, then it stopped


# ---- the adapter -----------------------------------------------------------------
def block(i, typ, text, zone="body", section="s1", **kw):
    return {"id": f"b{i}", "type": typ, "zone": zone, "section": section, "page": 1, "bbox": [0, 0, 1, 1],
            "text": text, "label": None, "caption": None, "crop": None, "flags": [], **kw}


def adapt(*blocks, title="A Title"):
    return library.paper_from_blocks({"title": title, "blocks": list(blocks)}, "pid")


def test_the_synthetic_paper_becomes_sections_with_the_appendix_flag():
    paper = library.paper_from_blocks(synth(), PAPER_ID)
    assert paper["id"] == PAPER_ID and paper["title"] == "Quadrat: Estimating Mussel Density With Few Plots"
    assert [(s["title"], s["appendix"]) for s in paper["sections"]] == [
        ("Abstract", False), ("1 Introduction", False), ("2 Related Work", False), ("3 Method", False),
        ("3.1 Plot layout", False), ("3.2 Estimator", False), ("4 Experimental Setup", False),
        ("5 Results", False), ("6 Conclusion", False), ("Acknowledgments", False),
        ("Appendix A Proof of the estimator", True), ("A.1 Variance bound", True),
        ("Appendix B Extra results", True)]
    sections = {s["title"]: s["text"] for s in paper["sections"]}
    assert sections["A.1 Variance bound"] == ""   # a heading with no text of its own is kept
    assert "$$\\hat{N}" in sections["3.2 Estimator"]   # equations stay as text
    assert sections["Abstract"].startswith("We present Quadrat") and "Abstract\n" not in sections["Abstract"]


def test_a_table_is_its_caption_then_its_rows_in_one_block():
    paper = library.paper_from_blocks(synth(), PAPER_ID)
    results = next(s for s in paper["sections"] if s["title"] == "5 Results")["text"].split("\n\n")
    table1 = next(b for b in results if b.startswith("Table 1:"))
    lines = table1.split("\n")
    assert lines[0] == "Table 1: Relative error and effort on Creek-9 (mean of five seeds)." and len(lines) == 4
    assert all(l.startswith("- ") for l in lines[1:])
    assert sum(b.startswith("Table 1:") for b in results) == 1   # the caption is not repeated as its own block
    assert paper["sections"][7]["text"].count("Table 2:") == 1


def test_a_caption_linked_from_the_table_is_merged_wherever_it_sits():
    for order in ("caption first", "table first"):
        cap = block(2, "caption", "Table 4: Scores.", label="Table 4")
        tab = block(3, "table", "- Name = a; Score = 1\n- Name = b; Score = 2", label="Table 4", caption="b2")
        paper = adapt(block(1, "heading", "1 Intro"), *((cap, tab) if order == "caption first" else (tab, cap)))
        assert paper["sections"][0]["text"] == "Table 4: Scores.\n- Name = a; Score = 1\n- Name = b; Score = 2"


def test_a_table_without_a_caption_keeps_its_rows():
    paper = adapt(block(1, "heading", "1 Intro"), block(2, "table", "- Name = a; Score = 1"))
    assert paper["sections"][0]["text"] == "- Name = a; Score = 1"


def test_figure_captions_are_text_and_the_text_inside_a_figure_is_not():
    paper = adapt(block(1, "heading", "1 Intro"),
                  block(2, "figure", "100 90 80 axis ticks", label="Figure 1", caption="b3"),
                  block(3, "caption", "Figure 1: A chart of things.", label="Figure 1"))
    assert paper["sections"][0]["text"] == "Figure 1: A chart of things."


def test_front_matter_references_and_the_title_are_left_out():
    paper = adapt(
        block(1, "heading", "Real Title", zone="front", section=None, flags=["title"]),
        block(2, "paragraph", "A. Author, University of Nowhere", zone="front", section=None),
        block(3, "heading", "1 Intro"), block(4, "paragraph", "Body text."),
        block(5, "heading", "References", zone="references"), block(6, "reference", "[1] A cited work.", zone="references"),
        block(7, "heading", "Appendix A More", zone="appendix"), block(8, "paragraph", "Late text.", zone="appendix"),
        title="Real Title")
    assert paper["title"] == "Real Title"
    assert [(s["title"], s["text"], s["appendix"]) for s in paper["sections"]] == [
        ("1 Intro", "Body text.", False), ("Appendix A More", "Late text.", True)]
    assert "cited work" not in json.dumps(paper) and "University" not in json.dumps(paper)


def test_blocks_before_the_first_heading_go_in_preamble_or_abstract():
    paper = adapt(block(1, "paragraph", "Loose text first.", section=None), block(2, "heading", "1 Intro"),
                  block(3, "paragraph", "Body."))
    assert [s["title"] for s in paper["sections"]] == ["Preamble", "1 Intro"]
    paper = adapt(block(1, "paragraph", "Authors.", zone="front", section=None),
                  block(2, "heading", "Abstract", zone="front", section=None),
                  block(3, "paragraph", "The abstract text.", zone="front", section=None),
                  block(4, "heading", "1 Intro"), block(5, "paragraph", "Body."))
    assert [(s["title"], s["text"]) for s in paper["sections"]] == [("Abstract", "The abstract text."), ("1 Intro", "Body.")]


def test_a_missing_title_falls_back_to_the_id():
    assert adapt(block(1, "heading", "1 Intro"), title="")["title"] == "pid"


def test_chunks_follow_the_ingest_packing_rule():
    sentence = "The quick brown fox jumps over the lazy dog today."
    long_para = " ".join([sentence] * 120)   # 1080 words in one paragraph
    paragraphs = [block(10 + i, "paragraph", " ".join([f"w{i}x{j}" for j in range(60)])) for i in range(12)]
    rows = "\n".join(f"- Station = S{i:03d}; Error (%) = {i}.0; Effort (days) = {i}" for i in range(120))
    paper = adapt(block(1, "heading", "1 Intro"), block(2, "paragraph", long_para), *paragraphs,
                  block(3, "heading", "2 Data"), block(4, "paragraph", "Table 9: A long table.\n" + rows))
    sizes = [len(c["text"].split()) for c in paper["chunks"]]
    assert all(n <= library.MAX_WORDS for n in sizes), sizes
    small = [c for c in paper["chunks"] if c["section"] == "1 Intro" and c["text"].startswith("w")]
    assert small and all(len(c["text"].split()) <= library.CHUNK_WORDS for c in small)   # packed up to about 220 words
    table_chunks = [c["text"] for c in paper["chunks"] if c["section"] == "2 Data"]
    assert len(table_chunks) > 1 and all(t.startswith("Table 9: A long table.") for t in table_chunks)   # caption repeats
    assert sum(t.count("\n- ") for t in table_chunks) == 120
    for s in paper["sections"]:   # nothing lost: every word of a section is in its chunks
        text = " ".join(c["text"] for c in paper["chunks"] if c["section"] == s["title"])
        assert sorted(set(s["text"].split())) == sorted(set(text.split()))


# ---- the command line ------------------------------------------------------------
def test_cli_adds_parses_and_lists(tmp_path, capsys):
    one, two, bad = tmp_path / "one.pdf", tmp_path / "two.pdf", tmp_path / "bad.pdf"
    one.write_bytes(make_pdf(["one"]))
    two.write_bytes(make_pdf(["two", "two b"]))
    bad.write_bytes(b"%PDF-1.4 nothing real")
    data = tmp_path / "data"
    code = library.main(["--data-dir", str(data), "add", str(one), str(two), str(bad), str(tmp_path / "missing.pdf")])
    out, err = capsys.readouterr()
    assert code == 1   # one failure to parse and one missing file
    ready = [l for l in out.splitlines() if "  ready  " in l]
    assert len(ready) == 2 and any("2 pages" in l for l in ready)
    assert [l for l in out.splitlines() if "  failed  " in l] and "missing.pdf" in err
    assert library.main(["add", str(one), "--data-dir", str(data)]) == 0   # same bytes again; the option may follow the command
    assert "already in the library as" in capsys.readouterr().out
    assert library.main(["list", "--data-dir", str(data)]) == 0
    listed = capsys.readouterr().out.strip().splitlines()
    assert len(listed) == 3 and sum("  ready  " in l for l in listed) == 2


def test_cli_adds_an_arxiv_id(tmp_path, capsys, net):
    net.reply = Reply(make_pdf(["arxiv text"]))
    assert library.main(["--data-dir", str(tmp_path), "add", "--arxiv", "2401.00001", "2401.00002x"]) == 1
    out, err = capsys.readouterr()
    assert "arxiv 2401.00001: added" in out and "2401.00001  ready" in out
    assert "not an arXiv id" in err
