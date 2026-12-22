"""library.py: packages, ids, the worker, arXiv adds and the blocks.json adapter."""
import hashlib
import io
import json
import os
import shutil
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

import library
import pdfparse
import tableread as T
from conftest import FIX, PAPER_ID, make_package, make_pdf
from standin import wait_for

GOOD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


@pytest.fixture
def lib(tmp_path):
    return library.Library(tmp_path / "library", parallel=1)   # one worker: the tests below expect a fixed order


def wait_for(cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def synth():
    return json.loads((FIX / "synth" / "blocks.json").read_text())


READY_BLOCKS = "json.dump({'title': %r, 'pages': [{}] * %d, 'quality': {'low_quality': %r, 'flagged_pages': %r}}, open(sys.argv[2] + '/blocks.json', 'w'))"


def fake_child(monkeypatch, code, only=None):
    """Run `code` in the child process instead of pdfparse.py (it sees sys.argv like the parser: pdf,
    out dir, --id, id, --progress), for the paper ids in `only`, or for all of them."""
    real = library.parser_command

    def command(pdf, out, pid):
        if only is not None and pid not in only:
            return real(pdf, out, pid)
        return [sys.executable, "-c", "import json, os, sys, time\n" + code, str(pdf), str(out), "--id", pid, "--progress"]
    monkeypatch.setattr(library, "parser_command", command)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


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


def test_a_stray_file_with_the_ids_name_is_a_clear_409_and_stays_untouched(lib):
    data = make_pdf(["stray"])
    pid = f"a-{hashlib.sha256(data).hexdigest()[:8]}"
    lib.root.mkdir(parents=True)
    (lib.root / pid).write_text("not a folder")
    with pytest.raises(library.LibraryError, match="already used") as e:
        lib.add_pdf(data, "a.pdf")
    assert e.value.status == 409 and (lib.root / pid).read_text() == "not a folder" and lib.list_papers() == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder permissions")
def test_a_data_folder_that_cannot_be_written_is_a_clear_500(lib):
    lib.root.mkdir(parents=True)
    lib.root.chmod(0o500)
    try:
        with pytest.raises(library.LibraryError, match="could not create") as e:
            lib.add_pdf(make_pdf(), "a.pdf")
        assert e.value.status == 500
    finally:
        lib.root.chmod(0o700)


@pytest.mark.parametrize("bad", ["\uff12\uff14\uff10\uff11.\uff10\uff10\uff10\uff10\uff11", "2401.00001v1234", "2401.00001v", "٢٤٠١.٠٠٠٠١",
                                 "2401.000", "2401.000011", " 2401.00001x"])
def test_arxiv_ids_are_ascii_digits_with_a_short_version(lib, net, bad):
    net.reply = AssertionError("must not be called")
    with pytest.raises(library.LibraryError, match="not an arXiv id"):
        lib.add_arxiv(bad)
    assert net.urls == []


def test_figure_names_with_other_digits_are_refused(lib):
    make_package(lib.root, PAPER_ID, synth())
    assert lib.figure_path(PAPER_ID, "b3.png") and lib.figure_path(PAPER_ID, "b\uff13.png") is None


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


def test_remove_is_refused_while_the_worker_parses_it(lib):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    lib._update(meta["id"], state="parsing")
    lib._current.add(meta["id"])   # what the worker sets while its child runs
    with pytest.raises(library.LibraryError, match="being parsed") as e:
        lib.remove(meta["id"])
    assert e.value.status == 409 and (lib.root / meta["id"]).is_dir()
    lib._current.clear()
    lib._update(meta["id"], state="failed")
    lib.remove(meta["id"])
    assert lib.list_papers() == []


def test_a_paper_left_parsing_by_a_dead_process_can_be_removed(lib):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    lib._update(meta["id"], state="parsing")   # nobody is parsing it and nobody holds the library lock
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


def test_a_crashing_parser_fails_only_that_paper(lib, monkeypatch):
    first = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    second = lib.add_pdf(make_pdf(["b"]), "b.pdf")
    lib._update(first["id"], added="2026-01-01T00:00:00+00:00")
    fake_child(monkeypatch, "raise RuntimeError('boom')", only=[first["id"]])
    lib.parse_next()
    lib.parse_next()
    assert lib.get(first["id"])["state"] == "failed"
    assert lib.get(first["id"])["error"] == "the parser stopped unexpectedly"
    assert lib.get(second["id"])["state"] == "ready"


def test_the_childs_error_line_is_the_message(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    fake_child(monkeypatch, "print('Traceback noise', file=sys.stderr)\nprint('error: the PDF needs a password\\nand more', file=sys.stderr)\nsys.exit(1)")
    lib.parse_next()
    assert lib.get(meta["id"])["error"] == "the PDF needs a password"
    assert lib.get(meta["id"])["progress"] is None


def test_a_real_pdf_error_comes_through_the_child(lib):
    pdf = make_pdf()
    import pymupdf
    doc = pymupdf.open(stream=pdf)
    locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    meta = lib.add_pdf(locked, "locked.pdf")
    lib.parse_next()
    assert lib.get(meta["id"])["state"] == "failed" and "password" in lib.get(meta["id"])["error"]


def test_a_child_that_prints_no_valid_result_is_a_failure(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    fake_child(monkeypatch, "open(sys.argv[2] + '/blocks.json', 'w').write('{\"pages\": 3}')")   # exit 0 but no quality
    lib.parse_next()
    assert lib.get(meta["id"])["state"] == "failed" and lib.get(meta["id"])["error"] == "the parser stopped unexpectedly"


def test_progress_is_written_at_most_about_twice_a_second(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    writes = []
    real_update = lib._update

    def spy(pid, **fields):
        if "progress" in fields:
            writes.append(fields["progress"])
        return real_update(pid, **fields)
    monkeypatch.setattr(lib, "_update", spy)
    fake_child(monkeypatch, "for i in range(1, 201): print('progress', i, 200, flush=True)\n" + READY_BLOCKS % ("", 200, False, []))
    lib.parse_next()
    progress_writes = [w for w in writes if w]
    assert 1 <= len(progress_writes) <= 4 and progress_writes[-1] == {"done": 200, "total": 200}   # the first, the last, maybe one between


def test_progress_lines_of_the_child_reach_the_callback_and_the_meta(lib):
    meta = lib.add_pdf(make_pdf(["a", "b", "c"]), "three.pdf")
    seen = []
    lib.parse_next(lambda d, t: seen.append((d, t)))
    assert seen == [(1, 3), (2, 3), (3, 3)] and lib.get(meta["id"])["progress"] == {"done": 3, "total": 3}


def test_low_quality_and_flagged_pages_are_copied_from_the_parse(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    fake_child(monkeypatch, READY_BLOCKS % ("A Real Title", 4, True, [{"page": 1}, {"page": 3}]))
    lib.parse_next()
    got = lib.get(meta["id"])
    assert got["state"] == "ready" and got["low_quality"] is True and got["flagged_pages"] == 2
    assert got["title"] == "A Real Title" and got["pages"] == 4


def test_a_rename_that_lands_while_the_parse_finishes_is_not_overwritten(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    pid = meta["id"]
    data = {"title": "Parsed Title", "pages": [{}], "quality": {"low_quality": False, "flagged_pages": []}}
    real_get, armed, renamers = lib.get, [], []

    def run_parser(p, progress):
        armed.append(1)   # only the reads after the parse count, not the ones that claimed the paper
        return data

    monkeypatch.setattr(lib, "_run_parser", run_parser)

    def get(p):
        got = real_get(p)
        if armed:   # the rename lands right after the worker read the title: the window the lock closes
            armed.clear()
            t = threading.Thread(target=lambda: lib.rename(pid, "Mine"))
            renamers.append(t)
            t.start()
            t.join(0.5)   # unlocked it finishes here; locked it waits for the worker
        return got

    monkeypatch.setattr(lib, "get", get)
    lib.parse_next()
    renamers[0].join(5)
    got = real_get(pid)
    assert got["state"] == "ready" and got["title"] == "Mine" and got["title_custom"] is True


def test_the_title_falls_back_to_the_file_name(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "My Notes.pdf")
    fake_child(monkeypatch, READY_BLOCKS % ("", 1, False, []))
    lib.parse_next()
    assert lib.get(meta["id"])["title"] == "My Notes"


def test_the_child_runs_pdfparse_with_the_documented_command(lib, tmp_path):
    cmd = library.parser_command(tmp_path / "p.pdf", tmp_path / "out", "pid")
    assert cmd == [sys.executable, str(library.PDFPARSE), str(tmp_path / "p.pdf"), str(tmp_path / "out"), "--id", "pid", "--progress"]
    assert library.PDFPARSE.name == "pdfparse.py" and library.PDFPARSE.is_file()


# ---- limits, crashes and attempts ---------------------------------------------------
HANG = "open(sys.argv[2] + '/child.pid', 'w').write(str(os.getpid()))\nprint('progress', 1, 2, flush=True)\ntime.sleep(600)"


def test_a_parse_that_hangs_is_failed_by_the_limit_and_the_next_paper_parses(lib, monkeypatch):
    slow = lib.add_pdf(make_pdf(["slow"]), "slow.pdf")
    good = lib.add_pdf(make_pdf(["good"]), "good.pdf")
    lib._update(slow["id"], added="2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(library, "LIMIT_BASE", 1)
    monkeypatch.setattr(library, "LIMIT_PER_PAGE", 0)   # the page count (2) is known from the first progress line
    fake_child(monkeypatch, HANG, only=[slow["id"]])
    t = time.time()
    assert lib.parse_next() == slow["id"]
    assert time.time() - t < 15
    # The one-second limit is for the hung paper only: a real parse of the next one can take several seconds on a loaded machine.
    monkeypatch.setattr(library, "LIMIT_BASE", 120)
    monkeypatch.setattr(library, "LIMIT_PER_PAGE", 5)
    assert lib.parse_next() == good["id"]
    failed = lib.get(slow["id"])
    assert failed["state"] == "failed" and failed["error"] == "the parser took too long" and failed["progress"] is None
    assert lib.get(good["id"])["state"] == "ready"
    child = int((lib.root / slow["id"] / "child.pid").read_text())
    assert wait_for(lambda: not alive(child), 5)   # the child was ended, not left running


def test_a_parse_that_never_says_its_page_count_gets_the_longer_limit(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    monkeypatch.setattr(library, "LIMIT_BASE", 0)
    monkeypatch.setattr(library, "LIMIT_UNKNOWN", 1)
    fake_child(monkeypatch, "time.sleep(600)")
    t = time.time()
    lib.parse_next()
    assert 0.9 < time.time() - t < 10 and lib.get(meta["id"])["error"] == "the parser took too long"


def test_a_child_killed_by_a_signal_fails_the_paper(lib, monkeypatch):
    killed = lib.add_pdf(make_pdf(["k"]), "k.pdf")
    good = lib.add_pdf(make_pdf(["g"]), "g.pdf")
    lib._update(killed["id"], added="2026-01-01T00:00:00+00:00")
    fake_child(monkeypatch, "os.kill(os.getpid(), 9)", only=[killed["id"]])
    lib.parse_next()
    lib.parse_next()
    got = lib.get(killed["id"])
    assert got["state"] == "failed" and got["error"] == "the parser stopped unexpectedly"
    assert lib.get(good["id"])["state"] == "ready"


def test_stop_ends_a_running_child_and_the_paper_goes_back_in_line(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    fake_child(monkeypatch, HANG)
    lib.start()
    assert wait_for(lambda: (lib.root / meta["id"] / "child.pid").is_file())
    child = int((lib.root / meta["id"] / "child.pid").read_text())
    t = time.time()
    lib.stop()
    assert time.time() - t < 15 and not alive(child)
    got = lib.get(meta["id"])
    assert got["state"] == "queued" and got["attempts"] == 0   # a shutdown is not the paper's fault


def test_attempts_are_counted_when_a_parse_starts(lib):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    assert "attempts" not in meta or not meta["attempts"]
    lib._claim()
    assert lib.get(meta["id"])["state"] == "parsing" and lib.get(meta["id"])["attempts"] == 1


def test_on_start_a_paper_started_twice_is_failed_and_one_started_once_is_queued_again(lib):
    once, twice, queued_twice, never = (lib.add_pdf(make_pdf([n]), f"{n}.pdf") for n in "abcd")
    lib._update(once["id"], state="parsing", attempts=1, progress={"done": 1, "total": 5})
    lib._update(twice["id"], state="parsing", attempts=2)
    lib._update(queued_twice["id"], state="queued", attempts=2)
    again = library.Library(lib.root)   # the new process
    assert again.become_owner()
    got = {k: again.get(m["id"]) for k, m in dict(once=once, twice=twice, qt=queued_twice, never=never).items()}
    assert got["once"]["state"] == "queued" and got["once"]["progress"] is None
    for k in ("twice", "qt"):
        assert got[k]["state"] == "failed" and got[k]["error"] == "parsing was interrupted twice"
    assert got["never"]["state"] == "queued"
    again.release()


def test_a_pdf_that_kills_the_process_every_time_is_parsed_twice_at_most(lib, monkeypatch):
    meta = lib.add_pdf(make_pdf(), "a.pdf")
    fake_child(monkeypatch, "pass")
    for run in range(3):   # three launches of the app; each dies while the paper is being parsed
        proc = library.Library(lib.root)
        if proc.become_owner() and proc.get(meta["id"])["state"] == "queued":
            proc._claim()   # ... and the process dies here: no release, the state stays `parsing`
            proc.release()
    assert lib.get(meta["id"])["state"] == "failed" and lib.get(meta["id"])["attempts"] == 2
    assert lib.get(meta["id"])["error"] == "parsing was interrupted twice"


def test_a_failure_while_writing_meta_does_not_kill_the_worker(lib, monkeypatch):
    first = lib.add_pdf(make_pdf(["a"]), "a.pdf")
    lib._update(first["id"], added="2026-01-01T00:00:00+00:00")
    real = library.write_json
    broke = []

    def once(path, data):
        if data.get("state") == "ready" and not broke:
            broke.append(1)
            raise OSError(28, "No space left on device")
        real(path, data)
    monkeypatch.setattr(library, "write_json", once)
    lib.start()
    try:
        assert wait_for(lambda: lib.get(first["id"])["state"] == "failed")
        assert "internal error: OSError" in lib.get(first["id"])["error"]
        second = lib.add_pdf(make_pdf(["b"]), "b.pdf")
        assert wait_for(lambda: lib.get(second["id"])["state"] == "ready")
        assert lib._threads[0].is_alive()
    finally:
        lib.stop()


def test_a_failed_paper_is_retried_when_it_is_added_again(lib, net):
    data = make_pdf(["again"])
    meta = lib.add_pdf(data, "a.pdf")
    lib._update(meta["id"], state="failed", error="the parser took too long", attempts=2)
    again = lib.add_pdf(data, "a.pdf")
    assert again["state"] == "queued" and again["error"] is None and again["attempts"] == 0 and "duplicate" not in again
    assert lib.get(meta["id"])["state"] == "queued" and len(lib.list_papers()) == 1
    lib._update(meta["id"], state="ready")
    assert lib.add_pdf(data, "a.pdf")["duplicate"] is True   # a ready one is still a duplicate
    net.reply = Reply(make_pdf(["arxiv"]))
    first = lib.add_arxiv("2401.00001")
    lib._update(first["id"], state="failed", error="x")
    got = lib.add_arxiv("2401.00001")
    assert got["state"] == "queued" and "duplicate" not in got and len(net.urls) == 1   # not downloaded again


def test_the_worker_wakes_for_a_retried_paper(lib):
    data = make_pdf(["w"])
    meta = lib.add_pdf(data, "w.pdf")
    lib._update(meta["id"], state="failed", error="x")
    lib.start()
    try:
        time.sleep(0.3)
        lib.add_pdf(data, "w.pdf")
        assert wait_for(lambda: lib.get(meta["id"])["state"] == "ready")
    finally:
        lib.stop()


# ---- two processes on one library -----------------------------------------------------
HELPER = "import sys, time\nsys.path.insert(0, %r)\nimport library\nlib = library.Library(sys.argv[1])\nlib.start()\n" \
         "while lib._owner_file is None: time.sleep(0.05)\nprint('owner', flush=True)\nsys.stdin.read()\nlib.stop()\n"


@pytest.fixture
def other_process(tmp_path):
    """A second process that runs a worker on tmp_path/library (and so holds its lock) until stdin closes."""
    root = tmp_path / "library"
    root.mkdir()
    p = subprocess.Popen([sys.executable, "-c", HELPER % str(library.Path(library.__file__).parent), str(root)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "owner"
    yield p
    p.stdin.close()
    p.wait(timeout=30)


def test_only_the_process_that_holds_the_lock_parses(other_process, tmp_path):
    mine = library.Library(tmp_path / "library")
    assert not mine.become_owner()
    meta = mine.add_pdf(make_pdf(["queued by another process"]), "a.pdf")   # stored, not parsed
    assert mine.parse_next() is None and mine.get(meta["id"])["state"] in ("queued", "parsing", "ready")
    assert wait_for(lambda: mine.get(meta["id"])["state"] == "ready", 30)   # the holder's worker found it by rescanning
    assert mine.get(meta["id"])["attempts"] == 1
    assert not mine.become_owner()


def test_a_stale_parsing_paper_is_busy_while_a_holder_lives_and_removable_after(other_process, tmp_path):
    mine = library.Library(tmp_path / "library")
    meta = mine.add_pdf(make_pdf(["x"]), "x.pdf")
    assert wait_for(lambda: mine.get(meta["id"])["state"] == "ready", 30)
    mine._update(meta["id"], state="parsing")   # as if the holder were parsing it
    with pytest.raises(library.LibraryError) as e:
        mine.remove(meta["id"])
    assert e.value.status == 409
    other_process.stdin.close()
    other_process.wait(timeout=30)
    mine.remove(meta["id"])   # the holder is gone: what it left half-done can be removed
    assert mine.list_papers() == []


def test_the_cli_only_stores_the_pdfs_when_another_process_holds_the_lock(other_process, tmp_path, capsys):
    pdf = tmp_path / "cli.pdf"
    pdf.write_bytes(make_pdf(["from the command line"]))
    assert library.main(["--data-dir", str(tmp_path), "add", str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "another process is running the library" in out and "  ready  " not in out
    mine = library.Library(tmp_path / "library")
    assert wait_for(lambda: [m["state"] for m in mine.list_papers()] == ["ready"], 30)


def test_the_lock_is_released_when_the_owner_is_released(tmp_path):
    a, b = library.Library(tmp_path / "library"), library.Library(tmp_path / "library")
    assert a.become_owner() and not b.become_owner()
    a.release()
    assert b.become_owner()
    b.release()


def test_a_second_process_never_parses_a_paper_twice(tmp_path):
    root = tmp_path / "library"
    a = library.Library(root)
    meta = a.add_pdf(make_pdf(["once"]), "once.pdf")
    b = library.Library(root)
    assert a.parse_next() == meta["id"] and b.parse_next() is None   # b cannot take the lock a holds
    assert a.get(meta["id"])["attempts"] == 1
    a.release()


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
    assert not any(t.is_alive() for t in lib._threads)


def test_the_worker_parses_one_paper_at_a_time(lib, monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()
    real = lib._run_parser

    def counted(pid, progress):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        try:
            return real(pid, progress)
        finally:
            with lock:
                running[0] -= 1
    monkeypatch.setattr(lib, "_run_parser", counted)
    ids = [lib.add_pdf(make_pdf([str(i)]), f"p{i}.pdf")["id"] for i in range(3)]
    lib.start()
    try:
        assert wait_for(lambda: all(lib.get(i)["state"] == "ready" for i in ids))
    finally:
        lib.stop()
    assert peak[0] == 1


# ---- several papers at once ---------------------------------------------------------
# A child that stays until its folder holds a file `go`: the test decides when it ends, no timing involved.
# It counts its own starts in `starts` and gives up after about two minutes so a failing test leaves no child.
GATED = ("open(sys.argv[2] + '/child.pid', 'w').write(str(os.getpid()))\nopen(sys.argv[2] + '/starts', 'a').write('x')\n"
         "print('progress', 1, 2, flush=True)\n"
         "for _ in range(2400):\n    if os.path.exists(sys.argv[2] + '/go'):\n        break\n    time.sleep(0.05)\n"
         + READY_BLOCKS % ("T", 2, False, []))
SILENT_HANG = "open(sys.argv[2] + '/child.pid', 'w').write(str(os.getpid()))\ntime.sleep(600)"


def add_papers(lib, n):
    ids = []
    for i in range(n):
        ids.append(lib.add_pdf(make_pdf([f"page {i}"]), f"p{i}.pdf")["id"])
        lib._update(ids[-1], added=f"2026-01-01T00:00:0{i}+00:00")   # a fixed order, oldest first
    return ids


def running(lib, ids):
    return [i for i in ids if (lib.root / i / "child.pid").is_file() and lib.get(i)["state"] == "parsing"]


def release_children(lib, ids):
    for i in ids:
        (lib.root / i / "go").write_text("")


@pytest.mark.parametrize("cpus, expected", [(None, 1), (1, 1), (2, 1), (4, 2), (8, 4), (64, 4)])
def test_the_default_number_of_parallel_parses_is_half_the_cores_up_to_four(tmp_path, monkeypatch, cpus, expected):
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert library.Library(tmp_path).parallel == expected
    assert library.Library(tmp_path, parallel=3).parallel == 3


def test_three_papers_are_parsing_at_the_same_moment(tmp_path, monkeypatch):
    lib = library.Library(tmp_path / "library", parallel=3)
    fake_child(monkeypatch, GATED)
    ids = add_papers(lib, 3)
    lib.start()
    try:
        assert wait_for(lambda: len(running(lib, ids)) == 3, 60), [lib.get(i)["state"] for i in ids]
        assert wait_for(lambda: all(lib.get(i)["progress"] == {"done": 1, "total": 2} for i in ids), 60)
        for i in ids:   # none of them can be removed meanwhile
            with pytest.raises(library.LibraryError, match="being parsed"):
                lib.remove(i)
        assert lib._current == set(ids)
        release_children(lib, ids)
        assert wait_for(lambda: all(lib.get(i)["state"] == "ready" for i in ids), 60)
    finally:
        lib.stop()
    assert lib._current == set() and all(lib.get(i)["attempts"] == 1 for i in ids)


def test_a_hanging_paper_fails_by_its_limit_while_the_others_keep_parsing_and_become_ready(tmp_path, monkeypatch):
    lib = library.Library(tmp_path / "library", parallel=3)
    slow, b, c = add_papers(lib, 3)
    monkeypatch.setattr(library, "LIMIT_UNKNOWN", 1)   # only the hung child never says its page count
    fake_child(monkeypatch, SILENT_HANG, only=[slow])
    fake_child(monkeypatch, GATED, only=[b, c])
    lib.start()
    try:
        assert wait_for(lambda: lib.get(slow)["state"] == "failed", 60)
        assert lib.get(slow)["error"] == "the parser took too long"
        assert running(lib, [b, c]) == [b, c]   # the others were never disturbed
        release_children(lib, [b, c])
        assert wait_for(lambda: all(lib.get(i)["state"] == "ready" for i in (b, c)), 60)
    finally:
        lib.stop()
    child = int((lib.root / slow / "child.pid").read_text())
    assert wait_for(lambda: not alive(child), 10)


def test_stop_during_three_parses_ends_every_child_and_queues_all_three_without_an_attempt(tmp_path, monkeypatch):
    lib = library.Library(tmp_path / "library", parallel=3)
    fake_child(monkeypatch, GATED)
    ids = add_papers(lib, 3)
    lib.start()
    assert wait_for(lambda: len(running(lib, ids)) == 3, 60)
    children = [int((lib.root / i / "child.pid").read_text()) for i in ids]
    lib.stop()
    assert not any(alive(c) for c in children) and not any(t.is_alive() for t in lib._threads)
    for i in ids:
        got = lib.get(i)
        assert got["state"] == "queued" and got["attempts"] == 0 and got["progress"] is None
    assert lib._current == set()


def test_six_queued_papers_with_three_workers_are_each_parsed_once_and_never_more_than_three_at_a_time(tmp_path, monkeypatch):
    lib = library.Library(tmp_path / "library", parallel=3)
    fake_child(monkeypatch, GATED)
    ids = add_papers(lib, 6)
    lib.start()
    try:
        assert wait_for(lambda: len(running(lib, ids)) == 3, 60)
        assert running(lib, ids) == ids[:3]   # oldest first
        assert [lib.get(i)["state"] for i in ids[3:]] == ["queued"] * 3   # the children are held: nothing else may start
        release_children(lib, ids)
        assert wait_for(lambda: all(lib.get(i)["state"] == "ready" for i in ids), 60)
    finally:
        lib.stop()
    assert [(lib.root / i / "starts").read_text() for i in ids] == ["x"] * 6   # one child each
    assert [lib.get(i)["attempts"] for i in ids] == [1] * 6


def test_with_parallel_one_the_second_paper_waits_for_the_first(tmp_path, monkeypatch):
    lib = library.Library(tmp_path / "library", parallel=1)
    fake_child(monkeypatch, GATED)
    first, second = add_papers(lib, 2)
    lib.start()
    try:
        assert wait_for(lambda: running(lib, [first]) == [first], 60)
        assert lib.get(second)["state"] == "queued" and not (lib.root / second / "child.pid").exists()   # its child would have started
        release_children(lib, [first, second])
        assert wait_for(lambda: lib.get(second)["state"] == "ready", 60)
    finally:
        lib.stop()
    assert lib.get(first)["state"] == "ready"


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


def headed(*specs):
    """Heading blocks from (id, title, parent id) with one paragraph each; the sections list goes with them."""
    blocks, sections = [], []
    for i, (sid, title, parent) in enumerate(specs):
        sections.append({"id": sid, "title": title, "level": 1, "zone": "body", "page": 1, "parent": parent})
        blocks.append(block(2 * i + 1, "heading", title, section=sid))
        blocks.append(block(2 * i + 2, "paragraph", f"Text of {sid}.", section=sid))
    return {"title": "T", "sections": sections, "blocks": blocks}


def test_repeated_section_titles_are_qualified_by_their_parent_and_numbered_when_still_equal():
    paper = library.paper_from_blocks(headed(
        ("s1", "1 Method", None), ("s2", "Analysis", "s1"), ("s3", "2 Results", None), ("s4", "Analysis", "s3"),
        ("s5", "Analysis", "s3"), ("s6", "Analysis", "s3"), ("s7", "3 Notes", None), ("s8", "3 Notes", None),
        ("s9", "Unique", "s3")), "pid")
    assert [s["title"] for s in paper["sections"]] == [
        "1 Method", "1 Method › Analysis", "2 Results", "2 Results › Analysis", "2 Results › Analysis (2)",
        "2 Results › Analysis (3)", "3 Notes", "3 Notes (2)", "Unique"]
    assert len({s["title"] for s in paper["sections"]}) == len(paper["sections"])
    assert {c["section"] for c in paper["chunks"]} <= {s["title"] for s in paper["sections"]}   # chunks follow the new titles


def test_unique_titles_are_left_alone():
    paper = library.paper_from_blocks(headed(("s1", "1 Intro", None), ("s2", "Setup", "s1"), ("s3", "2 Data", None)), "pid")
    assert [s["title"] for s in paper["sections"]] == ["1 Intro", "Setup", "2 Data"]


def test_read_section_reaches_every_section_that_shared_a_title(app, tmp_path, monkeypatch):
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    blocks = headed(("s1", "1 Method", None), ("s2", "Analysis", "s1"), ("s3", "2 Results", None),
                    ("s4", "Analysis", "s3"), ("s5", "Analysis", "s3"))
    make_package(tmp_path / "library", "dup-paper", blocks)
    got = {q: app.tool_read_section({"section": q}, "dup-paper") for q in
           ("1 Method › Analysis", "2 Results › Analysis", "2 Results › Analysis (2)")}
    assert "Text of s2." in got["1 Method › Analysis"] and "Text of s4." in got["2 Results › Analysis"]
    assert "Text of s5." in got["2 Results › Analysis (2)"] and "Text of s4." not in got["2 Results › Analysis (2)"]
    listing = app.tool_read_section({}, "dup-paper")
    assert listing.count("Analysis") == 3


def test_a_table_with_a_label_but_no_caption_block_gets_the_label_as_its_caption(app, tmp_path, monkeypatch):
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    blocks = {"title": "T", "sections": [], "blocks": [
        block(1, "heading", "1 Results"),
        block(2, "table", "- Name = a; Score = 1\n- Name = b; Score = 2", label="Table 2"),
        block(3, "caption", "Table 3: Has its caption.", label="Table 3"),
        block(4, "table", "- Name = c; Score = 3", label="Table 3", caption="b3")]}
    paper = library.paper_from_blocks(blocks, "pid")
    assert paper["sections"][0]["text"].split("\n\n")[0] == "Table 2:\n- Name = a; Score = 1\n- Name = b; Score = 2"
    assert paper["sections"][0]["text"].count("Table 3:") == 1   # a caption block still wins
    make_package(tmp_path / "library", "lab-paper", blocks)
    out = app.tool_get_table({"number": "2"}, "lab-paper")
    assert "Name = a; Score = 1" in out and "Name = b; Score = 2" in out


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


# ---- the app being told to stop --------------------------------------------------
SERVER = """
import sys
sys.path.insert(0, sys.argv[1])
import library, tutor
code = sys.argv[5]
library.parser_command = lambda pdf, out, pid: [sys.executable, "-c", code, str(pdf), str(out), "--id", pid, "--progress"]
sys.argv = ["tutor.py", "--engine", "http://127.0.0.1:9", "--port", sys.argv[2], "--data-dir", sys.argv[3],
            "--context-dir", sys.argv[4], "--quiet"]
tutor.main()
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_stopping_the_app_while_a_paper_is_parsing_ends_the_parser_child(tmp_path, context_dir, sig):
    from conftest import ROOT, free_port
    lib = library.Library(tmp_path / "library")
    meta = lib.add_pdf(make_pdf(["a page"]), "slow.pdf")
    pidfile = tmp_path / "library" / meta["id"] / "child.pid"
    server = subprocess.Popen([sys.executable, "-c", SERVER, str(ROOT), str(free_port()), str(tmp_path), str(context_dir),
                               "import os, sys, time\nopen(sys.argv[2] + '/child.pid', 'w').write(str(os.getpid()))\n"
                               "print('progress', 1, 2, flush=True)\ntime.sleep(600)"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        assert wait_for(lambda: pidfile.exists() and pidfile.read_text().strip(), timeout=30), server.stderr
        child = int(pidfile.read_text())
        assert alive(child)
        server.send_signal(sig)
        server.wait(timeout=45)
        assert wait_for(lambda: not alive(child), timeout=10), "the parser child outlived the app"
    finally:
        if server.poll() is None:   # only the processes this test started
            server.kill()
            server.wait()
        if child and alive(child):
            os.kill(child, signal.SIGKILL)
        server.stderr.close()


def test_a_stop_during_start_up_still_ends_a_parser_child_that_already_exists(tmp_path, context_dir):
    """The library's worker starts a parse child before the app is serving; a SIGTERM that lands then used to take
    the default action (the process ended at once, the child kept running). The stop is sent from inside start-up, at
    the exact point after the child exists, so the test does not depend on timing."""
    from conftest import ROOT, free_port
    lib = library.Library(tmp_path / "library")
    meta = lib.add_pdf(make_pdf(["a page"]), "slow.pdf")
    pidfile = tmp_path / "library" / meta["id"] / "child.pid"
    script = SERVER.replace("sys.argv = [", """pidfile = sys.argv[3] + "/library/" + sys.argv[6] + "/child.pid"
import os, signal, time
def stop_once_the_child_exists(*a, **k):
    end = time.time() + 30
    while time.time() < end and not (os.path.exists(pidfile) and open(pidfile).read().strip()):
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(5)   # the interrupt arrives here when it is handled; if it is not, the process is already gone
tutor.chat_store = stop_once_the_child_exists
sys.argv = [""", 1)
    server = subprocess.Popen([sys.executable, "-c", script, str(ROOT), str(free_port()), str(tmp_path), str(context_dir),
                               "import os, sys, time\nopen(sys.argv[2] + '/child.pid', 'w').write(str(os.getpid()))\n"
                               "print('progress', 1, 2, flush=True)\ntime.sleep(600)", meta["id"]],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    child = None
    try:
        server.wait(timeout=45)
        assert pidfile.exists(), server.stderr.read()
        child = int(pidfile.read_text())
        assert wait_for(lambda: not alive(child), timeout=10), "the parser child outlived the app"
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
        if child and alive(child):
            os.kill(child, signal.SIGKILL)
        server.stderr.close()


# ---- parsing again after the parser changed ------------------------------------------------------
def parsed(tmp_path, **kw):
    """A library with one ready paper whose blocks.json says an older parser made it."""
    lib = library.Library(tmp_path / "library", parallel=1, **kw)
    pid = lib.add_pdf(make_pdf(("One line of the first page.", "Another line on the second page.")), "p.pdf")["id"]
    assert lib.parse_next() == pid
    return lib, pid


def age(lib, pid, **change):
    path = lib.blocks_path(pid)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parser"] = {**pdfparse.PARSER, "version": "0"}
    for b in data["blocks"]:
        b.update(change)
    path.write_text(json.dumps(data))
    return data


def test_a_paper_made_by_an_older_parser_is_parsed_again_and_keeps_its_custom_title(tmp_path):
    heard = []
    lib, pid = parsed(tmp_path)
    lib.reparsed = lambda *a: heard.append(a)
    assert lib.reparse_next() is None   # made by this parser: nothing to do
    lib.rename(pid, "My own title")
    fresh = json.loads(lib.blocks_path(pid).read_text())
    age(lib, pid)
    before = lib.load_paper(pid)
    assert lib.reparse_next() == pid
    now = json.loads(lib.blocks_path(pid).read_text())
    assert now["parser"] == pdfparse.PARSER and now["blocks"] == fresh["blocks"] and before["title"] == "My own title"
    meta = lib.get(pid)
    assert meta["state"] == "ready" and meta["title"] == "My own title" and "reparse" not in meta
    assert not (lib.root / library.REPARSE / pid).exists() and lib.reparse_next() is None
    assert heard == [(pid,)] and "remap" not in meta


def test_a_paper_stays_usable_while_and_after_a_second_parse_that_fails_and_it_is_not_retried(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    age(lib, pid)
    text, seen = lib.load_paper(pid), []
    fake_child(monkeypatch, "print('error: broken', file=sys.stderr); sys.exit(1)")
    real = library.Library._run_parser

    def during(self, *a):
        seen.append((self.get(pid)["state"], self.load_paper(pid) == text))
        return real(self, *a)
    monkeypatch.setattr(library.Library, "_run_parser", during)
    assert lib.reparse_next() == pid and seen == [("ready", True)]
    assert lib.get(pid)["state"] == "ready" and lib.load_paper(pid) == text
    assert lib.reparse_next() is None and len(seen) == 1
    monkeypatch.setattr(pdfparse, "PARSER", {"name": "fast", "version": "next"})   # a newer parser gets its own try
    assert lib.reparse_next() == pid and len(seen) == 2


def test_a_paper_deleted_while_it_is_parsed_again_stays_deleted(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    age(lib, pid)
    real = library.Library._run_parser

    def deleted(self, *a):
        data = real(self, *a)
        self.remove(pid)
        return data
    monkeypatch.setattr(library.Library, "_run_parser", deleted)
    assert lib.reparse_next() == pid
    assert not (lib.root / pid).exists() and lib.list_papers() == []


def pb(i, text, y=0, page=1, type="paragraph"):
    return {"id": i, "type": type, "text": text, "page": page, "bbox": [0, y, 9, y + 9]}


def test_an_id_is_kept_only_where_the_block_still_holds_the_quoted_text():
    at = library.place_block
    blocks = [pb("b1", "Alpha beta, gam-ma."), pb("b2", "delta"), pb("b3", "delta", 20), pb("b4", "Results", page=9)]
    assert at(1, "beta gamma", "b1", blocks) == "b1"          # letters and digits only
    assert at(1, "beta gamma", "b2", blocks) == "b1"          # another block has that id now: the one that holds it
    assert at(1, "delta", "b3", blocks, [[0, 22, 5, 25]]) == "b3"
    assert at(1, "delta", "b9", blocks) is None               # two hold it
    assert at(1, "delta", "b9", blocks, [[0, 22, 5, 25]]) == "b3"   # where the highlight is tells them apart
    assert at(1, "not there", "b1", blocks) is None
    assert at(1, "delta", "b2", blocks) is None              # nothing tells them apart, so not the old one either
    assert at(1, "", "b1", blocks) is None and at(1, "= + \u2264", "b1", [pb("b1", "unrelated")]) is None
    numbers = [pb("b1", "at 1600 degrees, 1.6 h"), pb("b2", "cone (6)", 20)]
    assert at(1, "6", "b1", numbers) == "b2" and at(1, "160", "b1", numbers) is None
    assert at(1, "1.6 h", "b9", numbers) == "b1" and at(1, "con", "b2", numbers) is None
    # the three wrong matches: a picture that is gone, a heading dropped here and added elsewhere, a twin gone
    assert at(3, "a label", "b1", [pb("b4", "", 600, 3, "figure")]) is None
    assert at(3, "Results", "b1", blocks) is None
    twins = [pb("b1", "x = 1", 300), pb("b2", "x = 1", 700)]
    assert at(1, "x = 1", "b1", twins, [[0, 100, 9, 109]]) is None
    assert at(1, "x = 1", "b1", twins, [[0, 701, 9, 705]]) == "b2"
    # a table's text is rows that name their columns: the words of the quoted row are all in it
    table = [pb("b5", "- Item = P; Score = 12.5\n- Item = Q; Score = 13.0", type="table")]
    assert at(1, "Q 13.0", "b5", table) == "b5" and at(1, "Q 14.0", "b5", table) is None


def test_the_swap_waits_for_the_question_lock_and_the_parse_does_not(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    old = age(lib, pid)
    lib.gate, ran = threading.Lock(), []
    real = library.Library._run_parser

    def parse(self, *a):
        data = real(self, *a)
        ran.append(self.gate.locked())
        return data
    monkeypatch.setattr(library.Library, "_run_parser", parse)
    lib.gate.acquire()   # an answer is being written
    t = threading.Thread(target=lib.reparse_next)
    t.start()
    assert wait_for(lambda: ran, 60)
    time.sleep(0.5)
    assert json.loads(lib.blocks_path(pid).read_text()) == old and t.is_alive()
    lib.gate.release()
    t.join(30)
    assert json.loads(lib.blocks_path(pid).read_text())["parser"] == pdfparse.PARSER and not lib.gate.locked()
    assert ran == [True]


def test_a_parse_by_a_newer_parser_than_the_app_has_is_not_repeated(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    monkeypatch.setattr(pdfparse, "PARSER", {"name": "fast", "version": "0"})   # the app started before the file changed
    before = lib.blocks_path(pid).read_text()
    assert lib.reparse_next() == pid and lib.reparse_next() is None
    assert lib.blocks_path(pid).read_text() == before


@pytest.mark.parametrize("how", ["raise", "kill"])
@pytest.mark.parametrize("call", [1, 2, 3])
def test_a_swap_that_stops_half_way_keeps_the_figures_and_blocks_of_one_parse(tmp_path, monkeypatch, call, how):
    lib, pid = parsed(tmp_path)
    old = age(lib, pid)
    pkg = lib.root / pid
    (pkg / "figures").mkdir(exist_ok=True)
    (pkg / "figures" / "b9.png").write_bytes(b"old")
    real, seen = os.replace, []

    def stop(a, b):
        if str(b).startswith(str(pkg)) and Path(b).name in ("figures", "figures.old", "blocks.json"):
            seen.append(b)
            if len(seen) == call:
                if how == "kill":
                    os._exit(9)
                raise OSError(28, "No space left")
        return real(a, b)
    if how == "raise":
        monkeypatch.setattr(library.os, "replace", stop)
        lib.reparse_next()
        monkeypatch.setattr(library.os, "replace", real)
    else:
        child = os.fork()
        if child == 0:
            library.os.replace = stop
            lib.reparse_next()
            os._exit(0)
        assert os.waitpid(child, 0)[1] >> 8 == 9
        lib.release()
        lib = library.Library(lib.root, parallel=1)
        assert lib.become_owner()
    assert json.loads(lib.blocks_path(pid).read_text()) == old
    assert (pkg / "figures" / "b9.png").read_bytes() == b"old" and not (pkg / "figures.old").exists()
    lib.release()


def test_old_figures_that_could_not_be_moved_back_are_still_there_after_a_restart(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    old = age(lib, pid)
    pkg = lib.root / pid
    (pkg / "figures").mkdir(exist_ok=True)
    (pkg / "figures" / "b9.png").write_bytes(b"old")
    real = os.replace

    def refuse(a, b):
        if str(b) == str(pkg / "figures"):   # neither the new figures nor the old ones can be moved in
            raise OSError(5, "I/O error")
        return real(a, b)
    monkeypatch.setattr(library.os, "replace", refuse)
    lib.reparse_next()
    monkeypatch.setattr(library.os, "replace", real)
    lib.release()
    lib = library.Library(lib.root, parallel=1)
    assert lib.become_owner()
    assert (pkg / "figures" / "b9.png").read_bytes() == b"old" and not (pkg / "figures.old").exists()
    assert json.loads(lib.blocks_path(pid).read_text()) == old
    lib.release()


def test_a_meta_json_that_cannot_be_written_does_not_hold_back_what_follows_a_new_parse(tmp_path, monkeypatch, capsys):
    lib, pid = parsed(tmp_path)
    age(lib, pid)
    told, real = [], library.write_json
    lib.reparsed = told.append

    def full(path, data):
        if path.name == "meta.json" and data.get("remap"):
            raise OSError(28, "No space left")
        return real(path, data)
    monkeypatch.setattr(library, "write_json", full)
    assert lib.reparse_next() == pid and told == [pid]
    said = capsys.readouterr().err
    assert "the new text is in" in said and "the old text stays" not in said
    assert json.loads(lib.blocks_path(pid).read_text())["parser"] == pdfparse.PARSER
    lib.release()


@pytest.mark.parametrize("stopped", ["before the chats", "before meta.json"])
def test_what_points_at_blocks_follows_at_the_next_start_when_the_last_run_stopped(tmp_path, stopped):
    lib, pid = parsed(tmp_path)
    age(lib, pid)

    def fails(pid):
        raise OSError("the chats cannot be opened")
    lib.reparsed = fails
    assert lib.reparse_next() == pid and lib.get(pid)["remap"]
    if stopped == "before meta.json":   # blocks.json is in, meta.json is as it was while the parse ran
        meta = lib.get(pid)
        del meta["remap"]
        meta["reparse"] = {"parser": pdfparse.PARSER, "attempts": 1}
        library.write_json(lib.root / pid / "meta.json", meta)
    heard = []
    lib.reparsed = heard.append
    lib.finish_reparsed()
    assert heard == [pid] and "remap" not in lib.get(pid) and "reparse" not in lib.get(pid)
    lib.finish_reparsed()
    assert heard == [pid]


@pytest.mark.parametrize("worse", ["empty", "low quality", "half the words"])
def test_a_new_parse_that_lost_the_paper_does_not_replace_the_old_one(tmp_path, monkeypatch, worse):
    lib, pid = parsed(tmp_path)
    old = age(lib, pid)
    real = library.Library._run_parser

    def parse(self, *a):
        data = real(self, *a)
        if worse == "empty":
            data["blocks"] = []
        elif worse == "low quality":
            data["quality"]["low_quality"] = True
        else:
            data["blocks"] = [{**data["blocks"][0], "text": "One"}]
        return data
    monkeypatch.setattr(library.Library, "_run_parser", parse)
    assert lib.reparse_next() == pid and lib.reparse_next() is None
    assert json.loads(lib.blocks_path(pid).read_text()) == old


def test_a_paper_whose_meta_names_another_folder_is_left_alone(tmp_path):
    lib, pid = parsed(tmp_path)
    age(lib, pid)
    victim = tmp_path / "elsewhere"
    shutil.copytree(lib.root / pid, victim)
    meta = lib.get(pid)
    library.write_json(lib.root / pid / "meta.json", {**meta, "id": str(victim)})
    assert lib.reparse_next() is None and (victim / "blocks.json").exists() and (victim / "paper.pdf").exists()


def test_a_paper_added_again_with_another_pdf_while_it_was_parsed_again_is_not_overwritten(tmp_path, monkeypatch):
    lib, pid = parsed(tmp_path)
    old = age(lib, pid)
    real = library.Library._run_parser

    def parse(self, *a):
        data = real(self, *a)
        library.write_json(lib.root / pid / "meta.json", {**self.get(pid), "sha256": "0" * 64})
        return data
    monkeypatch.setattr(library.Library, "_run_parser", parse)
    assert lib.reparse_next() == pid
    assert json.loads(lib.blocks_path(pid).read_text()) == old


def test_table_readings_follow_their_blocks_to_new_ids(tmp_path):
    store = T.Store(tmp_path / "tables.db")
    v = "0" * 16
    rec = lambda b, text, h: {"block": b, "status": "replaced", "text": text, "jobhash": h}
    store.put("p", v, rec("b1", "one", "a" * 12))
    store.put("p", v, rec("b2", "two", "b" * 12 + ":cafecafe"))
    store.put("p", v, rec("b3", "stale", "c" * 12))
    store.rekey("p", {"b2": "a" * 12, "b3": "b" * 12, "b4": "d" * 12})
    assert {b: r["text"] for b, r in store.get("p", v).items()} == {"b2": "one", "b3": "two"}
    store.rekey("p", {"b2": "a" * 12, "b3": "b" * 12})   # nothing moved: nothing changes
    assert sorted(store.get("p", v)) == ["b2", "b3"]
    store.close()


def test_a_package_another_program_wrote_is_not_parsed_again(tmp_path):
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    assert blocks["parser"]["name"] != pdfparse.PARSER["name"]
    make_package(tmp_path, "hand", blocks)
    assert library.Library(tmp_path).reparse_next() is None
    assert json.loads((tmp_path / "hand" / "blocks.json").read_text()) == blocks
