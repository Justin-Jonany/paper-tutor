"""The library endpoints of tutor.py, served in-process over a real socket, with the fake engine."""
import http.client
import json
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import URLError
from urllib.parse import quote

import pytest

import library
from conftest import PAPER_ID, TEST_NOTES, FIX, Tutor, ask, make_package, make_pdf
from fake_engine import call, say
from test_library import Reply, net, wait_for  # noqa: F401  (net is a fixture)

PDF = b"%PDF-1.4\n" + bytes(range(256)) * 4 + b"\n%%EOF\n"   # not parseable, but it is what the file endpoint sends
PDF_TYPE = {"Content-Type": "application/pdf"}


@pytest.fixture
def server(app, tmp_path, monkeypatch):
    """A tutor Handler on a free port over an empty library in tmp_path (the worker is not running)."""
    monkeypatch.setitem(app.CFG, "data_dir", tmp_path)
    monkeypatch.setattr("sys.argv", ["tutor.py", "--quiet"])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    t = Tutor(None, srv.server_address[1])
    t.app, t.lib, t.dir = app, app.lib(), tmp_path
    yield t
    srv.shutdown()
    srv.server_close()
    t.lib.stop()


def api(server, method, path, body=None, headers=None):
    c, r = server.request(method, path, raw=body, headers=headers)
    try:
        data = r.read()
    finally:
        c.close()
    return r.status, r, data


def jget(server, path, **kw):
    status, r, data = api(server, "GET", path, **kw)
    return status, json.loads(data)


def upload(server, data, name="paper.pdf", headers=None):
    return api(server, "POST", f"/api/papers?name={quote(name)}", data, {**PDF_TYPE, **(headers or {})})


def raw_request(server, request_bytes):
    """Send bytes as they are (no header added) and return the status and body of the answer."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=10) as s:
        s.sendall(request_bytes)
        s.shutdown(socket.SHUT_WR)
        chunks = []
        while chunk := s.recv(65536):
            chunks.append(chunk)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    return int(head.split()[1]), body


# ---- listing and uploading ------------------------------------------------------
def test_empty_library_is_an_empty_list(server):
    assert jget(server, "/api/papers") == (200, [])


def test_upload_returns_the_entry_and_the_paper_becomes_ready(server):
    server.lib.start()
    data = make_pdf(["Uploaded text."])
    status, r, body = upload(server, data, "My File.pdf")
    entry = json.loads(body)
    assert status == 201 and r.getheader("Content-Type") == "application/json"
    assert entry["id"].startswith("my-file-") and entry["state"] in ("queued", "parsing", "ready")
    assert entry["source"] == "upload" and set(entry) >= {"id", "title", "state", "progress", "error", "pages",
                                                          "low_quality", "flagged_pages", "source", "added"}
    assert wait_for(lambda: jget(server, "/api/papers")[1][0]["state"] == "ready")
    ready = jget(server, "/api/papers")[1][0]
    assert ready["pages"] == 1 and ready["error"] is None and ready["progress"] == {"done": 1, "total": 1}
    assert ready["files"] == [{"name": "system.md", "status": "ok"}, {"name": "profile.md", "status": "missing"}]   # no notes entry of its own
    # the same bytes again: the existing paper, 200 and not 201
    status, _, body = upload(server, data, "other name.pdf")
    assert status == 200 and json.loads(body)["id"] == entry["id"] and len(jget(server, "/api/papers")[1]) == 1


def test_upload_name_is_percent_decoded_and_optional(server):
    assert json.loads(upload(server, make_pdf(["a"]), "Étude n°1 – final.pdf")[2])["id"].startswith("tude-n-1-final-")
    status, _, body = api(server, "POST", "/api/papers", make_pdf(["b"]), PDF_TYPE)   # no name at all
    assert status == 201 and json.loads(body)["id"].startswith("paper-")
    meta = server.lib.get(json.loads(body)["id"])
    assert meta["filename"] == "paper.pdf"


def test_upload_that_is_not_a_pdf(server):
    status, _, body = upload(server, b"hello, I am not a PDF")
    assert status == 400 and "not a PDF" in json.loads(body)["error"]
    assert jget(server, "/api/papers")[1] == []


def test_upload_with_another_content_type_is_refused(server):
    for ctype in ("text/plain", "application/json", "multipart/form-data; boundary=x", "application/x-www-form-urlencoded"):
        status, _, body = api(server, "POST", "/api/papers?name=a.pdf", make_pdf(), {"Content-Type": ctype})
        assert status == 415, ctype
    assert jget(server, "/api/papers")[1] == []


def test_upload_with_parameters_in_the_content_type_is_fine(server):
    assert upload(server, make_pdf(), "a.pdf", {"Content-Type": "Application/PDF; charset=binary"})[0] == 201


def test_upload_needs_a_content_length(server):
    status, body = raw_request(server, b"POST /api/papers?name=a.pdf HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                                       b"Content-Type: application/pdf\r\nConnection: close\r\n\r\n")
    assert status == 411 and "Content-Length" in json.loads(body)["error"]


@pytest.mark.parametrize("length", ["abc", "-5", "1e3", "", "12 34"])
def test_upload_with_a_bad_content_length(server, length):
    status, body = raw_request(server, f"POST /api/papers HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/pdf\r\n"
                                       f"Content-Length: {length}\r\nConnection: close\r\n\r\n%PDF-".encode())
    assert status == 400 and json.loads(body)["error"]
    assert jget(server, "/api/papers")[1] == []


def test_upload_over_the_cap_is_refused_before_the_body_is_read(server):
    declared = library.MAX_PDF + 1
    status, body = raw_request(server, f"POST /api/papers HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/pdf\r\n"
                                       f"Content-Length: {declared}\r\nConnection: close\r\n\r\n%PDF-1.4 only a few bytes".encode())
    assert status == 413 and "larger than" in json.loads(body)["error"]
    assert jget(server, "/api/papers")[1] == []


def test_upload_body_shorter_than_declared_is_a_400(server):
    status, body = raw_request(server, b"POST /api/papers HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/pdf\r\n"
                                       b"Content-Length: 5000\r\nConnection: close\r\n\r\n%PDF-1.4 cut off")
    assert status == 400 and "ended" in json.loads(body)["error"]
    assert jget(server, "/api/papers")[1] == []


def test_upload_body_is_read_in_bounded_chunks(server, monkeypatch):
    monkeypatch.setattr(server.app, "CHUNK", 1000)
    reads = []
    real = server.app.Handler._read_body

    def spy(self, limit):
        orig = self.rfile.read
        self.rfile.read = lambda n=-1: (reads.append(n), orig(n))[1]
        return real(self, limit)
    monkeypatch.setattr(server.app.Handler, "_read_body", spy)
    assert upload(server, b"%PDF-1.4\n" + b"0" * 5000)[0] == 201
    assert reads and all(0 < n <= 1000 for n in reads) and len(reads) > 2


def test_an_error_answer_closes_the_connection(server):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    c.request("POST", "/api/papers", b"not a pdf", PDF_TYPE)
    r = c.getresponse()
    r.read()
    assert r.status == 400 and r.getheader("Connection") == "close"
    c.close()


# ---- arXiv ------------------------------------------------------------------------
def post_arxiv(server, payload):
    return api(server, "POST", "/api/papers/arxiv", json.dumps(payload), {"Content-Type": "application/json"})


def test_arxiv_endpoint_one_result_per_id_and_failures_do_not_stop_the_rest(server, net):
    outcomes = {"2401.00001": Reply(make_pdf(["one"])), "2401.00002": URLError("down"), "2401.00003": Reply(b"<html>"),
                "2401.00004": Reply(make_pdf(["four"]))}
    net.reply = None

    def fake(req, timeout=None):
        out = outcomes[req.full_url.rsplit("/", 1)[1]]
        if isinstance(out, BaseException):
            raise out
        return out
    library.urlopen = fake   # restored by the net fixture's monkeypatch
    status, _, body = post_arxiv(server, {"ids": ["2401.00001", "nope", "2401.00002", "2401.00003", 5, "2401.00004"]})
    results = json.loads(body)["results"]
    assert status == 200 and [r["id"] for r in results] == ["2401.00001", "nope", "2401.00002", "2401.00003", 5, "2401.00004"]
    assert results[0]["added"]["id"] == "2401.00001" and results[0]["added"]["state"] == "queued"
    assert "not an arXiv id" in results[1]["error"] and "could not reach arxiv.org" in results[2]["error"]
    assert "did not return a PDF" in results[3]["error"] and "not an arXiv id" in results[4]["error"]
    assert results[5]["added"]["source"] == "arxiv"
    assert [p["id"] for p in jget(server, "/api/papers")[1]] == ["2401.00001", "2401.00004"]


def test_adding_the_same_arxiv_id_twice_says_it_was_already_there(server, net):
    net.reply = Reply(make_pdf(["kiln"]))
    first = json.loads(post_arxiv(server, {"ids": ["2401.00001"]})[2])["results"][0]["added"]
    second = json.loads(post_arxiv(server, {"ids": ["2401.00001"]})[2])["results"][0]["added"]
    assert "duplicate" not in first and second["duplicate"] is True and second["id"] == first["id"]
    assert all("duplicate" not in e for e in jget(server, "/api/papers")[1])   # list entries never carry it


def test_uploading_the_same_pdf_twice_answers_200_with_the_duplicate_flag(server):
    data = make_pdf(["glaze"])
    status, _, body = upload(server, data)
    assert status == 201 and "duplicate" not in json.loads(body)
    status, _, body = upload(server, data)
    assert status == 200 and json.loads(body)["duplicate"] is True


@pytest.mark.parametrize("payload", [{}, {"ids": []}, {"ids": "2401.00001"}, {"ids": [f"2401.{i:05d}" for i in range(21)]},
                                     [], "x", {"id": "2401.00001"}])
def test_arxiv_endpoint_bad_requests(server, net, payload):
    net.reply = AssertionError("must not be called")
    status, _, body = post_arxiv(server, payload)
    assert status == 400 and "ids" in json.loads(body)["error"] and net.urls == []


def test_arxiv_endpoint_exactly_twenty_ids_is_allowed(server, net):
    net.reply = URLError("down")
    status, _, body = post_arxiv(server, {"ids": [f"2401.{i:05d}" for i in range(20)]})
    assert status == 200 and len(json.loads(body)["results"]) == 20


def test_arxiv_endpoint_invalid_json_body(server):
    assert api(server, "POST", "/api/papers/arxiv", b"{nope", {"Content-Type": "application/json"})[0] == 400


# ---- delete -------------------------------------------------------------------------
def test_delete_removes_a_paper(server):
    entry = json.loads(upload(server, make_pdf(["a"]), "a.pdf")[2])
    assert api(server, "DELETE", f"/api/papers/{entry['id']}")[0:1] == (200,)
    assert jget(server, "/api/papers")[1] == [] and not (server.lib.root / entry["id"]).exists()
    status, _, body = api(server, "DELETE", f"/api/papers/{entry['id']}")
    assert status == 404 and json.loads(body)["error"]


def test_delete_while_parsing_is_a_409(server):
    entry = json.loads(upload(server, make_pdf(["a"]), "a.pdf")[2])
    server.lib._update(entry["id"], state="parsing")
    server.lib._current.add(entry["id"])   # the worker is parsing it
    status, _, body = api(server, "DELETE", f"/api/papers/{entry['id']}")
    assert status == 409 and "being parsed" in json.loads(body)["error"] and (server.lib.root / entry["id"]).is_dir()


def test_delete_needs_a_paper_id(server):
    for path in ("/api/papers", "/api/papers/", "/api/papers/x/pdf", "/api/papers/x/blocks"):
        assert api(server, "DELETE", path)[0] == 404


# ---- the files of a paper ------------------------------------------------------------
@pytest.fixture
def files(server):
    """A ready paper (with a PDF of known bytes, blocks.json and a figure) and a queued one."""
    blocks = json.loads((FIX / "synth" / "blocks.json").read_text())
    make_package(server.lib.root, "ready-paper", blocks, pdf=PDF)
    make_package(server.lib.root, "queued-paper", None, state="queued", pdf=PDF)
    return server


def test_pdf_whole_file(files):
    status, r, data = api(files, "GET", "/api/papers/ready-paper/pdf")
    assert status == 200 and data == PDF
    assert r.getheader("Content-Type") == "application/pdf" and r.getheader("Accept-Ranges") == "bytes"
    assert r.getheader("Content-Length") == str(len(PDF)) and r.getheader("Content-Range") is None


def test_the_pdf_is_there_before_the_paper_is_ready(files):
    assert api(files, "GET", "/api/papers/queued-paper/pdf")[2] == PDF


@pytest.mark.parametrize("header, first, last", [
    ("bytes=0-9", 0, 9), ("bytes=100-199", 100, 199), ("bytes=0-0", 0, 0), ("bytes=-50", len(PDF) - 50, len(PDF) - 1),
    ("bytes=1000-", 1000, len(PDF) - 1), ("bytes=0-", 0, len(PDF) - 1), ("bytes=10-99999999", 10, len(PDF) - 1),
    ("bytes=-99999", 0, len(PDF) - 1), (f"bytes={len(PDF) - 1}-", len(PDF) - 1, len(PDF) - 1), ("  bytes=5-6 ", 5, 6)])
def test_pdf_single_ranges(files, header, first, last):
    status, r, data = api(files, "GET", "/api/papers/ready-paper/pdf", headers={"Range": header})
    assert status == 206 and data == PDF[first:last + 1]
    assert r.getheader("Content-Range") == f"bytes {first}-{last}/{len(PDF)}"
    assert r.getheader("Content-Length") == str(last - first + 1) and r.getheader("Accept-Ranges") == "bytes"
    assert r.getheader("Content-Type") == "application/pdf"


@pytest.mark.parametrize("header", [f"bytes={len(PDF)}-", f"bytes={len(PDF) + 500}-", f"bytes={len(PDF)}-{len(PDF) + 9}",
                                    "bytes=-0"])
def test_pdf_unsatisfiable_ranges_are_416(files, header):
    status, r, _ = api(files, "GET", "/api/papers/ready-paper/pdf", headers={"Range": header})
    assert status == 416 and r.getheader("Content-Range") == f"bytes */{len(PDF)}"


@pytest.mark.parametrize("header", ["bytes=5-2", "bytes=a-b", "bytes=-", "bytes=", "items=0-5", "bytes=0-1,5-6", "0-5",
                                    "bytes=1" + "0" * 30 + "-"])
def test_pdf_ranges_it_does_not_understand_get_the_whole_file(files, header):
    status, r, data = api(files, "GET", "/api/papers/ready-paper/pdf", headers={"Range": header})
    assert status == 200 and data == PDF and r.getheader("Content-Range") is None


def test_pdf_head(files):
    status, r, data = api(files, "HEAD", "/api/papers/ready-paper/pdf")
    assert status == 200 and data == b"" and r.getheader("Content-Length") == str(len(PDF))
    assert r.getheader("Accept-Ranges") == "bytes" and r.getheader("Content-Type") == "application/pdf"
    status, r, data = api(files, "HEAD", "/api/papers/ready-paper/pdf", headers={"Range": "bytes=10-19"})
    assert status == 206 and data == b"" and r.getheader("Content-Range") == f"bytes 10-19/{len(PDF)}"
    assert r.getheader("Content-Length") == "10"
    assert api(files, "HEAD", "/api/papers/nope/pdf")[0] == 404


def test_head_then_get_on_one_connection(files):
    c = http.client.HTTPConnection("127.0.0.1", files.port, timeout=10)
    c.request("HEAD", "/api/papers/ready-paper/pdf")
    r = c.getresponse()
    r.read()
    c.request("GET", "/api/papers/ready-paper/pdf")
    r = c.getresponse()
    assert r.status == 200 and r.read() == PDF   # a HEAD does not make the next answer bodyless
    c.close()


def test_a_big_pdf_is_streamed_in_chunks_with_exact_ranges(files, monkeypatch):
    big = b"%PDF-1.4\n" + b"".join(i.to_bytes(4, "big") for i in range(60000))   # 240 KB, more than three chunks
    make_package(files.lib.root, "big-paper", None, state="queued", pdf=big)
    monkeypatch.setattr(files.app, "CHUNK", 4096)
    reads = []
    real_open = open

    def spy_open(path, mode="r", *a, **k):
        f = real_open(path, mode, *a, **k)
        if str(path).endswith("big-paper/paper.pdf"):
            orig = f.read
            f.read = lambda n=-1: (reads.append(n), orig(n))[1]
        return f
    monkeypatch.setattr("builtins.open", spy_open)
    assert api(files, "GET", "/api/papers/big-paper/pdf")[2] == big
    assert reads and max(reads) <= 4096 and len(reads) >= len(big) // 4096   # never the whole file at once
    status, _, data = api(files, "GET", "/api/papers/big-paper/pdf", headers={"Range": "bytes=100000-150000"})
    assert status == 206 and data == big[100000:150001]


def test_blocks(files):
    status, r, data = api(files, "GET", "/api/papers/ready-paper/blocks")
    assert status == 200 and r.getheader("Content-Type") == "application/json"
    assert json.loads(data) == json.loads((FIX / "synth" / "blocks.json").read_text())
    assert api(files, "GET", "/api/papers/queued-paper/blocks")[0] == 404   # not ready: nothing to show


def test_figure_crop(files):
    status, r, data = api(files, "GET", "/api/papers/ready-paper/figures/b3.png")
    assert status == 200 and r.getheader("Content-Type") == "image/png" and data.startswith(b"\x89PNG")
    assert api(files, "GET", "/api/papers/ready-paper/figures/b4.png")[0] == 404   # no such crop
    assert api(files, "GET", "/api/papers/queued-paper/figures/b3.png")[0] == 404


def test_a_failed_paper_has_no_blocks_or_figures(files):
    make_package(files.lib.root, "failed-paper", None, state="failed", error="the PDF could not be read")
    assert api(files, "GET", "/api/papers/failed-paper/blocks")[0] == 404
    entry = next(p for p in jget(files, "/api/papers")[1] if p["id"] == "failed-paper")
    assert entry["state"] == "failed" and entry["error"] == "the PDF could not be read" and "files" not in entry


def test_the_list_carries_the_notes_files_of_ready_papers(files):
    files.app.NOTES["ready-paper"] = TEST_NOTES
    papers = {p["id"]: p for p in jget(files, "/api/papers")[1]}
    got = {f["name"]: f["status"] for f in papers["ready-paper"]["files"]}
    assert got["system.md"] == "ok" and got["profile.md"] == "missing" and got["main/map.md"] == "ok"
    assert "files" not in papers["queued-paper"]


# ---- path tricks -----------------------------------------------------------------------
BAD_IDS = ["..", "%2e%2e", "..%2f..%2ftutor.py", "%2e%2e%2f%2e%2e%2ftutor.py", "%2Fetc%2Fpasswd", "etc%5Cpasswd", "a%00b",
           "ready-paper%00", "tutor.py", ".hidden", "ready-paper%2f..", "%00", "x" * 200, "ready-paper%0a", "READY-PAPER",
           "ready%2dpaper%2f", "%E0%A4%A", "queued-paper%2fpaper.pdf"]


@pytest.mark.parametrize("pid", BAD_IDS)
def test_path_tricks_in_the_id_are_404_everywhere(files, pid):
    secret = files.dir / "secret.txt"
    secret.write_text("outside the library")
    for suffix in ("/pdf", "/blocks", "/figures/b3.png", ""):
        for method in ("GET", "HEAD"):
            if suffix or method == "GET":
                path = f"/api/papers/{pid}{suffix}"
                c = http.client.HTTPConnection("127.0.0.1", files.port, timeout=10)
                c.putrequest(method, path, skip_accept_encoding=True)   # the path goes out exactly as written
                c.endheaders()
                r = c.getresponse()
                body = r.read()
                c.close()
                assert r.status == 404, (method, path)
                assert b"outside the library" not in body and b"def main" not in body
    assert api(files, "DELETE", f"/api/papers/{pid}")[0] == 404
    assert secret.read_text() == "outside the library" and (files.lib.root / "ready-paper").is_dir()


@pytest.mark.parametrize("name", ["..%2fmeta.json", "..%2f..%2fmeta.json", "%2e%2e%2fmeta.json", "meta.json", "paper.pdf",
                                  "b3.png%00", "b3.png%2f..%2f..%2fmeta.json", "B3.PNG", "b.png", "b3.png.tmp", "b03x.png",
                                  "b3.png%0a", "%2fetc%2fpasswd", "..", "b3%2epng%2f"])
def test_path_tricks_in_the_figure_name_are_404(files, name):
    assert api(files, "GET", f"/api/papers/ready-paper/figures/{name}")[0] == 404


@pytest.mark.parametrize("path", ["/api/papers/ready-paper/figures/", "/api/papers/ready-paper/figures",
                                  "/api/papers/ready-paper/figures/b3.png/extra", "/api/papers/ready-paper/other",
                                  "/api/papers//ready-paper/pdf", "/api/papers/ready-paper/pdf/", "/api/papers/ready-paper",
                                  "/api/papers/ready-paper/../queued-paper/pdf", "/api/papers/../../tutor.py"])
def test_unknown_library_paths_are_404(files, path):
    c = http.client.HTTPConnection("127.0.0.1", files.port, timeout=10)
    c.putrequest("GET", path, skip_accept_encoding=True)
    c.endheaders()
    r = c.getresponse()
    body = r.read()
    c.close()
    assert r.status == 404 and b"%PDF" not in body


# ---- Host and Origin ---------------------------------------------------------------------
@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example", "evil.example:8765", ""])
def test_a_foreign_host_is_refused_on_every_library_endpoint(files, host):
    h = {"Host": host}
    assert api(files, "GET", "/api/papers", headers=h)[0] == 403
    for path in ("/pdf", "/blocks", "/figures/b3.png"):
        assert api(files, "GET", f"/api/papers/ready-paper{path}", headers=h)[0] == 403
        assert api(files, "HEAD", f"/api/papers/ready-paper{path}", headers=h)[0] == 403
    before = jget(files, "/api/papers")[1]
    assert api(files, "POST", "/api/papers", make_pdf(["x"]), {**PDF_TYPE, **h})[0] in (403, 404)
    assert api(files, "POST", "/api/papers/arxiv", json.dumps({"ids": ["2401.00001"]}), h)[0] in (403, 404)
    assert api(files, "DELETE", "/api/papers/ready-paper", headers=h)[0] in (403, 404)
    assert jget(files, "/api/papers")[1] == before and (files.lib.root / "ready-paper").is_dir()


@pytest.mark.parametrize("origin", ["http://evil.example", "https://127.0.0.1.evil.example", "null", "file://"])
def test_a_foreign_origin_cannot_change_the_library(files, net, origin):
    net.reply = AssertionError("must not be called")
    h = {"Origin": origin}
    before = jget(files, "/api/papers")[1]
    status, _, body = api(files, "POST", "/api/papers?name=a.pdf", make_pdf(["x"]), {**PDF_TYPE, **h})
    assert status == 403 and json.loads(body) == {"error": "bad origin"}
    status, _, body = api(files, "POST", "/api/papers/arxiv", json.dumps({"ids": ["2401.00001"]}), h)
    assert status == 403 and json.loads(body) == {"error": "bad origin"} and net.urls == []
    status, _, body = api(files, "DELETE", "/api/papers/ready-paper", headers=h)
    assert status == 403 and json.loads(body) == {"error": "bad origin"}
    assert jget(files, "/api/papers")[1] == before and (files.lib.root / "ready-paper").is_dir()


def test_the_servers_own_origin_may_change_the_library(files):
    for host in ("localhost", "127.0.0.1"):
        h = {"Origin": f"http://{host}:{files.port}"}
        assert api(files, "POST", "/api/papers?name=a.pdf", make_pdf([host]), {**PDF_TYPE, **h})[0] == 201
    assert api(files, "DELETE", "/api/papers/ready-paper", headers={"Origin": f"http://localhost:{files.port}"})[0] == 200


@pytest.mark.parametrize("origin", ["http://localhost:8765", "http://127.0.0.1:3000", "http://127.0.0.1", "http://localhost",
                                    "https://127.0.0.1:{port}", "http://127.0.0.1:{port}.evil.example", "http://[::1]:{port}"])
def test_another_local_origin_cannot_change_the_library(files, net, origin):
    # a page served by another program on this machine is as foreign as any website
    net.reply = AssertionError("must not be called")
    h = {"Origin": origin.format(port=files.port)}
    before = jget(files, "/api/papers")[1]
    assert api(files, "POST", "/api/papers?name=a.pdf", make_pdf(["x"]), {**PDF_TYPE, **h})[0] == 403
    assert api(files, "POST", "/api/papers/arxiv", json.dumps({"ids": ["2401.00001"]}), h)[0] == 403
    assert api(files, "POST", "/api/chat", json.dumps(ask("hello")), h)[0] == 403
    assert api(files, "DELETE", "/api/papers/ready-paper", headers=h)[0] == 403
    assert jget(files, "/api/papers")[1] == before and (files.lib.root / "ready-paper").is_dir() and net.urls == []


def refused_with_a_second_request_inside(server, outer_head, inner):
    """Send a request that gets refused, whose body is a second request, on one socket.
    Returns the bytes the server sent and whether it closed the connection."""
    request = outer_head + f"Content-Length: {len(inner)}\r\n\r\n".encode() + inner
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as s:
        s.sendall(request)
        out, closed = b"", False
        try:
            while chunk := s.recv(65536):
                out += chunk
            closed = True
        except socket.timeout:
            pass
    return out, closed


@pytest.mark.parametrize("what", ["origin", "host"])
@pytest.mark.parametrize("target", ["POST /api/papers", "POST /api/papers/arxiv", "POST /api/chat", "DELETE /api/papers/queued-paper"])
def test_a_refused_request_cannot_smuggle_a_second_one(files, net, target, what):
    net.reply = AssertionError("must not be called")
    inner = (b"DELETE /api/papers/ready-paper HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n"
             b"POST /api/papers/arxiv HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")
    host = "127.0.0.1" if what == "origin" else "evil.example"
    origin = "Origin: https://evil.example\r\n" if what == "origin" else ""
    head = (f"{target} HTTP/1.1\r\nHost: {host}\r\n{origin}Content-Type: text/plain;charset=UTF-8\r\n"
            "Connection: keep-alive\r\n").encode()
    before = jget(files, "/api/papers")[1]
    out, closed = refused_with_a_second_request_inside(files, head, inner)
    assert out.count(b"HTTP/1.") == 1 and closed, out
    assert out.split()[1] in (b"403", b"404")
    assert jget(files, "/api/papers")[1] == before and (files.lib.root / "ready-paper").is_dir() and net.urls == []


def test_a_get_with_a_body_does_not_keep_the_body_as_a_request(files):
    inner = b"DELETE /api/papers/ready-paper HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n"
    out, closed = refused_with_a_second_request_inside(files, b"GET /api/papers HTTP/1.1\r\nHost: 127.0.0.1\r\n", inner)
    assert out.count(b"HTTP/1.") == 1 and closed and (files.lib.root / "ready-paper").is_dir()


def test_every_error_answer_says_connection_close(files):
    for method, path, body, h in [("GET", "/api/papers/nope/pdf", None, {}), ("GET", "/nothing", None, {}),
                                  ("DELETE", "/api/papers/nope", None, {}), ("POST", "/api/other", b"{}", {}),
                                  ("GET", "/api/papers/ready-paper/pdf", None, {"Range": "bytes=999999-"})]:
        status, r, _ = api(files, method, path, body, h)
        assert status >= 400 and r.getheader("Connection") == "close", (path, status)


def test_a_content_length_with_a_non_ascii_digit_is_a_400_not_a_dead_handler(files):
    status, body = raw_request(files, "POST /api/papers HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/pdf\r\n"
                                      "Content-Length: \u00b2\r\nConnection: close\r\n\r\nab".encode("latin-1"))
    assert status == 400 and json.loads(body)["error"]
    status, body = raw_request(files, b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -1\r\nConnection: close\r\n\r\n")
    assert status == 400


# ---- chat on papers that are not ready ------------------------------------------------------
def chat(server, payload):
    c, r = server.request("POST", "/api/chat", payload)
    body = r.read()
    c.close()
    assert r.status == 200, body
    return [json.loads(l[6:]) for l in body.decode().split("\n\n") if l.startswith("data: ")]


def test_chat_on_a_paper_that_is_not_ready_is_a_clear_error(files, engine):
    files.lib._update("queued-paper", state="parsing")
    make_package(files.lib.root, "failed-paper", None, state="failed", error="the PDF could not be read")
    for pid, words in [("queued-paper", ["not ready", "parsing"]), ("failed-paper", ["not ready", "failed", "could not be read"])]:
        events = chat(files, {"paper": pid, "messages": [{"role": "user", "content": "hi"}]})
        assert [e["type"] for e in events] == ["error"] and all(w in events[0]["message"] for w in words)
    assert engine.chat_requests() == []


def test_chat_on_an_unknown_or_tricky_paper_is_unknown(files, engine):
    for pid in ["nope", "../ready-paper", "ready-paper/..", "", "main", None, ["ready-paper"], "ready-paper\n"]:
        events = chat(files, {"paper": pid, "messages": [{"role": "user", "content": "hi"}]})
        assert events[-1]["type"] == "error" and "unknown paper" in events[-1]["message"] or "bad request" in events[-1]["message"]
    assert engine.chat_requests() == []


def test_a_tool_argument_naming_another_paper(files, engine):
    # An id that is not in the library is never turned into a path: no file is read, and the model is told.
    files.app.CFG["max_tool_calls"] = 4
    for bad in ["../../tutor", "/etc/passwd", "queued-paper", "nope", "..", 5, ["x"], {"a": 1}]:
        out = files.app.run_tool("read_section", {"section": "", "paper": bad}, "ready-paper")
        assert out.startswith("unknown paper"), (bad, out)
        out = files.app.run_tool("get_table", {"number": "1", "paper": bad}, "ready-paper")
        assert out.startswith("unknown paper"), (bad, out)
    assert "Sections of ready-paper" in files.app.run_tool("read_section", {"section": "", "paper": "ready-paper"}, "ready-paper")
    assert "Sections of ready-paper" in files.app.run_tool("read_section", {"section": ""}, "ready-paper")      # default
    assert "Sections of ready-paper" in files.app.run_tool("read_section", {"section": "", "paper": "  "}, "ready-paper")


def test_search_scope_papers_covers_every_ready_paper(files):
    out = files.app.tool_search({"query": "Snorkel", "scope": "papers"}, "ready-paper")
    assert "[paper ready-paper |" in out and "queued-paper" not in out
    make_package(files.lib.root, "other-paper", json.loads((FIX / "synth" / "blocks.json").read_text()))
    out = files.app.tool_search({"query": "Snorkel", "scope": "papers"}, "ready-paper")
    assert "[paper other-paper |" in out and "[paper ready-paper |" in out   # the index followed the library


# ---- one path from a PDF to an answer ---------------------------------------------------------
def synthetic_pdf():
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    y = 80
    page.insert_text((72, y), "Notes on the Zephyr Kiln", fontsize=24, fontname="hebo")
    y += 50
    for head, lines in [("1 Introduction", ["The zephyr kiln heats a sample to 812 degrees in a first stage.",
                                             "A quartz boat holds the sample while it heats."]),
                        ("2 Results", ["The quartz boat finished with a yield of 41 percent over three runs.",
                                       "Later runs used a longer first stage and kept the same yield."])]:
        page.insert_text((72, y), head, fontsize=16, fontname="hebo")
        y += 28
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            y += 16
        y += 16
    data = doc.tobytes()
    doc.close()
    return data


def test_a_pdf_uploaded_through_the_api_is_read_and_answered_about(server, engine):
    server.lib.start()
    entry = json.loads(upload(server, synthetic_pdf(), "kiln notes.pdf")[2])
    pid = entry["id"]
    assert wait_for(lambda: jget(server, "/api/papers")[1][0]["state"] == "ready"), jget(server, "/api/papers")
    ready = jget(server, "/api/papers")[1][0]
    assert ready["pages"] == 1 and ready["low_quality"] is False and ready["error"] is None
    assert json.loads(api(server, "GET", f"/api/papers/{pid}/blocks")[2])["paper_id"] == pid
    assert api(server, "GET", f"/api/papers/{pid}/pdf")[2].startswith(b"%PDF-")

    engine.script(call("search", query="quartz boat yield"), say("The yield was 41 percent in the results."))
    events = chat(server, {"paper": pid, "messages": [{"role": "user", "content": "What was the yield?"}]})
    assert events[0]["type"] == "context" and events[0]["paper"] == pid
    assert any(i["name"].startswith("paper: ") for i in events[0]["items"])
    tool = next(e for e in events if e["type"] == "tool_call")
    assert tool["name"] == "search" and f"[paper {pid} |" in tool["result"] and "yield of 41 percent" in tool["result"]
    done = events[-1]
    assert done["type"] == "done" and done["unverified"] == []   # 41 is in the paper text the model was given
    first = engine.chat_requests()[0]["body"]["messages"][0]["content"]
    assert "zephyr kiln heats a sample to 812 degrees" in first   # the parsed text is what the model is shown
