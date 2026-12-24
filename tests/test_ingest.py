"""evals/ingest.py on the synthetic arXiv-style HTML in tests/fixtures/synth."""
import json
import re
import sys

import pytest
from bs4 import BeautifulSoup

from conftest import FIX, PAPER_ID, ROOT

sys.path.insert(0, str(ROOT / "evals"))
import ingest  # noqa: E402

HTML = FIX / "synth" / f"{PAPER_ID}.html"


@pytest.fixture
def convert(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "PAPERS", tmp_path)

    def run(html=None, pid=PAPER_ID):
        (tmp_path / f"{pid}.html").write_text(html if html is not None else HTML.read_text())
        ingest.convert(pid)
        return json.loads((tmp_path / f"{pid}.json").read_text())
    return run


@pytest.fixture
def paper(convert):
    return convert()


def test_output_matches_the_committed_json(paper):
    # The JSON in fixtures is what tutor tests load; this keeps it honest if ingest.py changes.
    assert paper == json.loads((FIX / "synth" / f"{PAPER_ID}.json").read_text())


def test_sections_and_appendix_flag(paper):
    titles = [(s["title"], s["appendix"]) for s in paper["sections"]]
    assert titles == [
        ("Abstract", False), ("1 Introduction", False), ("2 Related Work", False), ("3 Method", False),
        ("3.1 Plot layout", False), ("3.2 Estimator", False), ("4 Experimental Setup", False),
        ("5 Results", False), ("6 Conclusion", False), ("Acknowledgments", False),
        ("Appendix A Proof of the estimator", True), ("A.1 Variance bound", True),
        ("Appendix B Extra results", True)]
    assert paper["title"] == "Quadrat: Estimating Mussel Density With Few Plots"


def test_no_script_or_markup_in_text(paper):
    blob = json.dumps(paper)
    assert "script text must not reach" not in blob and "<" not in " ".join(s["text"] for s in paper["sections"])
    assert "@@TABLE@@" not in blob and "@@END@@" not in blob


def words_of(text):
    return re.findall(r"[\w%.,()-]+", text)


def test_no_paragraph_text_is_lost(paper):
    soup = BeautifulSoup(HTML.read_text(), "html.parser")
    have = set(words_of(" ".join(s["text"] for s in paper["sections"])))
    for p in soup.select("p.ltx_p"):
        for m in p.find_all("math"):
            m.decompose()
        for w in words_of(p.get_text(" ")):
            assert w in have, f"{w!r} from the HTML is missing from the JSON"


def test_every_table_cell_and_row_survives(paper):
    soup = BeautifulSoup(HTML.read_text(), "html.parser")
    text = "\n".join(s["text"] for s in paper["sections"])
    for fig in soup.select("figure.ltx_table"):
        caption = fig.select_one("figcaption").get_text(" ", strip=True)
        for cell in fig.select(".ltx_td, .ltx_th"):
            value = cell.get_text(" ", strip=True)
            if value:
                assert value in text, f"cell {value!r} lost"
        # Data rows: no header cells and no spanning cell (spanning rows are header levels or group labels).
        body_rows = [tr for tr in fig.select("tr.ltx_tr") if not tr.find("th") and not tr.find(attrs={"colspan": True})]
        number = re.match(r"Table (\S+?):", caption).group(1)
        block = next(b for b in text.split("\n\n") if b.startswith(f"Table {number}:"))
        assert sum(l.startswith("- ") for l in block.split("\n")) == len(body_rows)


def test_math_is_kept_as_latex(paper):
    secs = {s["title"]: s["text"] for s in paper["sections"]}
    assert "$$\\hat{N}=\\frac{A}{q}\\sum_{j=1}^{q}c_{j}$$" in secs["3.2 Estimator"]
    assert "$c_{j}$" in secs["3.2 Estimator"] and "$q$" in secs["3 Method"]
    assert "$0.11^{2}/q$" in secs["A.1 Variance bound"]


def test_tables_have_captions_headers_and_group_labels(paper):
    results = next(s["text"] for s in paper["sections"] if s["title"] == "5 Results")
    assert "Table 1: Relative error and effort on Creek-9 (mean of five seeds)." in results
    assert "- Method = Quadrat; Accuracy / Error (%) = 2.7; Accuracy / Coverage (%) = 95.3; Effort (days) = 3.0" in results
    appendix = next(s["text"] for s in paper["sections"] if s["title"] == "Appendix B Extra results")
    assert "- [Flood year] Reach = Reach C; Error (%) = 3.8" in appendix


def test_section_titles_unique_and_numbers_resolve(paper, app):
    titles = [s["title"] for s in paper["sections"]]
    assert len(titles) == len(set(titles))
    numbers = [m.group(1) for t in titles if (m := re.match(r"^(\d[\d.]*|[A-Z]\.\d+)\s", t))]
    assert len(numbers) == len(set(numbers))
    for t in titles:
        m = re.match(r"^(\d[\d.]*|[A-Z]\.\d+)\s", t)
        if m:
            assert app.match_sections(paper, m.group(1))[0]["title"] == t


def test_table_numbers_unique_and_resolve(paper, app):
    nums = [m.group(1) for s in paper["sections"] for b in s["text"].split("\n\n")
            if (m := re.match(r"Table (\S+?):", b))]
    assert sorted(nums) == ["1", "2", "B.1"]
    for n in nums:
        out = app.tool_get_table({"number": n}, PAPER_ID)
        assert f"Table {n}:" in out and "not found" not in out


def test_chunks_cover_every_block(paper):
    by_section = {}
    for c in paper["chunks"]:
        by_section.setdefault(c["section"], []).append(c["text"])
    for s in paper["sections"]:
        joined = "\n\n".join(by_section[s["title"]])
        for block in s["text"].split("\n\n"):
            assert block in joined, f"{s['title']}: a block is not in any chunk"


def doc(body, title="A Test Paper"):
    return (f'<html><body><article><h1 class="ltx_title_document">{title}</h1>'
            f'<section><h2><span class="ltx_tag">1 </span>Body</h2>{body}</section></article></body></html>')


def test_long_paragraph_is_split_without_losing_a_word(convert):
    sentences = [f"Reading {i} was recorded at the far reach near mark {i * 3}." for i in range(300)]
    paper = convert(doc(f'<div class="ltx_para"><p class="ltx_p">{" ".join(sentences)}</p></div>'))
    chunks = [c["text"] for c in paper["chunks"]]
    assert len(chunks) > 3
    assert all(len(c.split()) <= ingest.MAX_WORDS for c in chunks)
    assert " ".join(" ".join(chunks).split()) == " ".join(sentences)


def test_long_table_is_split_by_row_and_repeats_its_caption(convert):
    rows = "".join(f'<tr class="ltx_tr"><td class="ltx_td">Site {i}</td><td class="ltx_td">{i}.5</td>'
                   f'<td class="ltx_td">{i * 2}.25</td></tr>' for i in range(180))
    head = ('<tr class="ltx_tr"><th class="ltx_th ltx_th_column">Site</th><th class="ltx_th ltx_th_column">A</th>'
            '<th class="ltx_th ltx_th_column">B</th></tr>')
    html = doc(f'<figure class="ltx_table"><figcaption class="ltx_caption"><span class="ltx_tag">Table 1: </span>'
               f'Many sites.</figcaption><table class="ltx_tabular"><tbody>{head}{rows}</tbody></table></figure>')
    paper = convert(html)
    pieces = [c["text"] for c in paper["chunks"]]
    assert len(pieces) > 2
    seen = []
    for p in pieces:
        assert p.startswith("Table 1: Many sites.")
        seen += re.findall(r"^- Site = Site (\d+);", p, re.M)
    assert seen == [str(i) for i in range(180)]


def test_rowspan_and_colspan_headers_pair_every_value_with_its_header(convert):
    html = doc('<figure class="ltx_table"><figcaption class="ltx_caption"><span class="ltx_tag">Table 1: </span>Spans.'
               '</figcaption><table class="ltx_tabular"><tbody>'
               '<tr class="ltx_tr"><td class="ltx_td"></td><td class="ltx_td" colspan="2">Group</td></tr>'
               '<tr class="ltx_tr"><th class="ltx_td ltx_th ltx_th_column">Name</th><th class="ltx_td ltx_th ltx_th_column">X</th>'
               '<th class="ltx_td ltx_th ltx_th_column">Y</th></tr>'
               '<tr class="ltx_tr"><td class="ltx_td" rowspan="2">Left</td><td class="ltx_td">1.5</td><td class="ltx_td">2.5</td></tr>'
               '<tr class="ltx_tr"><td class="ltx_td">3.5</td><td class="ltx_td">4.5</td></tr>'
               '</tbody></table></figure>')
    text = convert(html)["sections"][0]["text"]
    assert "- Name = Left; Group / X = 1.5; Group / Y = 2.5" in text
    assert "- Name = Left; Group / X = 3.5; Group / Y = 4.5" in text   # rowspan carried down


def test_truncated_html_still_converts_what_is_there(convert):
    html = HTML.read_text()
    paper = convert(html[: html.index("Appendix B")])   # cut off in the middle of the last section's heading
    assert [s["title"] for s in paper["sections"]][-2:] == ["Appendix A Proof of the estimator", "A.1 Variance bound"]


def test_a_bad_arxiv_id_is_refused_before_any_download(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest, "PAPERS", tmp_path / "papers")
    monkeypatch.setattr(ingest.urllib.request, "urlopen", lambda *a, **k: pytest.fail("download attempted"))
    with pytest.raises(SystemExit, match="not an arXiv id"):
        ingest.download("../../etc/passwd")
    assert not (tmp_path / "papers").exists()   # a refused id must not even create the folder


def test_download_creates_a_papers_folder_that_does_not_exist_yet(monkeypatch, tmp_path):
    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"fetched bytes"

    target = tmp_path / "new" / "papers"
    monkeypatch.setattr(ingest, "PAPERS", target)
    monkeypatch.setattr(ingest.urllib.request, "urlopen", lambda *a, **k: Reply())
    ingest.download("2608.26762")
    assert (target / "2608.26762.html").read_bytes() == b"fetched bytes"
    assert (target / "2608.26762.pdf").read_bytes() == b"fetched bytes"


@pytest.mark.parametrize("html", [
    "",
    "this is not a paper",
    "<html><body><article><section><h2>1 Intro</h2><p class='ltx_p'>no title element</p></section></article></body></html>",
], ids=["empty", "plain-text", "no-title"])
@pytest.mark.xfail(strict=True, reason="convert() hits `None.get_text()` on a page with no document title and dies "
                   "with an AttributeError; it should say the file is not an arXiv HTML paper.")
def test_malformed_html_gives_a_clear_error(convert, html):
    with pytest.raises((SystemExit, ValueError)) as e:
        convert(html)
    assert "title" in str(e.value).lower() or PAPER_ID in str(e.value)


def test_missing_html_file_is_a_file_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "PAPERS", tmp_path)
    with pytest.raises(FileNotFoundError, match="9999.99999.html"):
        ingest.convert("9999.99999")
