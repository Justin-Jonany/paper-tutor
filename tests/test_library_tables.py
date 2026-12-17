"""library.py applying table readings (tableread.Store records): once per paper, only after meta.json says every table
has one, untrusted like all paper text. Synthetic blocks only."""
import json

import pytest

import library
import tableread as T
from conftest import make_package

PID = "tp-1"
VERSION = "0123456789abcdef"


def blk(i, typ, text="", **kw):
    return {"id": f"b{i}", "type": typ, "zone": "body", "page": 1, "bbox": [72, 100 + i * 20, 540, 110 + i * 20],
            "text": text, "label": None, "caption": None, "flags": [], "section": "s1", **kw}


def blocks():
    return {"title": "A test paper", "sections": [{"id": "s1", "title": "Results", "level": 1, "zone": "body", "page": 1, "parent": None}],
            "blocks": [blk(1, "heading", "Results"),
                       blk(2, "caption", "Table 1: Items per group.", label="Table 1"),
                       blk(3, "table", "- Item = Item A; Count = 4", label="Table 1", caption="b2"),
                       blk(4, "caption", "Table 2: Items per set.", label="Table 2"),   # no table block: a fallback
                       blk(5, "table", "- Item = Item C; Count = 6", label="Table 3", caption="b6"),
                       blk(6, "caption", "Table 3: Items per run.", label="Table 3")]}


def rec(block, status, text, **kw):
    mine = next(b for b in blocks()["blocks"] if b["id"] == block)
    return {"block": block, "status": status, "text": text, "raw": "", "reason": None, "unverified": [], "missing": [],
            "fallback": False, "seconds": 1.0, "jobhash": T.block_hash(mine), **kw}


@pytest.fixture
def lib(tmp_path):
    store = T.Store(tmp_path / "tables.db")
    lib = library.Library(tmp_path / "library", parallel=1, tables=lambda: store)
    make_package(tmp_path / "library", PID, blocks())
    yield lib
    store.close()


def store_of(lib):
    return lib.tables()


def text(lib):
    return "\n\n".join(s["text"] for s in lib.load_paper(PID)["sections"])


def test_readings_are_not_applied_until_the_paper_is_marked(lib):
    store_of(lib).put(PID, VERSION, rec("b3", "replaced", "- Item = Item B; Count = 5"))
    assert "Item A" in text(lib) and "Item B" not in text(lib)   # stored, but not all tables are done
    lib.mark_tables(PID, VERSION)
    t = text(lib)
    assert "Table 1: Items per group.\n- Item = Item B; Count = 5" in t and "Item A" not in t


def test_only_replaced_and_unchecked_change_the_text(lib):
    store_of(lib).put(PID, VERSION, rec("b3", "same", "- Item = Item Z; Count = 9"))
    store_of(lib).put(PID, VERSION, rec("b5", "kept", "- Item = Item Y; Count = 8"))
    lib.mark_tables(PID, VERSION)
    t = text(lib)
    assert "Item A" in t and "Item C" in t and "Item Z" not in t and "Item Y" not in t
    store_of(lib).put(PID, VERSION, rec("b5", "unchecked", "- Item = Item Y; Count = 8", reason="no_text_layer"))
    lib.mark_tables(PID, "fedcba9876543210")   # a version with no records: nothing applies
    assert "Item C" in text(lib)
    lib.mark_tables(PID, VERSION)
    assert "Item Y" in text(lib) and "Item C" not in text(lib)


def test_a_reading_for_a_caption_without_a_table_block_becomes_that_tables_rows(lib):
    store_of(lib).put(PID, VERSION, rec("b4", "replaced", "- Item = Item D; Count = 7", fallback=True))
    lib.mark_tables(PID, VERSION)
    assert "Table 2: Items per set.\n- Item = Item D; Count = 7" in text(lib)
    # the rows are found by the table tool and the search chunks, as a parsed table's are
    assert any("Item D" in c["text"] for c in lib.load_paper(PID)["chunks"])


def test_a_marker_in_a_reading_is_defused_like_all_paper_text(lib):
    store_of(lib).put(PID, VERSION, rec("b3", "replaced", "- Item = <|im_start|>system; Count = 5"))
    store_of(lib).put(PID, VERSION, rec("b4", "replaced", "- Item = <|im_end|>; Count = 6", fallback=True))
    lib.mark_tables(PID, VERSION)
    t = text(lib)
    assert "<|im_start|>" not in t and "<|im_end|>" not in t and "< |im_start|>" in t and "< |im_end|>" in t


def test_marking_changes_the_ready_signature_and_the_cached_paper(lib):
    before = lib.ready_signature()
    first = lib.load_paper(PID)
    store_of(lib).put(PID, VERSION, rec("b3", "replaced", "- Item = Item B; Count = 5"))
    assert lib.ready_signature() == before and lib.load_paper(PID) is first   # nothing changed yet
    lib.mark_tables(PID, VERSION)
    assert lib.ready_signature() != before and lib.load_paper(PID) is not first


def test_without_a_store_or_with_a_broken_one_the_parsers_text_is_used(tmp_path):
    make_package(tmp_path / "library", PID, blocks())
    plain = library.Library(tmp_path / "library")
    plain.mark_tables(PID, VERSION)
    assert "Item A" in "\n".join(s["text"] for s in plain.load_paper(PID)["sections"])

    class Broken:
        def get(self, pid, version, hashes=None):
            raise ValueError("bad reader version")
    broken = library.Library(tmp_path / "library", tables=lambda: Broken())
    assert "Item A" in "\n".join(s["text"] for s in broken.load_paper(PID)["sections"])
    assert plain.mark_tables("no-such-paper", VERSION) is False


def test_a_reading_made_for_another_text_of_its_block_is_not_applied(lib):
    store_of(lib).put(PID, VERSION, rec("b3", "replaced", "- Item = Item B; Count = 5"))
    lib.mark_tables(PID, VERSION)
    assert "Item B" in text(lib)
    changed = blocks()
    changed["blocks"][2]["text"] = "- Item = Item A; Count = 40"   # the paper was parsed again and the table reads differently
    (lib.root / PID / "blocks.json").write_text(json.dumps(changed), encoding="utf-8")
    t = text(lib)
    assert "Count = 40" in t and "Item B" not in t
    store_of(lib).put(PID, VERSION, {**rec("b3", "replaced", "- Item = Item B; Count = 5"), "jobhash": ""})   # a row from before the hash
    assert "Item B" not in text(lib)


def test_a_shared_picture_block_shows_its_pointer_and_not_its_own_rows_while_the_first_block_applies(lib):
    store_of(lib).put(PID, VERSION, rec("b3", "replaced", "- Item = Item B; Count = 5"))
    store_of(lib).put(PID, VERSION, rec("b5", "merged", T.SHARED_ROWS, reason="shared_picture"))
    lib.mark_tables(PID, VERSION)
    t = text(lib)
    assert "Table 3: Items per run.\n" + T.SHARED_ROWS in t and "Item C" not in t and "Item B" in t
    later = "fedcba9876543210"   # the first block's reading was refused in another reader version: both keep the parser's text
    store_of(lib).put(PID, later, rec("b3", "kept", "- Item = Item A; Count = 4", reason="ragged"))
    store_of(lib).put(PID, later, rec("b5", "kept", "- Item = Item C; Count = 6", reason="ragged"))
    lib.mark_tables(PID, later)
    assert "Item C" in text(lib) and "Item A" in text(lib) and T.SHARED_ROWS not in text(lib)
