"""The picture of a region the reader dragged on a PDF page, for a model that can read pictures.

The browser sends only a paper id, a page and a box; the picture is made here, from the library's own PDF, so no
bytes and no path from the client ever reach the renderer. MuPDF runs in a child process with a time limit (a
hostile PDF can hang or crash it; the app must not), at most `SLOTS` at a time. Everything a reader or a model sees
of a picture is one PNG whose size is capped, so one region cannot blow the context: `image_tokens` is the bound the
prompt budget counts. Standard library in the parent; PyMuPDF only in the child (`regionpic.py render ...`).
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import chats

MAX_REGIONS = chats.MAX_REGIONS   # pictures one question may carry
MAX_PER_REQUEST = 8      # pictures in one request, the question's and its replayed history's together; newest first
MIN_SIDE = 3.0           # PDF units: a smaller box has nothing to read in it
MAX_SIDE = 5000.0        # PDF units; a page is at most 14400
EDGE = 1.0               # how far past the page's edge a box may reach (the page rounds its box to 0.1)
DPI = 150                # sharp enough for small print; a page at 72 units per inch
MAX_PIXELS = 802_816     # 1024 tokens of 28 x 28 pixels: about 1.1 s of prompt on the 9B, see DECISIONS.md
MAX_SIDE_PX = 1344       # 48 x 28
MAX_PNG = 6 * 1024 * 1024   # bytes of a picture the parent reads back
RENDER_LIMIT = 20        # seconds one child may take
SLOTS = 2                # children at once, so a flood of questions cannot start dozens
CACHE_SIZE = 16          # pictures kept in memory: a follow-up replays them without a child
TOKEN_SIDE = 28          # pixels per token side: 14-pixel patches merged 2 x 2, the finest tiling of the model family
TOKEN_EXTRA = 8          # start and end markers around one picture

EXIT_PAGE = 3            # the child's exit code for "no such page"; the parent never shows the child's own words
_slots = threading.BoundedSemaphore(SLOTS)


class PictureError(Exception):
    """A picture could not be made. The message is a fixed phrase: no path, no MuPDF message."""


def key(page, box):
    return page, tuple(float(v) for v in box)


def check_region(pages, page, box):
    """The box clipped to the page, or ChatsError. `pages` is blocks.json's list of {page, width, height}, in the
    frame the reader sees; a box that lies past the page, is too small or too large is refused."""
    entry = next((p for p in pages if isinstance(p, dict) and p.get("page") == page), None)
    if entry is None or not (chats.number(entry.get("width")) and chats.number(entry.get("height"))):
        raise chats.ChatsError(f"page {page} is not a page of this paper")
    w, h = float(entry["width"]), float(entry["height"])
    x0, y0, x1, y1 = box
    if x0 < -EDGE or y0 < -EDGE or x1 > w + EDGE or y1 > h + EDGE:
        raise chats.ChatsError(f"the region lies outside page {page}")
    x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, w), min(y1, h)
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        raise chats.ChatsError(f"the region is too small: each side must be at least {MIN_SIDE:g} units")
    if x1 - x0 > MAX_SIDE or y1 - y0 > MAX_SIDE:
        raise chats.ChatsError(f"the region is too large: each side may be at most {MAX_SIDE:g} units")
    return [x0, y0, x1, y1]


def scale_for(width, height):
    """Pixels per PDF unit for a box this large: `DPI`, lowered so the picture stays within both pixel limits. The
    0.99 leaves room for the rounding up of the pixmap's edges."""
    return min(DPI / 72, 0.99 * math.sqrt(MAX_PIXELS / (width * height)), 0.99 * MAX_SIDE_PX / max(width, height))


def png_size(data):
    """(width, height) from a PNG's header, or None when `data` is not one."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or len(data) < 24:
        return None
    return struct.unpack(">II", data[16:24])


def image_tokens(png):
    """An upper bound of the prompt tokens one picture costs: the finest tiling the model family uses (28 x 28
    pixels per token), rounded up on both sides, plus the markers. A model with a coarser tiling uses fewer; the
    engine's own count of the prompt is what the answer reports. 0 for bytes that are not a PNG."""
    size = png_size(png)
    return 0 if size is None else math.ceil(size[0] / TOKEN_SIDE) * math.ceil(size[1] / TOKEN_SIDE) + TOKEN_EXTRA


# ---- the child ------------------------------------------------------------------
def render(pdf_path, page, box):
    """PNG bytes of `box` on `page` (1-based) as the reader sees the page (turned like the page says), at most
    MAX_PIXELS pixels and MAX_SIDE_PX on a side. Runs in the child."""
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        if not 1 <= page <= len(doc):
            raise LookupError("page")
        pg = doc[page - 1]
        r = pymupdf.Rect(*box) & pg.rect
        if r.is_empty or r.width < MIN_SIDE / 2 or r.height < MIN_SIDE / 2:
            raise ValueError("box")
        s = scale_for(r.width, r.height)
        return pg.get_pixmap(matrix=pymupdf.Matrix(s, s), clip=r, alpha=False).tobytes("png")


def main(argv):
    """`render <pdf> <out.png> <page> <x0> <y0> <x1> <y1>`; the exit code says why it failed, and stderr has one line
    for the parent's log only."""
    try:
        if argv[:1] == ["render"] and len(argv) == 8:
            Path(argv[2]).write_bytes(render(argv[1], int(argv[3]), [float(v) for v in argv[4:8]]))
            return 0
    except LookupError:
        print("error: no such page", file=sys.stderr)
        return EXIT_PAGE
    except Exception as e:   # whatever MuPDF raised
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print("usage: regionpic.py render PDF OUT.PNG PAGE X0 Y0 X1 Y1", file=sys.stderr)
    return 2


def render_in_child(pdf_path, page, box):
    """The picture of one region, made by a child process under a time limit. Raises PictureError (fixed phrases)."""
    if not _slots.acquire(timeout=RENDER_LIMIT):
        raise PictureError("too many pictures are being made at once")
    fd, out = tempfile.mkstemp(prefix="region-", suffix=".png")
    os.close(fd)
    try:
        cmd = [sys.executable, str(Path(__file__).resolve()), "render", str(pdf_path), out, str(page),
               *(repr(float(v)) for v in box)]
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
            try:
                proc.wait(RENDER_LIMIT)
            except subprocess.TimeoutExpired:
                raise PictureError("the PDF reader took too long to make the picture") from None
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            if proc.returncode != 0:
                err.seek(0, os.SEEK_END)
                err.seek(max(0, err.tell() - 2048))
                lines = err.read().decode("utf-8", "replace").strip().splitlines()
                print(f"[regions] the PDF reader failed: {' '.join(lines[-1].split())[:200] if lines else 'no message'}",
                      file=sys.stderr, flush=True)
                raise PictureError("the page has no such region" if proc.returncode == EXIT_PAGE
                                   else "the PDF reader could not make the picture")
        if os.path.getsize(out) > MAX_PNG:
            raise PictureError("the picture was too large")
        png = Path(out).read_bytes()
        if png_size(png) is None:
            raise PictureError("the picture was empty")
        return png
    finally:
        _slots.release()
        try:
            os.unlink(out)
        except OSError:
            pass


class Pictures:
    """The pictures of regions of one paper, made on first use and kept (a failure too, so a region that cannot be
    made is not tried again in the same request). `get` is called with a page and box the server has already
    checked against the paper; `png` is None when the picture could not be made, and `why` then says so in words."""

    _memo = OrderedDict()    # (path, size, mtime, page, box) -> png, shared by every request: a follow-up needs no child
    _memo_lock = threading.Lock()

    def __init__(self, pdf_path):
        self.pdf = Path(pdf_path) if pdf_path else None
        self.png, self.why = {}, {}

    def get(self, page, box):
        k = key(page, box)
        if k in self.png:
            return self.png[k]
        if k in self.why:
            return None
        try:
            if self.pdf is None:
                raise PictureError("the paper's PDF is not available")
            self.png[k] = self._made(page, box)
        except PictureError as e:
            self.png[k], self.why[k] = None, str(e)
        return self.png[k]

    def _made(self, page, box):
        try:
            st = self.pdf.stat()
        except OSError:
            raise PictureError("the paper's PDF is not available") from None
        mk = (str(self.pdf), st.st_size, st.st_mtime_ns, *key(page, box))
        with self._memo_lock:
            if mk in self._memo:
                self._memo.move_to_end(mk)
                return self._memo[mk]
        png = render_in_child(self.pdf, page, box)
        with self._memo_lock:
            self._memo[mk] = png
            while len(self._memo) > CACHE_SIZE:
                self._memo.popitem(last=False)
        return png

    def why_not(self, page, box):
        return self.why.get(key(page, box), "")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
