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
MAX_DPI = 150            # a small region is drawn this sharply (a page has 72 units per inch); big ones are lowered to the pixel limits.
                         # 300 was measured live: reading was no better, and a small region cost about four times the tokens
MAX_PIXELS = 802_816     # 1024 tokens of 28 x 28 pixels: about 1.1 s of prompt on the 9B, see DECISIONS.md
MAX_SIDE_PX = 1344       # 48 x 28
MAX_PNG = 6 * 1024 * 1024   # bytes of a picture the parent reads back
RENDER_LIMIT = 20        # seconds one child may take
SLOTS = 2                # children at once, so a flood of questions cannot start dozens
CACHE_SIZE = 16          # pictures kept in memory: a follow-up replays them without a child
MIN_SIDE_PX = 56         # no picture is sent with a shorter side: a sliver is not a picture the model can read (it also counts 11 tokens at least)
MAX_ZOOM = 12            # the most a box is magnified to reach MIN_SIDE_PX (864 dpi); a smaller box is padded with the page around it
ASPECT_MAX = 20          # the longest a picture is, as a multiple of its short side; a thinner box is padded; 1344 / 20 stays above MIN_SIDE_PX with the 0.99
TOKEN_SIDE = 28          # pixels per token side: 14-pixel patches merged 2 x 2, the finest tiling of the model family
TOKEN_EXTRA = 8          # start and end markers around one picture
TOKEN_FLOOR = 16         # the engine counts at least 11 for any picture (measured), so the bound never goes below this
FAILED_SIZE = 256        # regions remembered as failed; a failure is a few bytes, so many more than the pictures kept
TOO_SLOW = "the PDF reader took too long to make the picture"
TOO_BUSY = "too many pictures are being made at once"
NOT_MADE = "the picture was not made before the question started"   # a model switch landed after the pictures were made

EXIT_PAGE = 3            # the child's exit code for "no such page"; the parent never shows the child's own words
_slots = threading.BoundedSemaphore(SLOTS)


class PictureError(Exception):
    """A picture could not be made. The message is a fixed phrase: no path, no MuPDF message. `lasting` is False for
    a trouble of the moment (no free slot, no process to start) that says nothing about the region, so it is not
    remembered against it."""

    def __init__(self, why, lasting=True):
        super().__init__(why)
        self.lasting = lasting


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


def _fit(width, height):
    """The largest scale at which this size stays within both pixel limits. The 0.99 leaves room for the rounding up
    of the pixmap's edges."""
    return min(0.99 * math.sqrt(MAX_PIXELS / (width * height)), 0.99 * MAX_SIDE_PX / max(width, height))


def scale_for(width, height):
    """Pixels per PDF unit for a box this large: `MAX_DPI`, lowered so the picture stays within both pixel limits;
    but never so low that the short side falls under MIN_SIDE_PX, as long as `MAX_ZOOM` and the limits allow it (a
    box that cannot reach it that way is padded first, see `padded`)."""
    s = min(MAX_DPI / 72, _fit(width, height))
    short = min(width, height)
    return s if short * s >= MIN_SIDE_PX else min(MIN_SIDE_PX / short, MAX_ZOOM, _fit(width, height))


def padded(box, bounds):
    """`box` (x0, y0, x1, y1) widened with the page around it, symmetrically and inside `bounds` (the page's rect),
    until a picture of it can have a short side of MIN_SIDE_PX within MAX_ZOOM and is at most ASPECT_MAX times as
    long as it is wide. A box that is already sane comes back as it is; a page too small to give the room gives what it
    has."""
    need = math.ceil(MIN_SIDE_PX / MAX_ZOOM * 10) / 10
    w, h = max(box[2] - box[0], need), max(box[3] - box[1], need)
    if w * ASPECT_MAX < h:
        w = h / ASPECT_MAX
    elif h * ASPECT_MAX < w:
        h = w / ASPECT_MAX

    def grow(lo, hi, size, low, high):
        if hi - lo >= size:
            return lo, hi
        lo = (lo + hi) / 2 - size / 2
        hi = lo + size
        if lo < low:
            lo, hi = low, low + size
        if hi > high:
            lo, hi = max(low, high - size), high
        return lo, hi
    x0, x1 = grow(box[0], box[2], w, bounds[0], bounds[2])
    y0, y1 = grow(box[1], box[3], h, bounds[1], bounds[3])
    return x0, y0, x1, y1


def png_size(data):
    """(width, height) from a PNG's header, or None when `data` is not one."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or len(data) < 24:
        return None
    return struct.unpack(">II", data[16:24])


def image_tokens(png):
    """An upper bound of the prompt tokens one picture costs: the finest tiling the model family uses (28 x 28
    pixels per token), rounded up on both sides, plus the markers, and never under TOKEN_FLOOR (the engine counts a
    picture of 28 pixels or less at 11, which the formula alone would put at 9). A model with a coarser tiling uses
    fewer; the engine's own count of the prompt is what the answer reports. 0 for bytes that are not a PNG."""
    size = png_size(png)
    if size is None:
        return 0
    return max(TOKEN_FLOOR, math.ceil(size[0] / TOKEN_SIDE) * math.ceil(size[1] / TOKEN_SIDE) + TOKEN_EXTRA)


# ---- the child ------------------------------------------------------------------
def render(pdf_path, page, box):
    """PNG bytes of `box` on `page` (1-based) as the reader sees the page (turned like the page says), at most
    MAX_PIXELS pixels and MAX_SIDE_PX on a side and, unless the page is too small to give the room, at least
    MIN_SIDE_PX on the short one (a thin or tiny box is cut with some of the page around it). Runs in the child."""
    import pymupdf
    with pymupdf.open(str(pdf_path)) as doc:
        if not 1 <= page <= len(doc):
            raise LookupError("page")
        pg = doc[page - 1]
        r = pymupdf.Rect(*box) & pg.rect
        if r.is_empty or r.width < MIN_SIDE / 2 or r.height < MIN_SIDE / 2:
            raise ValueError("box")
        r = pymupdf.Rect(*padded(tuple(r), tuple(pg.rect)))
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


def render_in_child(pdf_path, page, box, run=None, wait=None):
    """The picture of one region, made by a child process under a time limit. Raises PictureError (fixed phrases).
    One call takes at most `wait` waiting for a slot, `run` for the child (RENDER_LIMIT each if omitted) and 5 s to
    end it. A child that outlives a shorter `run` than usual says nothing lasting about the region."""
    if not _slots.acquire(timeout=RENDER_LIMIT if wait is None else wait):
        raise PictureError(TOO_BUSY, lasting=False)
    out = None
    try:
        try:
            fd, out = tempfile.mkstemp(prefix="region-", suffix=".png")
            os.close(fd)
            cmd = [sys.executable, str(Path(__file__).resolve()), "render", str(pdf_path), out, str(page),
                   *(repr(float(v)) for v in box)]
            with tempfile.TemporaryFile() as err:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
                try:
                    proc.wait(RENDER_LIMIT if run is None else run)
                except subprocess.TimeoutExpired:
                    raise PictureError(TOO_SLOW, lasting=run is None) from None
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
        except OSError as e:   # no temp file, no process, no memory: the machine's trouble, not the region's
            print(f"[regions] could not run the PDF reader: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            raise PictureError("the picture could not be made on this machine", lasting=False) from None
        if png_size(png) is None:
            raise PictureError("the picture was empty")
        return png
    finally:
        _slots.release()
        if out:
            try:
                os.unlink(out)
            except OSError:
                pass


class Pictures:
    """The pictures of regions of one paper, made on first use and kept (a failure too, so a region that cannot be
    made is not tried again in the same request). `get` is called with a page and box the server has already
    checked against the paper; `png` is None when the picture could not be made, and `why` then says so in words.
    A region that failed for its own sake (a timeout, a crash, bad output) is also remembered across requests, until
    the PDF changes, so a chat's later questions do not pay for it again; a trouble of the moment is not."""

    _memo = OrderedDict()    # (path, size, mtime, page, box) -> png, shared by every request: a follow-up needs no child
    _failed = OrderedDict()  # the same key -> the fixed phrase of why it could not be made
    _memo_lock = threading.Lock()

    def __init__(self, pdf_path, run=None, wait=None):
        self.pdf = Path(pdf_path) if pdf_path else None
        self.png, self.why = {}, {}
        self.limits = {} if run is None else {"run": run, "wait": wait}

    def get(self, page, box, make=True):
        """The picture, or None. With `make` False no child is ever started: a picture that is not already there
        counts as one that could not be made (the question lock is held then, and it must never wait on a render)."""
        k = key(page, box)
        if k in self.png:
            return self.png[k]
        try:
            if self.pdf is None:
                raise PictureError("the paper's PDF is not available")
            self.png[k] = self._made(page, box, make)
        except PictureError as e:
            self.png[k], self.why[k] = None, str(e)
        return self.png[k]

    def _made(self, page, box, make):
        try:
            st = self.pdf.stat()
        except OSError:
            raise PictureError("the paper's PDF is not available") from None
        mk = (str(self.pdf), st.st_size, st.st_mtime_ns, *key(page, box))
        with self._memo_lock:
            if mk in self._memo:
                self._memo.move_to_end(mk)
                return self._memo[mk]
            if mk in self._failed:
                self._failed.move_to_end(mk)
                raise PictureError(self._failed[mk])
        if not make:
            raise PictureError(NOT_MADE, lasting=False)
        try:
            png = render_in_child(self.pdf, page, box, **self.limits)
        except PictureError as e:
            if e.lasting:
                with self._memo_lock:
                    self._failed[mk] = str(e)
                    while len(self._failed) > FAILED_SIZE:
                        self._failed.popitem(last=False)
            raise
        with self._memo_lock:
            self._memo[mk] = png
            while len(self._memo) > CACHE_SIZE:
                self._memo.popitem(last=False)
        return png

    def why_not(self, page, box):
        return self.why.get(key(page, box), "")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
