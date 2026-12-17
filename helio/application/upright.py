"""Which way up a page or binding is, from its writing: the batch's "right way up".

Tesseract's orientation and script detection (``--psm 0``) reads the shapes
of the letters and says how far the picture must be turned for them to stand
upright.  It is asked four times, of the object's picture as photographed and
turned by each quarter turn, and the object is turned only when at least
three of the four answers agree on the same turn and are sure of it together
(AGREE, SURE).  A cover with no lettering, a monogram or tooling alone gives
answers that disagree or are unsure, and the object is left as photographed:
this is for pages and bindings with writing, not for coins, seals or symbols.

The picture is the median of a few frames spread through the capture (the
raking shadows of any one frame cancel), in grey, CLAHE-levelled and scaled
to DETECT_PX on its long side.

Tesseract is bundled with HELIO (tesseract/ inside the app, with its osd
model); a copy installed on the computer (Homebrew, the UB Mannheim installer
on Windows, or HELIO_TESSERACT) is used when the bundle has none.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np

#: Long side of the picture Tesseract reads.
DETECT_PX = 2400
#: Frames the picture is the median of.
FRAMES = 5
#: Of the four readings, how many must agree on the turn.
AGREE = 3
#: The agreeing readings' summed orientation confidence, at least.
SURE = 8.0
#: ...and their share of all four readings' confidence, at least.
SHARE = 0.75
TIMEOUT_S = 60


@dataclass
class Upright:
    turn_cw: int | None        # degrees clockwise to stand upright: 0, 90, 180, 270; None: unsure
    confidence: float          # the agreeing readings' summed confidence
    agree: int                 # how many of the four readings agreed
    note: str                  # for the batch report

    @property
    def k(self) -> int:
        """np.rot90's k (anticlockwise quarter turns) that stands it upright."""
        return (-(self.turn_cw or 0) // 90) % 4


# ── Tesseract ─────────────────────────────────────────────────────────

def _bundled_dirs():
    roots = []
    if getattr(sys, "_MEIPASS", None):
        roots.append(sys._MEIPASS)
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
        roots += [exe_dir, os.path.join(exe_dir, "..", "Resources"), os.path.join(exe_dir, "..", "Frameworks")]
    return [os.path.join(r, "tesseract") for r in roots]


def find_tesseract() -> tuple[str, str | None] | None:
    """(the tesseract program, its tessdata folder or None for its own), or None."""
    exe = "tesseract.exe" if os.name == "nt" else "tesseract"
    env = os.environ.get("HELIO_TESSERACT")
    if env and os.path.isfile(env):
        return env, None
    for d in _bundled_dirs():
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            td = os.path.join(d, "tessdata")
            return p, (td if os.path.isdir(td) else None)
    found = shutil.which("tesseract")
    if found:
        return found, None
    for p in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract",
              r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.isfile(p):
            return p, None
    return None


_available: bool | None = None


def available() -> bool:
    """Whether a Tesseract with the orientation model can be run."""
    global _available
    if _available is None:
        _available = False
        t = find_tesseract()
        if t is not None:
            try:
                out = _run(t, ["--list-langs"])
                _available = "osd" in out.split()
            except Exception:
                _available = False
    return _available


def _run(t, args) -> str:
    exe, tessdata = t
    env = dict(os.environ)
    if tessdata:
        env["TESSDATA_PREFIX"] = tessdata
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=TIMEOUT_S, env=env, **kw)
    return (p.stdout or "") + "\n" + (p.stderr or "")


def read_orientation(grey: np.ndarray) -> tuple[int, float] | None:
    """Tesseract's (degrees clockwise to turn *grey* upright, confidence), or None
    when it found too little writing to say."""
    t = find_tesseract()
    if t is None:
        return None
    fd, path = tempfile.mkstemp(suffix=".png", prefix="helio_osd_")
    os.close(fd)
    try:
        cv2.imwrite(path, grey)
        out = _run(t, [path, "stdout", "--psm", "0", "-l", "osd", "--dpi", "300"])
    except Exception:
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    rot = re.search(r"Rotate:\s*(\d+)", out)
    conf = re.search(r"Orientation confidence:\s*([\d.]+)", out)
    if not rot or not conf:
        return None
    return int(rot.group(1)) % 360, float(conf.group(1))


# ── the object ────────────────────────────────────────────────────────

def detection_picture(paths, frames: int = FRAMES) -> np.ndarray | None:
    """The median of up to *frames* photographs spread through *paths*, grey,
    levelled and scaled to DETECT_PX: the writing without any one light's shadows."""
    from helio.core.frame_read import read_frame
    paths = list(paths)
    if not paths:
        return None
    pick = sorted({int(round(i)) for i in np.linspace(0, len(paths) - 1, min(frames, len(paths)))})
    # Halved only when the halves are still bigger than the picture: a small frame
    # halved and enlarged again blurs its letters past reading.
    first = read_frame(paths[pick[0]], cv2.IMREAD_REDUCED_GRAYSCALE_2)
    flag = (cv2.IMREAD_REDUCED_GRAYSCALE_2 if first is not None and max(first.shape) >= DETECT_PX
            else cv2.IMREAD_GRAYSCALE)
    ims = []
    for i in pick:
        im = first if (i == pick[0] and flag == cv2.IMREAD_REDUCED_GRAYSCALE_2) else read_frame(paths[i], flag)
        if im is None:
            continue
        if im.dtype != np.uint8:
            im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if ims and im.shape != ims[0].shape:
            im = cv2.resize(im, ims[0].shape[::-1], interpolation=cv2.INTER_AREA)
        ims.append(im)
    if not ims:
        return None
    m = np.median(np.stack(ims), axis=0).astype(np.uint8) if len(ims) > 1 else ims[0]
    s = DETECT_PX / float(max(m.shape))
    m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(m)


def decide(grey: np.ndarray, read=read_orientation) -> Upright:
    """Which way up *grey* stands: read as it is and at each quarter turn,
    turned only when the readings agree (see the module's note)."""
    votes: dict[int, list[float]] = {}
    total, read_n = 0.0, 0
    for j in range(4):                                 # j quarter turns anticlockwise
        got = read(np.ascontiguousarray(np.rot90(grey, j)))
        if got is None:
            continue
        rot, conf = got
        read_n += 1
        total += conf
        turn = (rot - 90 * j) % 360                   # what the picture as photographed needs
        votes.setdefault(turn, []).append(conf)
    if not votes:
        return Upright(None, 0.0, 0, "left as photographed: no writing the reader could find")
    turn, confs = max(votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
    sure = sum(confs)
    if len(confs) < AGREE or sure < SURE or sure < SHARE * total:
        return Upright(None, sure, len(confs),
                       f"left as photographed: the writing's direction was not clear "
                       f"({len(confs)} of 4 readings agreed, confidence {sure:.1f})")
    if turn == 0:
        return Upright(0, sure, len(confs),
                       f"the right way up already ({len(confs)} of 4 readings, confidence {sure:.1f})")
    how = {90: "a quarter turn clockwise", 180: "half a turn", 270: "a quarter turn anticlockwise"}[turn]
    return Upright(turn, sure, len(confs),
                   f"turned {how} so the writing reads upright "
                   f"({len(confs)} of 4 readings agreed, confidence {sure:.1f})")


def upright_for(paths) -> Upright:
    """Which way up the object in *paths* (one capture's photographs) stands."""
    if not available():
        return Upright(None, 0.0, 0, "left as photographed: the text reader (Tesseract) is not installed")
    pic = detection_picture(paths)
    if pic is None:
        return Upright(None, 0.0, 0, "left as photographed: the photographs could not be read")
    return decide(pic)
