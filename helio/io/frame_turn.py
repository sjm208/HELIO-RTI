"""Photographs read turned by quarter turns: the batch's "right way up".

When the batch finds that a page or binding was photographed sideways or
upside down (helio.application.upright), the object's photographs are read
turned from then on, by every reader that loads a capture frame: the solve's
loader (helio.io.image_loader), read_frame (the ball search, the PTM and HSH
fits, the light stacks, the Relight frames) and the heritage archive's stack.
So the solve, the crop and every export see one turned object, and nothing is
written beside the photographs.  The lights are turned with them
(turn_lights), so each still lights the surface from where it did.

Turns are held per photograph (its absolute path) and only while the batch is
on that object: the batch sets them after calibrating and clears them before
the next object, so the main window's own captures are never touched.

*k* is NumPy's: np.rot90(img, k), k quarter turns anticlockwise (k = -1, or 3,
is a quarter turn clockwise).
"""
from __future__ import annotations

import math
import os
import threading

import numpy as np

_lock = threading.Lock()
_TURNS: dict[str, int] = {}


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def set_turn(paths, k: int) -> None:
    """Read each of *paths* turned by *k* quarter turns anticlockwise from now on."""
    k = int(k) % 4
    with _lock:
        for p in paths:
            if k:
                _TURNS[_key(p)] = k
            else:
                _TURNS.pop(_key(p), None)


def clear(paths=None) -> None:
    """Read *paths* (all, when None) as photographed again."""
    with _lock:
        if paths is None:
            _TURNS.clear()
        else:
            for p in paths:
                _TURNS.pop(_key(p), None)


def turn_of(path) -> int:
    """The quarter turns *path* is read with (0: as photographed)."""
    if not _TURNS:
        return 0
    with _lock:
        return _TURNS.get(_key(path), 0)


def apply(path, img):
    """*img*, read from *path*, turned as set for it (unchanged when none is)."""
    if img is None or not _TURNS:
        return img
    k = turn_of(path)
    if not k:
        return img
    return np.ascontiguousarray(np.rot90(img, k))


def turn_lights(L, k: int):
    """Light directions (n, 3+), +Y up, turned with a picture turned *k* quarter
    turns anticlockwise: each light keeps its place relative to the object."""
    if L is None:
        return None
    k = int(k) % 4
    L = np.array(L, copy=True)
    if not k:
        return L
    a = k * math.pi / 2.0
    c, s = round(math.cos(a)), round(math.sin(a))
    x, y = L[:, 0].copy(), L[:, 1].copy()
    L[:, 0] = c * x - s * y
    L[:, 1] = s * x + c * y
    return L
