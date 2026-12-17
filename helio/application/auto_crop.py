"""Auto-crop: a box round the object on a dark surround, with a margin, and
the chrome ball and scale bar left out.

Works on any evenly lit picture of the capture (the solve's colour, or the
brightest of the photographs).  The object is the largest bright region; the
other sizeable regions (the ball in its foam, the scale on its block) are
kept outside the box where they lie in its margin.  Used by Inspect's Auto
button (it sets the selection) and by Batch (each object is cut to it after
solving, before its exports).
"""
from __future__ import annotations

import numpy as np

DEFAULT_MARGIN_PCT = 10.0        # each side, as a share of the object's shorter side


def _grey8(picture) -> np.ndarray:
    a = np.asarray(picture)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float32).mean(axis=2)
    a = a.astype(np.float32)
    hi = float(np.percentile(a, 99.5)) or 1.0
    return np.clip(a / hi * 255.0, 0, 255).astype(np.uint8)


KEEP_MARGIN = 0.75               # a side is not pulled in past this share of its margin to leave a thing out


def object_box(picture, margin_pct: float = DEFAULT_MARGIN_PCT, *, side: int = 1200,
               always_leave_out: bool = False) -> dict | None:
    """{"box": (x1, y1, x2, y2) to crop to, "object": the object's own box,
    "left_out": how many other things (ball, scale) were kept outside,
    "kept_in": how many lie in the margin because leaving them out would have
    cut it below KEEP_MARGIN of its width}, in *picture*'s pixels; None when no
    object stands out from the surround.

    The margin comes first: every side gets it where the photograph has room.
    A ball or scale in it is left out only when that costs a quarter of the
    margin or less; *always_leave_out* leaves it out whatever it costs."""
    import cv2
    g = _grey8(picture)
    H, W = g.shape
    k = min(1.0, side / float(max(H, W)))
    s = cv2.resize(g, (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA) if k < 1 else g
    s = cv2.GaussianBlur(s, (5, 5), 0)
    h, w = s.shape
    # the surround's level from the picture's edge, where the object seldom reaches
    e = max(2, int(0.03 * min(h, w)))
    edge = np.concatenate([s[:e].ravel(), s[-e:].ravel(), s[:, :e].ravel(), s[:, -e:].ravel()])
    bg = float(np.median(edge))
    mad = float(np.median(np.abs(edge - bg))) + 1.0
    t, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # just above the surround: a dark object (leather on velvet) is far nearer the surround
    # than a white card or the ball is, and a threshold between those would split it
    t = bg + max(6.0 * mad, 10.0, 0.2 * max(0.0, float(t) - bg))
    m = (s > t).astype(np.uint8)
    r = max(1, int(round(min(h, w) * 0.004)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    n, lab, stats, _c = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    if areas.max() < 0.01 * h * w or areas.max() > 0.97 * h * w:
        return None                          # nothing stands out, or no surround to tell it from
    # the object: large, towards the middle, and whole in the frame; a colour card or
    # scale is usually at the side and often runs off the edge
    cx = stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH] / 2.0
    cy = stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT] / 2.0
    off = np.hypot((cx - w / 2.0) / w, (cy - h / 2.0) / h) / 0.7071
    edge_touch = ((stats[1:, cv2.CC_STAT_LEFT] <= 1) | (stats[1:, cv2.CC_STAT_TOP] <= 1)
                  | (stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH] >= w - 1)
                  | (stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT] >= h - 1))
    score = areas * (1.0 - 0.6 * off) * np.where(edge_touch, 0.5, 1.0)
    i_obj = 1 + int(np.argmax(score))

    def box_of(i):
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        return [x, y, x + bw, y + bh]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
    ob = box_of(i_obj)
    parts = {i_obj}
    grown = True
    while grown:                             # pieces of the object (a dark object lit unevenly)
        grown = False
        for i in range(1, n):
            if i in parts or stats[i, cv2.CC_STAT_AREA] < 0.0005 * h * w:
                continue
            b = box_of(i)
            inside = (min(b[2], ob[2]) - max(b[0], ob[0])) * (min(b[3], ob[3]) - max(b[1], ob[1]))
            if overlap(b, ob) and inside > 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
                parts.add(i)
                ob = [min(ob[0], b[0]), min(ob[1], b[1]), max(ob[2], b[2]), max(ob[3], b[3])]
                grown = True
    ow, oh = ob[2] - ob[0], ob[3] - ob[1]
    pad = margin_pct / 100.0 * min(ow, oh)
    box = [max(0.0, ob[0] - pad), max(0.0, ob[1] - pad), min(float(w), ob[2] + pad),
           min(float(h), ob[3] + pad)]
    left_out = kept_in = 0
    for i in range(1, n):
        if i in parts or stats[i, cv2.CC_STAT_AREA] < 0.0004 * h * w:
            continue
        b = box_of(i)
        if b[2] <= box[0] or b[0] >= box[2] or b[3] <= box[1] or b[1] >= box[3]:
            continue                         # already outside
        # pull in the one side that keeps the most, never into the object itself
        cands = []
        if b[0] >= ob[2]:
            cands.append((2, b[0]))
        if b[2] <= ob[0]:
            cands.append((0, b[2]))
        if b[1] >= ob[3]:
            cands.append((3, b[1]))
        if b[3] <= ob[1]:
            cands.append((1, b[3]))
        if not cands:
            continue                         # it overlaps the object: nothing to do
        def area_after(c):
            bb = list(box)
            bb[c[0]] = c[1]
            return (bb[2] - bb[0]) * (bb[3] - bb[1])
        side_i, v = max(cands, key=area_after)
        gap = max(1.0, 0.004 * max(h, w))
        new = max(v - gap, ob[side_i]) if side_i in (2, 3) else min(v + gap, ob[side_i])
        if not always_leave_out and abs(new - ob[side_i]) < KEEP_MARGIN * pad:
            kept_in += 1                     # the margin is worth more than leaving it out
            continue
        box[side_i] = new
        left_out += 1
    inv = 1.0 / k
    full = lambda bb: (int(max(0, round(bb[0] * inv))), int(max(0, round(bb[1] * inv))),
                       int(min(W, round(bb[2] * inv))), int(min(H, round(bb[3] * inv))))
    return {"box": full(box), "object": full(ob), "left_out": left_out, "kept_in": kept_in}
