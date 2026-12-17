"""The second sweep for the chrome balls: run when the first search cannot read
a light from every photograph.

The first search seeds a circle on each ball and fits its rim; on a satin or
frosted ball (a soft glow rather than a sharp spot) lit from the side, with
the lit page reflected in it, that rim fit can settle on the glow inside the
ball, and every highlight then looks as if it sits at the ball's edge ("below
the horizon") and is refused.  This sweep reads each photograph once and:

1. Outlines every ball on the photographs' brightest-of-all composite, where
   the lights between them light the whole ball against the dark surround:
   the bright region about the seed, its outer edge points, and a circle fitted
   to them by RANSAC (stray points from a reflection or the foam are outliers).
2. Looks for further balls of the same size on that composite (Hough circles),
   kept only when round and bright like the first and when a highlight moves
   across them from frame to frame (a button or a fixed reflection does not).
3. Finds each frame's highlight on each ball as the peak of its brightness
   smoothed at the glow's own scale, favouring white light over the warm
   reflection of the page, less what does not change between frames; the
   highlight is the centre of the glow about that peak.
4. Each frame's light is the mean of the balls that show it, and the notes say
   how far the balls disagree (lights near the object differ across it).

Returns lights in frame order, NaN where no ball shows that frame's light.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from helio.core.frame_read import read_frame

REDUCE = 2                      # the frames are read at half size: a 250 px ball keeps 125 px


def _ransac_circle(x, y, iters: int = 400, tol: float = 2.0, seed: int = 7):
    """(cx, cy, r, inlier share) of the circle most points lie on, refined by
    least squares on its inliers."""
    from helio.core.sphere import kasa_circle
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = len(x)
    if n < 12:
        return None
    rng = np.random.default_rng(seed)
    best, best_in = None, None
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        ax, ay, bx, by, cx_, cy_ = x[i[0]], y[i[0]], x[i[1]], y[i[1]], x[i[2]], y[i[2]]
        d = 2 * (ax * (by - cy_) + bx * (cy_ - ay) + cx_ * (ay - by))
        if abs(d) < 1e-9:
            continue
        ux = ((ax * ax + ay * ay) * (by - cy_) + (bx * bx + by * by) * (cy_ - ay)
              + (cx_ * cx_ + cy_ * cy_) * (ay - by)) / d
        uy = ((ax * ax + ay * ay) * (cx_ - bx) + (bx * bx + by * by) * (ax - cx_)
              + (cx_ * cx_ + cy_ * cy_) * (bx - ax)) / d
        r = math.hypot(ax - ux, ay - uy)
        inl = np.abs(np.hypot(x - ux, y - uy) - r) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (ux, uy, r), inl
    if best is None or best_in.sum() < 12:
        return None
    cx, cy, r = kasa_circle(x[best_in], y[best_in])
    return cx, cy, r, float(best_in.mean())


def _outline(mx: np.ndarray, cx: float, cy: float, r: float):
    """The ball about (cx, cy) on the composite *mx* (grey, reduced pixels): its
    outer edge points fitted by RANSAC.  (cx, cy, r, how much of the rim fits)
    or None."""
    H, W = mx.shape
    R = 2.0 * r
    x1, y1 = int(max(0, cx - R)), int(max(0, cy - R))
    x2, y2 = int(min(W, cx + R)), int(min(H, cy + R))
    win = cv2.GaussianBlur(mx[y1:y2, x1:x2], (0, 0), max(1.0, r / 60.0))
    if win.size == 0:
        return None
    # just above the surround, measured round the window's border: the ball's body
    # (dimmer than its highlights) is then one region with them
    e = max(2, int(0.06 * min(win.shape)))
    border = np.concatenate([win[:e].ravel(), win[-e:].ravel(), win[:, :e].ravel(), win[:, -e:].ravel()])
    bg = float(np.median(border))
    mad = float(np.median(np.abs(border - bg))) + 1.0
    inner = win[int(0.35 * win.shape[0]):int(0.65 * win.shape[0]), int(0.35 * win.shape[1]):int(0.65 * win.shape[1])]
    body = float(np.median(inner)) if inner.size else bg + 40
    t = bg + max(4.0 * mad, 0.12 * max(0.0, body - bg), 6.0)       # the dim rim is the ball too
    m = (win > t).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    # holes in the ball (a dark reflection mid-ball) filled: what the surround cannot reach
    ff = np.pad(m, 1)
    flood = ff.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    m = (ff | ~flood.astype(bool).view(np.uint8).astype(bool) * 255)[1:-1, 1:-1] if False else \
        ((ff > 0) | (flood == 0))[1:-1, 1:-1]
    hh, ww = m.shape
    sx, sy = cx - x1, cy - y1

    def rays(ox, oy, rmax):
        """Where each of 180 rays from (ox, oy) first leaves the ball: a ray that
        runs on into a ball touching this one ends far out, an outlier to the fit."""
        xs, ys = [], []
        steps = np.arange(1.0, rmax, 0.5)
        for a in np.linspace(0, 2 * math.pi, 180, endpoint=False):
            px = (ox + steps * math.cos(a)).astype(int)
            py = (oy + steps * math.sin(a)).astype(int)
            ok = (px >= 0) & (py >= 0) & (px < ww) & (py < hh)
            if not ok.all():
                px, py = px[ok], py[ok]
            if len(px) == 0:
                continue
            inside = m[py, px]
            # the first run of 'outside' long enough not to be a dark speck on the ball
            out = ~inside
            run = np.convolve(out.astype(np.int32), np.ones(5, np.int32), "valid")
            hit = np.flatnonzero(run == 5)
            if len(hit) and hit[0] > 4:
                xs.append(px[hit[0]])
                ys.append(py[hit[0]])
        return np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    if not (0 <= int(sy) < hh and 0 <= int(sx) < ww):
        return None
    ox, oy = sx, sy
    fit = None
    for _ in range(3):                         # from the seed, then from each fit's centre
        xs, ys = rays(ox, oy, 1.9 * r)
        f = _ransac_circle(xs, ys, tol=max(1.5, r / 50.0))
        if f is None:
            break
        fit = f
        if math.hypot(f[0] - ox, f[1] - oy) < 1.0:
            break
        ox, oy = f[0], f[1]
    if fit is None:
        return None
    # the rim itself: along each ray, where the brightness falls most steeply from the
    # ball to the surround, within 20% of the circle the mask gave (no threshold in it)
    fx0, fy0, fr0, _sh = fit
    sm = cv2.GaussianBlur(win.astype(np.float32), (0, 0), max(1.0, fr0 / 80.0))
    ex, ey = [], []
    ts = np.arange(0.8 * fr0, 1.2 * fr0, 0.5)
    for a in np.linspace(0, 2 * math.pi, 240, endpoint=False):
        px = fx0 + ts * math.cos(a)
        py = fy0 + ts * math.sin(a)
        ok = (px >= 0) & (py >= 0) & (px < ww - 1) & (py < hh - 1)
        if ok.sum() < 8:
            continue
        prof = cv2.remap(sm, px[ok].astype(np.float32)[None], py[ok].astype(np.float32)[None],
                         cv2.INTER_LINEAR)[0]
        d = np.diff(prof)
        j = int(np.argmin(d))
        if d[j] < -0.5:
            ex.append(px[ok][j])
            ey.append(py[ok][j])
    edge = _ransac_circle(np.asarray(ex), np.asarray(ey), tol=max(1.5, fr0 / 60.0))
    if edge is not None and abs(edge[2] / fr0 - 1.0) < 0.2:
        fit = edge
    fx, fy, fr, share = fit
    return fx + x1, fy + y1, fr, share


def _outline_dark(mx: np.ndarray, cx: float, cy: float, r: float):
    """A black ball on black velvet (the M5 captures): its body is no lighter than
    the surround, so _outline's threshold and steepest-fall rim find a glow's edge
    inside it.  Here the composite is brightened (gamma 0.35) until every part the
    lamps ever lit shows against the velvet, and a circle is fitted to the outer
    edge of the lit region that overlaps the seed most.  (cx, cy, r, share) in
    *mx*'s pixels, or None when the surround is not dark."""
    H, W = mx.shape
    R = 2.0 * r
    x1, y1 = int(max(0, cx - R)), int(max(0, cy - R))
    x2, y2 = int(min(W, cx + R)), int(min(H, cy + R))
    win = mx[y1:y2, x1:x2].astype(np.float32)
    if win.size == 0:
        return None
    e = max(2, int(0.06 * min(win.shape)))
    # the top and sides only: a card or the object may fill the bottom of the window
    border = np.concatenate([win[:e].ravel(), win[:, :e].ravel(), win[:, -e:].ravel()])
    if float(np.median(border)) > 20.0:
        return None
    g = cv2.GaussianBlur(255.0 * (win / 255.0) ** 0.35, (0, 0), max(1.0, r / 40.0))
    gb = np.concatenate([g[:e].ravel(), g[:, :e].ravel(), g[:, -e:].ravel()])
    # the velvet's own level and grain (its dust specks are a few bright pixels, so the
    # median and spread, not a high percentile, which settles on them)
    vel = float(np.median(gb))
    base = vel + max(6.0, 4.0 * float(np.median(np.abs(gb - vel))))
    yy, xx = np.mgrid[0:win.shape[0], 0:win.shape[1]]
    seed = (np.hypot(xx - (cx - x1), yy - (cy - y1)) <= r)
    kk = max(3, int(r / 8) | 1)
    best_fit = None
    # Lamps light some balls brightly and some dimly: several levels above the velvet are
    # tried, and the circle whose edge fits best, of a ball's size, is kept.
    for lift in (4.0, 10.0, 20.0, 35.0, 55.0):
        m = (g > base + lift).astype(np.uint8)
        # a faint halo can join the ball to a card or the object below it: thin joins cut
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        n, lab, _st, _ce = cv2.connectedComponentsWithStats(m, 8)
        if n <= 1:
            continue
        overlap = np.bincount(lab[seed].ravel(), minlength=n)
        overlap[0] = 0
        b = int(np.argmax(overlap))
        if overlap[b] < 0.2 * seed.sum():
            continue
        cnts, _h = cv2.findContours((lab == b).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea).astype(np.float32))[:, 0, :].astype(np.float64)
        pts = []
        for a, c2 in zip(hull, np.roll(hull, -1, axis=0)):
            steps = max(1, int(np.hypot(*(c2 - a))))
            pts.extend(a + t * (c2 - a) for t in np.linspace(0.0, 1.0, steps, endpoint=False))
        if len(pts) < 12:
            continue
        pts = np.asarray(pts)
        inside = ((pts[:, 0] > 2) & (pts[:, 1] > 2)
                  & (pts[:, 0] < win.shape[1] - 3) & (pts[:, 1] < win.shape[0] - 3))
        f = _ransac_circle(pts[inside, 0], pts[inside, 1], tol=max(1.5, r / 50.0))
        if f is None or not (0.8 * r <= f[2] <= 1.7 * r):
            continue
        if best_fit is None or f[3] > best_fit[3]:
            best_fit = f
    if best_fit is None:
        return None
    return best_fit[0] + x1, best_fit[1] + y1, best_fit[2], best_fit[3]


def _more_balls(mx: np.ndarray, balls: list, limit: int = 4) -> list:
    """Further balls like those already found, on the composite (reduced pixels):
    the first ball's own look (a disc ringed by the lamps' highlights) matched
    across the picture, and Hough circles of its size."""
    if not balls:
        return []
    bx, by, r = balls[0]
    k = min(1.0, 1600.0 / max(mx.shape))
    small = cv2.resize(mx, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else mx.copy()
    rs = r * k
    found = []
    R = int(round(1.15 * rs))
    tx, ty = int(round(bx * k)), int(round(by * k))
    tpl = small[ty - R:ty + R + 1, tx - R:tx + R + 1]
    if tpl.shape[0] == 2 * R + 1 and tpl.shape[1] == 2 * R + 1 and R >= 6:
        res = cv2.matchTemplate(small.astype(np.float32), tpl.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        res = res.copy()
        for _ in range(8):
            _mn, mv, _ml, (px, py) = cv2.minMaxLoc(res)
            if mv < 0.45:
                break
            found.append(((px + R) / k, (py + R) / k, r))
            cv2.circle(res, (px, py), int(2 * R), -1.0, -1)
    blur = cv2.GaussianBlur(small, (0, 0), 1.5)
    c = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=2.0 * rs, param1=60, param2=22,
                         minRadius=int(max(4, 0.75 * rs)), maxRadius=int(1.3 * rs) + 1)
    if c is not None:
        found += [(x / k, y / k, rr / k) for x, y, rr in c[0][:12]]
    out = []
    for X, Y, RR in found:
        if any(math.hypot(X - b[0], Y - b[1]) < 0.9 * (RR + b[2]) for b in balls + out):
            continue
        out.append((float(X), float(Y), float(RR)))
        if len(balls) + len(out) >= limit:
            break
    return out


def _highlight(crop: np.ndarray, static: np.ndarray | None, r: float):
    """The highlight in one frame's crop of a ball (BGR, centred, radius *r*):
    (dx, dy from the centre, quality) or None."""
    f = crop.astype(np.float32)
    v = f.max(axis=2)
    s = (v - f.min(axis=2)) / np.maximum(v, 1.0)
    w = v * (1.0 - np.clip(s, 0, 1)) ** 2               # white light, not the warm page's reflection
    if static is not None:
        w = np.maximum(0.0, w - static)                 # what does not move with the light
    w = cv2.GaussianBlur(w, (0, 0), max(1.0, r / 12.0))
    h, ww = w.shape
    yy, xx = np.mgrid[0:h, 0:ww]
    c = (ww - 1) / 2.0, (h - 1) / 2.0
    disc = np.hypot(xx - c[0], yy - c[1]) <= 0.92 * r
    if not disc.any():
        return None
    wd = np.where(disc, w, 0.0)
    peak = float(wd.max())
    med = float(np.median(w[disc])) + 1e-3
    if peak <= 0 or peak / med < 1.25:
        return None
    py, px = np.unravel_index(int(np.argmax(wd)), wd.shape)
    m = (wd >= 0.85 * peak).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, 8)
    blob = lab == lab[py, px]
    wt = wd[blob]
    hx = float((xx[blob] * wt).sum() / wt.sum())
    hy = float((yy[blob] * wt).sum() / wt.sum())
    _highlight.peak = peak                              # how bright, for the fixed-reflection test
    return hx - c[0], hy - c[1], peak / med


def second_sweep(paths, seeds, *, focal_px: float | None = None) -> dict | None:
    """Lights for every frame from every ball, read again carefully.

    *seeds*: (cx, cy, r) rough circles from the first search, full-resolution
    pixels.  Returns {"lights": (n, 3) with NaN rows, "balls": [(cx, cy, r)],
    "per_ball": [(n, 3)], "notes": [str]} or None when no ball is outlined."""
    from helio.core.sphere import Sphere, light_from_highlight, view_vector
    k = REDUCE
    flag = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}[k]
    frames, mx = [], None
    for p in paths:
        im = read_frame(p, flag)
        if im is None:
            frames.append(None)
            continue
        if im.dtype != np.uint8:
            im = (im / 257).astype(np.uint8)
        frames.append(im)
        g = im.max(axis=2)
        mx = g.copy() if mx is None else np.maximum(mx, g[:mx.shape[0], :mx.shape[1]])
    if mx is None:
        return None
    # Frames that moved (the camera knocked between shots): each lined up on the
    # first by the whole picture's shift, so every ball is where the first frame has it.
    moved = []
    ref = next(f for f in frames if f is not None)
    q = 4
    def small_grey(f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (g.shape[1] // q, g.shape[0] // q), interpolation=cv2.INTER_AREA).astype(np.float32)
    g0 = small_grey(ref)
    han = cv2.createHanningWindow(g0.shape[::-1], cv2.CV_32F)
    for i, f in enumerate(frames):
        if f is None or f is ref:
            continue
        (dx, dy), resp = cv2.phaseCorrelate(g0, small_grey(f)[:g0.shape[0], :g0.shape[1]], han)
        dx, dy = dx * q, dy * q
        if resp > 0.3 and math.hypot(dx, dy) > 4.0:
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            frames[i] = cv2.warpAffine(f, M, (f.shape[1], f.shape[0]), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT)
            moved.append((i + 1, dx * k, dy * k))
    if moved:
        mx = None
        for f in frames:
            if f is None:
                continue
            g = f.max(axis=2)
            mx = g.copy() if mx is None else np.maximum(mx, g[:mx.shape[0], :mx.shape[1]])
    H, W = mx.shape
    balls = []
    for sx, sy, sr in seeds:
        o = _outline(mx, sx / k, sy / k, sr / k)
        # a black ball on black: the lit region's outer edge, when it fits better
        od = _outline_dark(mx, sx / k, sy / k, sr / k)
        if od is not None and od[3] >= 0.4 and od[2] >= 0.8 * sr / k and (o is None or od[3] > o[3]):
            o = od
        # the first search's rim errs inside a ball, never outside: a circle much smaller
        # than its is something else (a ring the ball sits in, a highlight cluster)
        if o is not None and o[2] < 0.8 * sr / k:
            continue
        if o is not None and o[3] > 0.35 and not any(
                math.hypot(o[0] - b[0], o[1] - b[1]) < 0.5 * (o[2] + b[2]) for b in balls):
            balls.append(o[:3])
    if not balls:
        return None
    for x, y, rr in _more_balls(mx, balls):
        o = _outline(mx, x, y, rr)
        if o is not None and o[3] > 0.5 and abs(o[2] / balls[0][2] - 1) < 0.35:
            balls.append(o[:3])
    n = len(paths)
    per_ball, used, quality = [], [], []
    reflections: set[int] = set()
    faint: set[int] = set()
    for bx, by, br in balls:
        R = int(math.ceil(br))
        x1, y1 = int(round(bx)) - R, int(round(by)) - R
        if x1 < 0 or y1 < 0 or x1 + 2 * R + 1 > W or y1 + 2 * R + 1 > H:
            crops = [None] * n                              # partly out of the frame: not used
        else:
            crops = [None if f is None else f[y1:y1 + 2 * R + 1, x1:x1 + 2 * R + 1] for f in frames]
        good = [c for c in crops if c is not None]
        if len(good) < 3:
            continue
        stack = []
        for c in good:
            f = c.astype(np.float32)
            v = f.max(axis=2)
            s = (v - f.min(axis=2)) / np.maximum(v, 1.0)
            stack.append(v * (1.0 - np.clip(s, 0, 1)) ** 2)
        static = np.min(np.stack(stack), axis=0)
        sph = Sphere(bx * k + (k - 1) / 2.0, by * k + (k - 1) / 2.0, br * k)
        view = view_vector(sph.cx, sph.cy, W * k, H * k, focal_px) if focal_px else (0.0, 0.0, 1.0)
        L = np.full((n, 3), np.nan, np.float32)
        Q = np.zeros(n, np.float32)
        peaks = np.full(n, np.nan)
        pos = [(np.nan, np.nan)] * n
        spots = []
        for i, c in enumerate(crops):
            if c is None:
                continue
            hl = _highlight(c, static, br)
            if hl is None:
                continue
            dx, dy, q = hl
            spots.append((dx, dy))
            peaks[i] = _highlight.peak
            pos[i] = (dx, dy)
            v = light_from_highlight(sph, sph.cx + dx * k, sph.cy + dy * k, view)
            if v[2] > math.sin(math.radians(5.0)):
                L[i] = v
                Q[i] = q
        # A fixed light in the room (a window, a screen) shows in the ball in every
        # frame; where the lamp is behind the ball it is all there is, and was read as
        # the lamp (M5: two frames given the window's direction).  A highlight in the
        # same place as another frame's and far dimmer than the lamps' is that light.
        lit = np.flatnonzero(np.isfinite(peaks))
        if len(lit) >= 3:
            strong = float(np.median(peaks[lit]))
            for i in lit:
                if peaks[i] < 0.25 * strong:
                    # far fainter than the lamps' highlights: a scrap of glow, not the lamp
                    L[i] = np.nan
                    Q[i] = 0.0
                    faint.add(i + 1)
                    continue
                if peaks[i] >= 0.5 * strong:
                    continue
                twins = [j for j in lit if j != i
                         and math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) < 0.08 * br]
                if twins:
                    L[i] = np.nan
                    Q[i] = 0.0
                    reflections.add(i + 1)
        # a ball whose "highlight" stays put is not a ball lit by these lamps
        if len(spots) >= 3 and float(np.std(np.asarray(spots), axis=0).max()) < 0.05 * br:
            continue
        if np.isfinite(L).all(axis=1).sum() >= 3:
            per_ball.append(L)
            quality.append(Q)
            used.append((sph.cx, sph.cy, sph.r))
    if not per_ball:
        return None
    A = np.stack(per_ball)                                  # (balls, n, 3)
    ok = np.isfinite(A).all(axis=2)
    Qs = np.stack(quality)
    # Balls that disagree by far more than lamps near the object explain (30°): one is
    # reading a reflection, not the lamp.  The clearer highlight is kept when it is
    # clearly the clearer; otherwise that frame is left out rather than guessed.
    resolved = dropped = 0

    def spread(i, idx):
        V = A[idx, i].astype(np.float64)
        return float(np.degrees(np.arccos(np.clip(V @ V.T, -1, 1))).max())
    # how far the balls usually differ in this capture (lamps near the object, balls far
    # apart): a frame is in conflict only when it differs far more than that
    spreads = [spread(i, np.flatnonzero(ok[:, i])) for i in range(n) if ok[:, i].sum() > 1]
    limit = max(30.0, (float(np.median(spreads)) if spreads else 0.0) + 25.0)
    settled = [i for i in range(n) if ok[:, i].any() and spread(i, np.flatnonzero(ok[:, i])) <= limit]
    agreed = []
    for i in settled:
        v = np.where(ok[:, i][:, None], A[:, i], 0.0).sum(axis=0)
        agreed.append((i, v / np.linalg.norm(v)))
    for i in range(n):
        idx = np.flatnonzero(ok[:, i])
        if len(idx) < 2 or spread(i, idx) <= limit:
            continue
        # each photograph has its own lamp: a reading that lands on another frame's
        # light (within 22°: half the 45° between lamps on an eight-lamp ring) is a reflection of it
        near = []
        for b in idx:
            others = [float(np.degrees(np.arccos(np.clip(float(A[b, i] @ v), -1, 1))))
                      for j, v in agreed if j != i]
            near.append(min(others) if others else 180.0)
        near = np.asarray(near)
        if (near < 22.0).any() and (near >= 22.0).sum() == 1:
            ok[idx[near < 22.0], i] = False
            resolved += 1
            continue
        q = Qs[idx, i]
        order = np.argsort(q)[::-1]
        if q[order[0]] >= 1.3 * q[order[1]]:
            ok[np.delete(idx, order[0]), i] = False
            resolved += 1
        else:
            ok[idx, i] = False
            dropped += 1
    S = np.where(ok[..., None], A, 0.0).sum(axis=0)
    cnt = ok.sum(axis=0)
    lights = np.full((n, 3), np.nan, np.float32)
    have = cnt > 0
    lights[have] = S[have] / np.linalg.norm(S[have], axis=1, keepdims=True)
    notes = []
    if moved:
        far = max(math.hypot(m[1], m[2]) for m in moved)
        notes.append(f"Frame{'s' if len(moved) > 1 else ''} {', '.join(str(m[0]) for m in moved)} "
                     f"had moved (up to {far:.0f} px: the camera shifted between shots) and "
                     f"{'were' if len(moved) > 1 else 'was'} lined up before the balls were read.")
    notes += [f"Lights from the careful sweep: {len(used)} ball{'s' if len(used) > 1 else ''} "
              f"outlined on all the photographs together (radius "
              f"{', '.join(f'{b[2]:.0f}' for b in used)} px); a light in {int(have.sum())} of {n} frames."]
    dim = sorted(i for i in faint if not have[i - 1])
    if dim:
        notes.append(f"Frame{'s' if len(dim) > 1 else ''} {', '.join(map(str, dim))} showed no clear "
                     f"highlight from the lamp (under a quarter as bright as the others: the lamp "
                     f"behind or below the ball) and {'were' if len(dim) > 1 else 'was'} left out.")
    gone = sorted(i for i in reflections if not have[i - 1])
    if gone:
        notes.append(f"Frame{'s' if len(gone) > 1 else ''} {', '.join(map(str, gone))} showed only a "
                     f"fixed light in the room (a window or screen seen in the ball, dim and in the "
                     f"same place as in other frames), not the lamp, and "
                     f"{'were' if len(gone) > 1 else 'was'} left out.")
    if resolved or dropped:
        notes.append(f"Where the balls disagreed by more than {limit:.0f}° (a reflection read as the lamp) "
                     + (f"the clearer highlight was kept in {resolved} frame{'s' if resolved != 1 else ''}"
                        if resolved else "")
                     + (f"{'; ' if resolved else ''}{dropped} frame{'s' if dropped != 1 else ''} with no clear answer "
                        f"{'were' if dropped != 1 else 'was'} left out" if dropped else "") + ".")
    if len(per_ball) > 1:
        both = ok.sum(axis=0) > 1
        if both.any():
            ang = []
            for i in np.flatnonzero(both):
                vs = A[ok[:, i], i]
                m = lights[i]
                ang.append(float(np.degrees(np.arccos(np.clip(vs @ m, -1, 1))).max()))
            notes.append(f"Each frame's light is the mean of the balls that show it; they differ "
                         f"by up to {max(ang):.0f}° from it (the lights are near the object).")
    return {"lights": lights, "balls": used, "per_ball": per_ball, "notes": notes}
