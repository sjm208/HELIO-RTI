"""The second sweep for the chrome balls (helio.core.ball_sweep), on synthetic
photographs made like the hard cases on the T7 manuscript captures: satin
balls (a soft glow, not a sharp spot), a warm reflection of the page in each,
two balls at opposite corners, the camera knocked between shots, and the
first search's circle too small."""
from __future__ import annotations

import math
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = FAIL = 0


def check(name, ok, detail=None):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail if detail is not None else ''}")


def lamp(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def draw_ball(img, cx, cy, r, L, glow=True, warm=True):
    """A satin ball lit by L (camera straight above): a grey body, the lamp's soft
    glow where N = (L + V)/|L + V|, and a warm crescent (the page) that stays put."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    disc = d <= r
    img[disc] = (60, 60, 60)
    N = L + np.array([0, 0, 1.0])
    N /= np.linalg.norm(N)
    hx, hy = cx + N[0] * r, cy - N[1] * r
    if warm:                                         # the page, reflected: warm, and does not move
        cres = disc & (np.hypot(xx - (cx - 0.35 * r), yy - (cy - 0.45 * r)) < 0.35 * r)
        img[cres] = (60, 150, 230)                   # BGR: orange
    if glow:                                         # the lamp's glow adds to what is there
        g = np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (r / 7.0) ** 2)) * 190
        for c in range(3):
            img[..., c] = np.where(disc, np.clip(img[..., c] + g, 0, 255), img[..., c])
    return hx, hy


def capture(folder, lamps, balls, shift_from=None, shift=(0, 0), size=(1400, 1000), dark=()):
    os.makedirs(folder, exist_ok=True)
    paths = []
    rng = np.random.default_rng(3)
    for i, L in enumerate(lamps):
        img = np.full((size[1], size[0], 3), 14, np.uint8)
        img = np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        img[300:700, 400:1000] = (120, 160, 190)      # the page
        for cx, cy, r in balls:
            draw_ball(img, cx, cy, r, L, glow=i not in dark)
        if shift_from is not None and i >= shift_from:
            M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
            img = cv2.warpAffine(img, M, size, borderValue=(14, 14, 14))
        p = os.path.join(folder, f"f{i + 1:02d}.png")
        cv2.imwrite(p, img)
        paths.append(p)
    return paths


def angle(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1, 1))))


def main():
    from helio.core import ball_sweep as BS
    BS.REDUCE = 1                                  # the synthetic frames are small
    tmp = tempfile.mkdtemp(prefix="helio_sweep_")
    lamps = [lamp(az, 40) for az in range(0, 360, 45)]
    balls = [(150, 150, 70), (1250, 850, 80)]

    print("\nTwo satin balls, eight lamps, a warm reflection in each")
    paths = capture(os.path.join(tmp, "a"), lamps, balls)
    seeds = [(150 + 25, 150, 52), (1250, 850 - 20, 58)]  # the first search's: off and too small
    sw = BS.second_sweep(paths, seeds)
    check("both balls outlined from rough, too-small circles", sw is not None and len(sw["balls"]) == 2,
          sw and sw["balls"])
    if sw:
        errs = [abs(b[2] - t[2]) / t[2] for b, t in zip(sorted(sw["balls"]), sorted(balls))]
        cerr = [math.hypot(b[0] - t[0], b[1] - t[1]) for b, t in zip(sorted(sw["balls"]), sorted(balls))]
        check("…each rim within 4% of the true radius and 4 px of the centre",
              max(errs) < 0.04 and max(cerr) < 4, (errs, cerr))
        got = sw["lights"]
        e = [angle(got[i], lamps[i]) for i in range(len(lamps)) if np.isfinite(got[i]).all()]
        check("…a light for every frame, the warm reflection not taken for the lamp",
              len(e) == len(lamps), len(e))
        check("…each within 4° of the lamp", e and max(e) < 4.0, [round(x, 1) for x in e])

    print("\nThe camera knocked after the fourth frame")
    paths = capture(os.path.join(tmp, "b"), lamps, balls, shift_from=4, shift=(0, -60))
    sw = BS.second_sweep(paths, seeds)
    ok = sw is not None and np.isfinite(sw["lights"]).all()
    check("every frame still read: the moved frames lined up first", ok, sw and sw["lights"])
    check("…and the report says which frames moved and by how much",
          ok and any("5, 6, 7, 8 had moved" in t and "60 px" in t for t in sw["notes"]), sw and sw["notes"])
    if ok:
        e = [angle(sw["lights"][i], lamps[i]) for i in range(len(lamps))]
        check("…each light within 4° of its lamp", max(e) < 4.0, [round(x, 1) for x in e])

    print("\nA ball found from the other's look")
    paths = capture(os.path.join(tmp, "c"), lamps, balls)
    sw = BS.second_sweep(paths, seeds[:1])
    check("given only the first ball, the second (another corner) is found too",
          sw is not None and len(sw["balls"]) == 2, sw and sw["balls"])

    print("\nA frame whose lamp the balls do not show")
    paths = capture(os.path.join(tmp, "d"), lamps, balls, dark=(2,))   # frame 3: no glow on either ball
    sw = BS.second_sweep(paths, seeds)
    check("that frame comes back empty (NaN), not guessed; the others are read",
          sw is not None and not np.isfinite(sw["lights"][2]).all()
          and int(np.isfinite(sw["lights"]).all(axis=1).sum()) == 7, sw and sw["lights"])

    print("\nA black ball on black velvet, a window in it, lamps behind it (the M5 captures)")
    folder = os.path.join(tmp, "f")
    os.makedirs(folder, exist_ok=True)
    cx, cy, r = 700, 300, 120
    m5 = [lamp(az, 35) for az in (20, 70, 120, 170, 220, 270, 320, 300)]
    behind = (4, 5)                                     # the lamp below the ball: no highlight
    paths = []
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:1000, 0:1400].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    for i, L in enumerate(m5):
        img = np.full((1000, 1400, 3), 4, np.float32)
        img += rng.normal(0, 1.2, img.shape)            # velvet grain
        img[700:, :] = 150                              # the card under the ball, as on M5
        disc = d <= r
        img[disc] = 8                                   # a black ball: no lighter than the velvet
        # the lamps' soft glow lights part of the ball in each frame
        N = L + np.array([0, 0, 1.0]); N /= np.linalg.norm(N)
        hx, hy = cx + N[0] * r, cy - N[1] * r
        if i not in behind:
            glow = 90 * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (0.55 * r) ** 2))
            spot = 200 * np.exp(-((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (r / 14) ** 2))
            img += np.where(disc, glow + spot, 0)[..., None]
        win = disc & (np.abs(xx - cx) < 18) & (np.abs(yy - (cy - 0.75 * r)) < 12)
        img[win] += 30                                  # a window in the room: dim, never moves
        q = os.path.join(folder, f"m{i + 1}.png")
        cv2.imwrite(q, np.clip(img, 0, 255).astype(np.uint8))
        paths.append(q)
    sw = BS.second_sweep(paths, [(cx + 20, cy - 25, 0.76 * r)])
    ok = sw is not None and len(sw["balls"]) == 1
    check("the black ball is outlined from a circle 24% too small and off-centre",
          ok and abs(sw["balls"][0][2] / r - 1) < 0.06 and math.hypot(sw["balls"][0][0] - cx, sw["balls"][0][1] - cy) < 0.06 * r,
          sw and sw["balls"])
    if ok:
        got = sw["lights"]
        check("…the frames with the lamp behind the ball are left out, not given the window's direction",
              all(not np.isfinite(got[i]).all() for i in behind), got)
        e = [angle(got[i], m5[i]) for i in range(len(m5)) if i not in behind and np.isfinite(got[i]).all()]
        check("…every other frame read, each within 5° of its lamp",
              len(e) == len(m5) - len(behind) and max(e) < 5.0, [round(x, 1) for x in e])
        check("…and the report says why those frames were left out",
              any("left out" in t and "5, 6" in t for t in sw["notes"]), sw["notes"])

    print("\nNothing like a ball")
    p = os.path.join(tmp, "e")
    os.makedirs(p, exist_ok=True)
    blank = []
    for i in range(4):
        q = os.path.join(p, f"{i}.png")
        cv2.imwrite(q, np.full((400, 400, 3), 14, np.uint8))
        blank.append(q)
    check("no ball: None, so the first search's answer stands",
          BS.second_sweep(blank, [(200, 200, 40)]) is None)

    print("\n" + "=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
    print("=" * 60)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
