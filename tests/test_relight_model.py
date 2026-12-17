"""The relight model a capture can carry, and the virtual dome (helio.core.relight_model).

A known surface (relief, a colour pattern, a shiny half) is rendered under each
capture's lights; PTM and HSH are fitted from those, and judged against the true
picture under 40 lights the fit never saw.

    python tests/test_relight_model.py
"""
import math
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


H = W = 96
y, x = np.mgrid[0:H, 0:W] / H
Z = 0.08 * np.sin(9 * x) * np.cos(7 * y) + 0.05 * np.exp(-((x - .5) ** 2 + (y - .5) ** 2) / 0.02)
gy, gx = np.gradient(Z * H / 6)
N = np.dstack([-gx, gy, np.ones_like(Z)])
N /= np.linalg.norm(N, axis=2, keepdims=True)
ALB = 0.25 + 0.5 * np.sin(4 * x) ** 2
SPEC = 0.15 * (x > 0.5)


def render(L, colour=False):
    out = []
    for l in np.asarray(L, float):
        l = l / np.linalg.norm(l)
        hv = l + [0, 0, 1]
        hv /= np.linalg.norm(hv)
        s = np.maximum(N @ l, 0)
        g = np.maximum(N @ hv, 0) ** 30 * (s > 0)
        lin = np.clip(ALB * s + SPEC * g + 0.02, 0, 1)
        v = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255
        out.append(np.dstack([v, v * 0.8, v * 0.6]) if colour else v.reshape(-1))
    return np.array(out, np.float32)


def ring(n, el, off=0.0):
    e = math.radians(el)
    return np.array([[math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)]
                     for a in np.linspace(0, 2 * math.pi, n, endpoint=False) + off])


TEST = np.vstack([ring(14, 25, .1), ring(14, 45, .2), ring(12, 65, .3)])
TRUTH = render(TEST)


def err(basis, c):
    from helio.core import relight_model as R
    return float(np.abs(basis(R._unit(TEST)) @ c - TRUTH).mean())


def main():
    from helio.core import relight_model as R
    print("=" * 60)
    print("Relight model and virtual dome")
    print("=" * 60)

    print("\nThe lights")
    sp = R.light_spread(ring(8, 35))
    check("a copy stand's eight lamps: 8 lights, one height, 45° apart",
          sp["n"] == 8 and sp["heights"] == 1 and abs(sp["az_gap"] - 45) < 1, sp)
    sp = R.light_spread(np.vstack([ring(8, 20), ring(8, 40, .4), ring(8, 65)]))
    check("a dome's 24: three heights", sp["n"] == 24 and sp["heights"] == 3, sp)
    half = ring(12, 40)[:6]
    check("lamps on one side only: the gap is found", R.light_spread(half)["az_gap"] > 150)
    bad = np.vstack([ring(8, 35), [[np.nan] * 3], [[0, 0.5, -0.2]]])
    check("unusable rows (no light, below the object) are not counted", R.light_spread(bad)["n"] == 8)

    print("\nThe model each capture carries")
    s8 = R.summary(ring(8, 35))
    check("8 at one height: PTM and HSH from the virtual dome",
          s8["ptm_dome"] and s8["hsh_dome"] and s8["tier"] == "shape", s8["text"])
    s12 = R.summary(np.vstack([ring(6, 25), ring(6, 55, .5)]))
    check("12 at two heights: PTM from the photographs, HSH from the dome",
          not s12["ptm_dome"] and s12["hsh_dome"] and s12["tier"] == "ptm", s12["text"])
    s24 = R.summary(np.vstack([ring(8, 20), ring(8, 40, .4), ring(8, 65)]))
    check("24 at three heights: both from the photographs", not s24["ptm_dome"] and not s24["hsh_dome"]
          and s24["tier"] == "hsh", s24["text"])
    check("Never: the photographs alone, and the note says HSH may be noisy",
          not R.summary(ring(8, 35), "never")["hsh_dome"] and "noisy" in R.summary(ring(8, 35), "never")["text"])
    check("Always: the dome even for a full dome", R.summary(np.vstack([ring(8, 20), ring(8, 40, .4),
                                                                         ring(8, 65)]), "always")["hsh_dome"])
    check("every note says how many lights at how many heights", "8 lights at 1 height" in s8["text"])

    print("\nThe steadied fit")
    A = R.hsh_basis(R._unit(np.vstack([ring(8, 20), ring(8, 40, .4), ring(8, 65)])))
    check("well-spread lights: exactly least squares", np.allclose(R.stable_projector(A, 0), np.linalg.pinv(A), atol=1e-8))
    A1 = R.hsh_basis(R._unit(ring(9, 35)))
    P1 = R.stable_projector(A1, 0)
    check("nine in one ring: the coefficients stay bounded (plain least squares runs away)",
          np.abs(P1).max() < 50 and np.abs(np.linalg.pinv(A1)).max() > np.abs(P1).max(),
          (np.abs(P1).max(), np.abs(np.linalg.pinv(A1)).max()))

    print("\nOn a known surface, judged at 40 lights the fit never saw")
    Nf = N.reshape(-1, 3)
    for name, L in (("6 at 35°", ring(6, 35)), ("8 at 35° (copy stand)", ring(8, 35))):
        I = render(L)
        for bname, basis, free in (("PTM", R.ptm_basis, R.PTM_CONSTANT), ("HSH", R.hsh_basis, R.HSH_CONSTANT)):
            plain = np.linalg.lstsq(basis(R._unit(L)), I, rcond=None)[0]
            dome, used = R.fit(I, L, Nf, basis, free, setting="auto")
            e0, e1 = err(basis, plain), err(basis, dome)
            check(f"{name}, {bname}: the dome is used and predicts far better ({e0:.1f} → {e1:.1f} of 255)",
                  used and e1 < 5 and e1 < e0 / 2, (e0, e1))
    L24 = np.vstack([ring(8, 20), ring(8, 40, .4), ring(8, 65)])
    I24 = render(L24)
    c24, used = R.fit(I24, L24, Nf, R.hsh_basis, R.HSH_CONSTANT, setting="auto")
    check("24 at three heights: the photographs alone, as good as least squares",
          not used and abs(err(R.hsh_basis, c24) - err(R.hsh_basis, np.linalg.lstsq(
              R.hsh_basis(R._unit(L24)), I24, rcond=None)[0])) < 1e-3)
    L8, I8 = ring(8, 35), render(ring(8, 35))
    (cp, _a), (ch, _b) = R.fit_many(I8, L8, Nf, [(R.ptm_basis, R.PTM_CONSTANT, "always"),
                                                (R.hsh_basis, R.HSH_CONSTANT, "always")])
    sp_, _u = R.fit(I8, L8, Nf, R.ptm_basis, R.PTM_CONSTANT, setting="always")
    check("PTM and HSH together give the same as each alone", np.allclose(cp, sp_, atol=1e-3))
    Ic = render(L8, colour=True).reshape(8, -1, 3)
    cc, _u = R.fit(Ic, L8, Nf, R.hsh_basis, R.HSH_CONSTANT, setting="always")
    check("colour: three channels, each fitted", cc.shape == (9, H * W, 3)
          and np.allclose(cc[..., 1], cc[..., 0] * 0.8, rtol=0.05, atol=1.0))
    lo_d = R.leave_one_out(I8, L8, Nf, R.hsh_basis, R.HSH_CONSTANT, setting="always")
    lo_p = R.leave_one_out(I8, L8, Nf, R.hsh_basis, R.HSH_CONSTANT, setting="never")
    # in one ring, a left-out photograph lies between its neighbours: the photographs alone
    # predict it well; the dome's gain is at heights never photographed (above), and it
    # must not lose the photographed ones
    check(f"leave one out: the dome still predicts each photograph closely ({lo_d:.1f} of 255)",
          lo_d < 2.0 and lo_p is not None, (lo_p, lo_d))

    print("\nIn the solve and the exports")
    from helio.application.pipeline import relight_coefficients
    from helio.core.processing import compute_ptm_hsh_coefficients
    ptm, hsh, info = relight_coefficients(L24, I24, N, "auto", loo=False)
    p0, h0 = compute_ptm_hsh_coefficients(L24, I24)
    check("a capture that carries both: the same coefficients as before", np.allclose(ptm, p0, atol=1e-3)
          and np.allclose(hsh, h0, atol=1e-3) and not info["hsh_dome"])
    ptm8, hsh8, info8 = relight_coefficients(L8, I8, N, "auto")
    check("a copy stand: both from the dome, the shapes Helio stores, the check's errors recorded",
          ptm8.shape == (6, H * W) and hsh8.shape == (9, H * W) and info8["ptm_dome"]
          and info8["loo_hsh"] is not None, info8)
    _p, _h, inf_n = relight_coefficients(L8, I8, None, "auto", loo=False)
    check("no normals: no dome, said so", not inf_n["hsh_dome"])

    from helio.io import openlime_hsh as O
    col = render(L8, colour=True).astype(np.uint8)
    out = tempfile.mkdtemp(prefix="helio_relight_")
    res = O.export(out, lambda k: col[k], L8, H, W, normals=N, layout="image", relight_dome="auto")
    planes = [os.path.join(out, f"plane_{k}.jpg") for k in range(9)]
    readme = open(os.path.join(out, "README.txt"), encoding="utf-8").read()
    check("OpenLIME HSH from eight photographs: written, with the virtual dome",
          all(os.path.exists(f) for f in planes) and res["relight"]["hsh_dome"], res.get("relight"))
    check("…and its read-me says what was estimated", "virtual dome" in readme and "estimated" in readme)
    from helio.application.export_web import NothingToExport, openlime_hsh_package
    try:
        openlime_hsh_package(tempfile.mkdtemp(), ["a.jpg"] * 8, L8, normals=None)
        msg = ""
    except NothingToExport as e:
        msg = str(e)
    check("without normals, eight photographs are still refused for HSH", "nine or more" in msg, msg)
    try:
        O.export(tempfile.mkdtemp(), lambda k: col[k], L8, H, W, normals=N, layout="image",
                 relight_dome="never")
        msg = ""
    except ValueError as e:
        msg = str(e)
    check("…and so they are with the dome turned off", "at least 9" in msg, msg)

    from helio.application import paradata
    from helio.domain.settings import ProcessingSettings
    pd = paradata.build(record=dict(relight=info8), images=[], lights=L8, light_source="sphere",
                        settings=ProcessingSettings(), tone="srgb", solved=False, check=None,
                        results=[], base=out)
    check("the paradata keeps it, and its read-me says it",
          pd["relight"]["hsh_dome"] and "Relight (PTM, HSH)" in paradata.readme(pd))
    check("the setting is a processing setting, Automatic by default",
          ProcessingSettings().relight_dome == "auto")

    print("\n" + "=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
