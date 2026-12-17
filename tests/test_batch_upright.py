"""The batch's right way up, and its HSH RTI for objects with nine or more photographs.

* Photographs read turned (helio.io.frame_turn): every reader, only the paths
  set, cleared again; lights turned with the picture light it as before.
* The decision (helio.application.upright.decide): turned only when three of
  four readings agree and are sure; otherwise left as photographed.
* With Tesseract here: a page of writing photographed sideways and upside down
  is read the right way; a page with no writing is left alone.
* The window, end to end: two pages photographed sideways with their light
  files, and the same page photographed upright, Turn pages and bindings the
  right way up ticked, and the HSH RTI: the sideways page comes out with the
  upright one's normal map, its lights turned with it; the HSH is made for the twelve-photograph page and
  made for the twelve- and eight-photograph pages (the virtual dome fills an
  eight's gaps), and noted as not made, not failed, for a three-photograph one.

    python tests/test_batch_upright.py
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["HELIO_QT_SETTINGS"] = os.path.join(tempfile.mkdtemp(prefix="helio_qt_"), "prefs.ini")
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


WORDS = ["The quick brown fox jumps over", "the lazy dog. Pack my box with",
         "five dozen liquor jugs, and then", "sphinx of black quartz, judge",
         "my vow. How vexingly quick daft", "zebras jump over the old wall."]


def page(h=900, w=640, writing=True):
    """(albedo 0-1, normals (h, w, 3) +Y up) of a page: dark ink, a gentle cockle."""
    import cv2
    import numpy as np
    ink = np.zeros((h, w), np.uint8)
    if writing:
        for i, t in enumerate(WORDS * 2):
            cv2.putText(ink, t, (24, 60 + i * 64), cv2.FONT_HERSHEY_COMPLEX, 0.78, 255, 2, cv2.LINE_AA)
    alb = 0.9 - 0.75 * ink.astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    z = 6.0 * np.sin(xx / w * np.pi * 2.0) * np.cos(yy / h * np.pi) + 0.6 * ink / 255.0
    gy, gx = np.gradient(z)
    n = np.dstack([-gx, gy, np.ones_like(z)])               # +Y up: rows go down
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return alb, n


def lights(n):
    import numpy as np
    out = []
    for i in range(n):
        az, el = 2 * np.pi * i / n, np.radians(35 + 25 * (i % 3))
        out.append([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.asarray(out, np.float32)


def photograph(folder, alb, n, L_up, k_photo):
    """Frames of the page as the camera saw it, turned *k_photo* quarter turns
    anticlockwise, with a light file in the photographs' own frame."""
    import cv2
    import numpy as np
    from helio.io.frame_turn import turn_lights
    from helio.io.sidecars import write_lp
    os.makedirs(folder, exist_ok=True)
    paths = []
    for i, lv in enumerate(L_up):
        img = alb * np.clip(n @ lv, 0, None)
        img = np.rot90(np.clip(img * 255, 0, 255).astype(np.uint8), k_photo)
        p = os.path.join(folder, f"frame_{i:02d}.png")
        cv2.imwrite(p, np.dstack([img] * 3))
        paths.append(p)
    L_photo = turn_lights(L_up, k_photo)
    write_lp(os.path.join(folder, os.path.basename(folder) + ".lp"), L_photo, paths)
    return paths, L_photo


def main():
    import cv2
    import numpy as np
    from helio.application import upright as U
    from helio.io import frame_turn as FT
    print("=" * 60)
    print("Batch: the right way up, and the HSH RTI")
    print("=" * 60)

    print("\nPhotographs read turned")
    tmp = tempfile.mkdtemp(prefix="helio_upright_")
    a = np.arange(12, dtype=np.uint8).reshape(3, 4)
    pa, pb = os.path.join(tmp, "a.png"), os.path.join(tmp, "b.png")
    for p in (pa, pb):
        cv2.imwrite(p, a)
    from helio.core.frame_read import read_frame
    from helio.io.image_loader import load_and_process_single
    FT.set_turn([pa], 1)
    ra, rb = read_frame(pa, cv2.IMREAD_GRAYSCALE), read_frame(pb, cv2.IMREAD_GRAYSCALE)
    rgb, grey = load_and_process_single(pa)
    check("read_frame and the solve's loader read a set photograph turned, another not",
          np.array_equal(ra, np.rot90(a, 1)) and np.array_equal(rb, a)
          and rgb.shape[:2] == (4, 3) and grey.shape == (4, 3))
    FT.clear()
    check("…and as photographed once cleared", np.array_equal(read_frame(pa, cv2.IMREAD_GRAYSCALE), a))

    alb, n = page(120, 90)
    L = lights(6)
    ok = True
    for k in range(4):
        n_t = np.rot90(FT.turn_lights(n.reshape(-1, 3), k).reshape(n.shape), k)
        for lv, lt in zip(L, FT.turn_lights(L, k)):
            ok &= np.allclose(np.rot90(n @ lv, k), n_t @ lt, atol=1e-5)
    check("lights turned with the picture light the turned surface exactly as before (each quarter)", ok)

    print("\nThe decision")

    def reader(answers):
        it = iter(answers)
        return lambda _g: next(it)
    g = np.zeros((40, 30), np.uint8)
    d = U.decide(g, read=reader([(90, 5.0), (180, 6.0), (270, 4.0), (0, 5.0)]))
    check("four readings agreeing on a quarter turn clockwise: turned (np k = 3)",
          d.turn_cw == 90 and d.k == 3 and d.agree == 4 and "quarter turn clockwise" in d.note, d)
    d = U.decide(g, read=reader([(180, 2.0), (180, 2.2), (0, 1.8), (0, 2.0)]))
    check("readings that disagree: left as photographed", d.turn_cw is None and "not clear" in d.note, d)
    d = U.decide(g, read=reader([(0, 1.0), (90, 1.1), (180, 0.9), None]))
    check("three agreeing but unsure together: left", d.turn_cw is None, d)
    d = U.decide(g, read=reader([None] * 4))
    check("no writing found: left, and said so", d.turn_cw is None and "no writing" in d.note, d)
    d = U.decide(g, read=reader([(0, 6.0), (90, 6.0), (180, 6.0), (270, 6.0)]))
    check("already upright: no turn", d.turn_cw == 0 and d.k == 0, d)

    have = U.available()
    print(f"\nWith Tesseract ({U.find_tesseract()[0] if have else 'not installed: skipped'})")
    if have:
        alb, n = page()
        L_up = lights(5)
        for k_photo in (1, 2):
            paths, _ = photograph(os.path.join(tmp, f"text_{k_photo}"), alb, n, L_up, k_photo)
            u = U.upright_for(paths)
            check(f"a page photographed {('sideways', 'upside down')[k_photo - 1]} is read the right way "
                  f"({u.note})", u.turn_cw is not None and (k_photo + u.k) % 4 == 0, u)
        alb0, n0 = page(writing=False)
        paths, _ = photograph(os.path.join(tmp, "blank"), alb0, n0, L_up, 1)
        u = U.upright_for(paths)
        check(f"a page with no writing is left as photographed ({u.note})", u.turn_cw is None, u)

    print("\nThe batch list")
    from helio.application.batch import BATCH_EXPORTS, batch_keys
    from helio_qt.publish_catalog import DESTINATIONS
    pub = {f.key for fmts in DESTINATIONS.values() for f in fmts}
    check("HSH RTI for RelightLab and OpenLIME is in the batch's own list, as Publish's format",
          batch_keys().get("openlime_hsh") == "openlime_hsh" and "openlime_hsh" in pub
          and any(k == "openlime_hsh" for _g, it in BATCH_EXPORTS for k, *_ in it))

    print("\nThe window, end to end")
    if not have:
        print("  (skipped: needs Tesseract)")
    else:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv)
        import helio_qt.window as hw
        hw.QMessageBox.warning = staticmethod(lambda *a, **k: None)
        w = hw.MainWindow(appearance="dark")
        parent = tempfile.mkdtemp(prefix="helio_upright_batch_")
        alb, n = page(720, 512)
        photograph(os.path.join(parent, "page_twelve"), alb, n, lights(12), 1)
        photograph(os.path.join(parent, "page_eight"), alb, n, lights(8), 1)
        photograph(os.path.join(parent, "page_three"), alb, n, lights(3), 1)
        photograph(os.path.join(parent, "page_upright"), alb, n, lights(12), 0)
        dlg = w.show_batch()
        dlg.choose_parent(parent)
        dlg.chk_auto.setChecked(False)
        dlg.chk_crop.setChecked(False)
        dlg.chk_align.setChecked(False)
        check("Turn pages and bindings the right way up is offered, off to start",
              dlg.chk_upright.isEnabled() and not dlg.chk_upright.isChecked())
        dlg.chk_upright.setChecked(True)
        for k, c in dlg.export_chk.items():
            c.setChecked(k in ("openlime_hsh", "combined"))
        out = tempfile.mkdtemp(prefix="helio_upright_out_")
        dlg.choose_out(out)
        dlg.start()
        w.wait_background()
        app.processEvents()
        res = dlg.result
        log = open(res["log"]).read() if res and res.get("log") else ""
        check("the four pages solved", res and res["ok"] == 4, log[-1500:])
        o12, o8, o3 = (res["objects"][k] for k in ("page_twelve", "page_eight", "page_three"))
        check("each turned a quarter clockwise, and the report says so",
              o12["turned_cw"] == 90 and o8["turned_cw"] == 90 and o3["turned_cw"] == 90
              and log.count("so the writing reads upright") == 3
              and "Turn pages and bindings the right way up: on" in log, log)
        nm = [f for f in o12["files"] if "normal" in os.path.basename(f).lower()
              and f.lower().endswith((".png", ".tif", ".tiff"))]
        img = cv2.imread(nm[0], cv2.IMREAD_UNCHANGED) if nm else None
        check("the exported normal map stands upright (taller than wide, as the page)",
              img is not None and img.shape[0] > img.shape[1], (nm, None if img is None else img.shape))
        o_up = res["objects"]["page_upright"]
        up = [f for f in o_up["files"] if os.path.basename(f) == "page_upright_normal_map.png"]
        tw = [f for f in o12["files"] if os.path.basename(f) == "page_twelve_normal_map.png"]
        a_up = cv2.imread(up[0], cv2.IMREAD_UNCHANGED).astype(np.float32) if up else None
        a_tw = cv2.imread(tw[0], cv2.IMREAD_UNCHANGED).astype(np.float32) if tw else None
        same = (a_up is not None and a_tw is not None and a_up.shape == a_tw.shape)
        cs = [np.corrcoef(a_up[..., c].ravel(), a_tw[..., c].ravel())[0, 1] for c in range(3)] if same else []
        check(f"…and its normal map is the one the page photographed upright gives "
              f"(correlation {', '.join(f'{c:.3f}' for c in cs)})",
              same and min(cs) > 0.98 and o_up["turned_cw"] == 0, (up, tw))
        hsh12 = [f for f in o12["files"] if "info.json" in f or "plane_" in f]
        check("the twelve-photograph page has its HSH RTI", bool(hsh12) and not o12["failed"],
              (o12["failed"], [os.path.basename(f) for f in o12["files"]][:20]))
        check("the eight-photograph page has it too (the virtual dome fills the gaps)",
              not o8["failed"] and not o8["not_made"]
              and any("plane_" in f or "info.json" in f for f in o8["files"]), o8)
        check("the three-photograph page: HSH noted as not made, not a failure",
              not o3["failed"] and any("openlime_hsh not made" in t and "this has 3" in t
                                       for t in o3["not_made"])
              and "openlime_hsh not made" in log, (o3, log[-800:]))
        check("no photograph is left read turned after the run", not FT._TURNS)
        check("the photographs themselves are untouched",
              cv2.imread(os.path.join(parent, "page_twelve", "frame_00.png")).shape[:2] == (512, 720))

    print(f"\nResults: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
