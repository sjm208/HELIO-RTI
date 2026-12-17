"""File › Batch Process Folders (the classic Overnight Batch).

Offscreen.  The shared scan and calibration chain on folders with known
contents: only subfolders with 3+ images count; a shared light file in the
parent is found; an object's own light file wins; an unreadable one is
logged and skipped, never leaving the last object's lights in place; a
.txt that is not a light file is ignored.  Then the window: three objects
solved and exported into their own folders, with a log; and a run stopped
part-way.

    python tests/test_qt_batch.py
"""
import os
import shutil
import sys
import tempfile
import time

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


def main():
    import numpy as np
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from helio.application import batch as B
    from helio.io.sidecars import write_lp
    from tools.make_golden import render_stack
    print("=" * 60)
    print("Batch processing")
    print("=" * 60)

    parent = tempfile.mkdtemp(prefix="helio_batch_")
    os.makedirs(os.path.join(parent, "obj_a"))
    paths, L = render_stack(os.path.join(parent, "obj_a"))
    for name in ("obj_b", "obj_c"):
        shutil.copytree(os.path.join(parent, "obj_a"), os.path.join(parent, name))
    os.makedirs(os.path.join(parent, "too_few"))
    for p in paths[:2]:
        shutil.copy(p, os.path.join(parent, "too_few"))
    write_lp(os.path.join(parent, "lights.lp"), L, paths)
    with open(os.path.join(parent, "obj_b", "dome.lp"), "w") as fh:
        fh.write("this is not a light file\n")
    with open(os.path.join(parent, "obj_c", "notes.txt"), "w") as fh:
        fh.write("1 2 3\n4 5 6\n7 8 9\n")
    L_own = L.copy()
    L_own[:, 2] *= 0.9
    own = os.path.join(parent, "obj_a", "obj_a.lp")
    write_lp(own, L_own / np.linalg.norm(L_own, axis=1, keepdims=True), paths)

    print("\nScan and calibration")
    found, shared = B.scan(parent)
    check("three object folders (the one with 2 images left out), the shared light file found",
          [os.path.basename(f) for f, _n in found] == ["obj_a", "obj_b", "obj_c"]
          and os.path.basename(shared or "") == "lights.lp", (found, shared))

    def no_ball(_paths):
        return None
    imgs = B._captures(os.path.join(parent, "obj_a"))
    La, src_a, kind_a = B.calibration_for(os.path.join(parent, "obj_a"), imgs, shared_lp=shared,
                                          detect=no_ball)
    check("an object's own light file comes first", kind_a == "file" and "obj_a.lp" in src_a
          and np.allclose(La[0], (L_own / np.linalg.norm(L_own, axis=1, keepdims=True))[0], atol=1e-4))
    log = []
    Lb, src_b, kind_b = B.calibration_for(os.path.join(parent, "obj_b"), imgs, shared_lp=shared,
                                          detect=no_ball, log=log)
    check("an unreadable one is logged and skipped: the shared file, not the last object's lights",
          kind_b == "file" and "lights.lp" in src_b and any("dome.lp" in ln for ln in log)
          and np.allclose(Lb, L / np.linalg.norm(L, axis=1, keepdims=True), atol=1e-4), (src_b, log))
    Lc, src_c, kind_c = B.calibration_for(os.path.join(parent, "obj_c"), imgs, shared_lp=None,
                                          detect=no_ball)
    check("notes.txt is not a light file; with nothing else, uncalibrated", Lc is None and kind_c == "pca",
          src_c)
    Ls, src_s, kind_s = B.calibration_for(os.path.join(parent, "obj_c"), imgs,
                                          detect=lambda p: L, shared_lp=shared)
    check("a ball found in the folder comes before the shared file", kind_s == "sphere", src_s)
    Lr, src_r, kind_r = B.calibration_for(os.path.join(parent, "obj_c"), imgs, roi=(10, 10, 5),
                                          detect=no_ball, shared_lp=shared)
    check("the drawn region failing falls to uncalibrated, as the classic (not the shared file)",
          kind_r == "pca" and "drawn region" in src_r, src_r)

    try:
        B.calibration_for(os.path.join(parent, "obj_c"), imgs, detect=no_ball, shared_lp=shared,
                          require_ball=True)
        check("no ball, told to require one: the object is skipped, not solved uncalibrated", False)
    except B.NoBall:
        check("no ball, told to require one: the object is skipped, not solved uncalibrated", True)

    print("\nAuto-crop")
    from helio.application.auto_crop import object_box
    pic = np.full((800, 1200, 3), 8, np.uint8)
    pic[200:600, 400:900] = 170                     # the object
    pic[60:110, 960:1010] = 230                     # the ball, beyond the object's corner
    pic[250:550, 920:960] = 200                     # the scale, in the margin to the right
    found = object_box(pic, 10.0)
    x1, y1, x2, y2 = found["box"] if found else (0, 0, 0, 0)
    check("the margin comes first: an even 10% on every side, the scale close beside it kept "
          "at the edge (and counted) rather than cut the margin to 1%",
          found is not None and 340 <= x1 <= 365 and 140 <= y1 <= 165 and 935 <= x2 <= 960
          and 635 <= y2 <= 660 and found["kept_in"] == 1, found)
    strict = object_box(pic, 10.0, always_leave_out=True)
    sx2 = strict["box"][2] if strict else 0
    check("…Always leave them out: that side is pulled in past the scale",
          strict is not None and 900 < sx2 < 920 and strict["left_out"] >= 1, strict)
    pic2 = pic.copy()
    pic2[250:550, 920:960] = 8
    pic2[250:550, 1040:1080] = 200                  # the scale beyond the margin
    far = object_box(pic2, 10.0)
    check("…a scale beyond the margin is simply outside the box",
          far is not None and far["box"][2] <= 1040 and far["kept_in"] == 0, far)
    check("nothing standing out from the surround: no box", object_box(np.full((300, 300), 40, np.uint8)) is None)

    rs = B.run([os.path.join(parent, "obj_c")], ["x"], tempfile.mkdtemp(), solve=lambda *a: None,
               export=lambda *a: [],
               calibrate=lambda f, i, lg: (_ for _ in ()).throw(B.NoBall("no chrome ball found")))
    check("the report lists an object skipped for want of a ball",
          rs["skipped"] and any("SKIP  obj_c" in ln for ln in rs["lines"])
          and any(ln.startswith("Skipped (no chrome ball could be read") for ln in rs["lines"]), rs["lines"])

    print("\nThe window")
    app = QApplication(sys.argv)
    import helio_qt.window as hw
    hw.QMessageBox.warning = staticmethod(lambda *a, **k: None)
    w = hw.MainWindow(appearance="dark")
    w.resize(1280, 860)
    w.show()
    acts = w.registry.actions
    check("File › Batch Process Folders is available (it was classic-only)", acts["file.batch"].isEnabled())
    dlg = w.show_batch()
    dlg.choose_parent(parent)
    check("the folders are listed and ticked; the shared light file is picked up",
          dlg.folders.count() == 3 and len(dlg.chosen_folders()) == 3
          and os.path.basename(dlg.shared_lp) == "lights.lp")
    dlg.chk_auto.setChecked(False)
    check("Line up shifted frames is offered and on to start", dlg.chk_align.isChecked())
    check("Sketchfab 3D models alone, in one click; the model's settings are named",
          (dlg.sketchfab_only() or True) and dlg.chosen_exports() == ["sketchfab"]
          and "mesh 1 : " in dlg.model_note.text())
    for k, c in dlg.export_chk.items():
        c.setChecked(k in ("heatmap", "gis_dem", "gis_hillshade", "sfs"))
    out = tempfile.mkdtemp(prefix="helio_batch_out_")
    dlg.choose_out(out)
    p = w.project
    t0 = time.time()
    seen = []
    dlg.sig.step.connect(lambda what, frac: seen.append((what, frac, dlg.status.text(),
                                                         dlg.bar.value(), dlg.windowTitle())))
    dlg.start()
    check("while it runs the window shows a clock straight away, and Close only hides it",
          dlg.running and "0:0" in dlg.status.text() and "so far" in dlg.status.text()
          and (dlg.reject() or True) and not dlg.isVisible() and dlg.running)
    check("…Batch Process Folders brings the same running window back, not an empty one",
          w.show_batch() is dlg and dlg.isVisible())
    w.wait_background()
    app.processEvents()
    res = dlg.result
    whats = [x[0] for x in seen]
    check("each object says what it is doing: the lights, the solve's stages, each export by name",
          any("lights" in t or "ball" in t for t in whats) and any("normals" in t.lower() for t in whats)
          and any(t.startswith("writing ") and "(1 of 4)" in t for t in whats), whats[:40])
    check("…with the object, the percentage done and the time so far; the bar moves within an object",
          any("Object 1 of 3: obj_a" in x[2] and "% done" in x[2] and "so far" in x[2] for x in seen)
          and len({x[3] for x in seen if "Object 1 of" in x[2]}) > 2
          and any(x[4].startswith("Batch — ") for x in seen), seen[-3:])
    check("…and once finished the title is back and the clock stopped",
          not dlg.running and not dlg._tick.isActive() and dlg.windowTitle() == "Batch process folders")
    check("three objects solved and exported", res is not None and res["ok"] == 3,
          None if res is None else res["lines"])
    a = res["objects"].get("obj_a", {}) if res else {}
    names = [os.path.basename(f) for f in a.get("files", [])]
    check("…each into its own folder: heatmap, DEM package, hillshade, eight raking renders",
          a and a["out"] == os.path.join(out, "obj_a") and not a["failed"]
          and any("heatmap" in n.lower() for n in names)
          and any(n.endswith("_Hillshade_MultiDir.tif") for n in names)
          and sum("_SfS_" in n for n in names) == 8, (names, a.get("failed")))
    check("…obj_a with its own lights, obj_b with the shared file (its own unreadable)",
          "obj_a.lp" in res["objects"]["obj_a"]["calibration"]
          and "lights.lp" in res["objects"]["obj_b"]["calibration"])
    logtxt = open(res["log"]).read() if res and res["log"] else ""
    check("the log says frames were lined up", "Line up shifted frames: on" in logtxt, logtxt[:600])
    check("a log of every object and its calibration", "OK    obj_c" in logtxt and "dome.lp" in logtxt,
          logtxt[-400:])
    check("the open project is untouched", p.result is None and not p.images)
    print(f"  ({time.time() - t0:.0f} s)")

    print("\nFolders from anywhere, outputs anywhere")
    elsewhere = tempfile.mkdtemp(prefix="helio_batch_elsewhere_")
    shutil.copytree(os.path.join(parent, "obj_a"), os.path.join(elsewhere, "obj_a"))   # same name
    shutil.copytree(os.path.join(parent, "obj_c"), os.path.join(elsewhere, "single"))
    dlg.clear_folders()
    n1 = dlg.add_paths([parent])
    n2 = dlg.add_paths([os.path.join(elsewhere, "single"), os.path.join(elsewhere, "obj_a")])
    n3 = dlg.add_paths([parent])
    check("a folder of objects adds each; an object's own folder adds itself; none twice",
          (n1, n2, n3) == (3, 2, 0) and dlg.folders.count() == 5, (n1, n2, n3))
    check("the list says they come from more than one place", "from 2 places" in dlg.folders_note.text(),
          dlg.folders_note.text())
    names = B.unique_names(dlg.chosen_folders())
    check("two objects of the same name from different places get different output names",
          len(set(names.values())) == 5 and sum(v.endswith("obj_a") for v in names.values()) == 2,
          names)
    f_a = os.path.join(parent, "obj_a")
    check("output: inside, beside, one folder, or arranged as the sources",
          B.output_dir("inside", f_a, "obj_a", None) == os.path.join(f_a, "obj_a_HELIO_exports")
          and B.output_dir("beside", f_a, "obj_a", None) == os.path.join(parent, "obj_a_HELIO_exports")
          and B.output_dir("one", f_a, "obj_a", "/out") == "/out/obj_a"
          and B.output_dir("mirror", f_a, "obj_a", "/out", os.path.dirname(parent))
          == os.path.join("/out", os.path.basename(parent), "obj_a"))
    lst = os.path.join(out, "my.heliobatch")
    dlg.folders.item(1).setCheckState(Qt.CheckState.Unchecked)
    dlg.save_list(lst)
    dlg.clear_folders()
    dlg.open_list(lst)
    check("a saved list opens again: its folders, what was unticked, its exports",
          dlg.folders.count() == 5 and len(dlg.chosen_folders()) == 4, dlg.status.text())
    for i in range(dlg.folders.count()):
        f = dlg.folders.item(i).data(Qt.ItemDataRole.UserRole)
        dlg.folders.item(i).setCheckState(Qt.CheckState.Checked if f.startswith(elsewhere)
                                          else Qt.CheckState.Unchecked)
    out2 = tempfile.mkdtemp(prefix="helio_batch_out2_")
    dlg.choose_out(out2)
    dlg.out_mode.setCurrentIndex(dlg.out_mode.findData("mirror"))
    dlg.chk_open.setChecked(False)
    dlg.start()
    w.wait_background()
    app.processEvents()
    r3 = dlg.result
    check("two objects from another place, written into one folder as they are arranged",
          r3 and r3["ok"] == 2 and all(o["out"].startswith(out2) for o in r3["objects"].values()),
          r3 and [o["out"] for o in r3["objects"].values()])
    rows = [dlg.folders.item(i).text() for i in range(dlg.folders.count())
            if dlg.folders.item(i).checkState() == Qt.CheckState.Checked]
    check("each object's row says how it went", all("✓ done" in t for t in rows), rows)
    dlg.start()
    w.wait_background()
    app.processEvents()
    r4 = dlg.result
    check("run again: objects already exported are passed over (a stopped run carries on)",
          r4 and all(o.get("already") for o in r4["objects"].values())
          and any("DONE" in ln for ln in r4["lines"]), r4 and r4["lines"][-8:])

    calls = []

    def cancel_on_second():
        calls.append(1)
        if len(calls) > 1:
            from helio.application.jobs import Cancelled
            raise Cancelled()
    r2 = B.run([os.path.join(parent, n) for n in ("obj_a", "obj_b")], ["x"], out,
               solve=lambda *a: None, export=lambda *a: [], calibrate=lambda f, i, lg: (None, "pca", "pca"),
               check=cancel_on_second)
    check("stopping ends the run at the next object, and the log says so",
          r2["ok"] == 0 and any("STOP" in ln for ln in r2["lines"]), r2["lines"])
    from helio_qt.publish_catalog import DESTINATIONS as _D
    pub = {f.key: f.name for fs in _D.values() for f in fs}
    quick = [(k, lab, pk) for _g, items in B.BATCH_EXPORTS for k, lab, _d, _w, pk in items]
    check("every quick-list tick makes one of Publish's current formats, never the classic "
          "contact sheet; Publication sheet is the new sheet",
          all(pk in pub or pk in ("raking", "hillshade") for _k, _l, pk in quick)
          and "sheet" not in [pk for _k, _l, pk in quick]
          and dict((k, pk) for k, _l, pk in quick)["pub_sheet"] == "pub_sheet",
          [q for q in quick if q[2] not in pub])
    check("…the Combined viewer tick is relight and 3D in one file",
          dict((k, (lab, pk)) for k, lab, pk in quick)["rti_3d"][1] == "rti_3d"
          and "relight and 3D" in dict((k, lab) for k, lab, _p in quick)["rti_3d"])
    seen_log, freed = [], []
    _free = B.free_memory
    B.free_memory = lambda: freed.append(1)
    rep_dir = tempfile.mkdtemp(prefix="helio_batch_rep_")

    def peek(*a):
        seen_log.extend(open(os.path.join(rep_dir, f)).read() for f in os.listdir(rep_dir)
                        if f.startswith("HELIO_batch_"))
        return []
    try:
        r3 = B.run([os.path.join(parent, n) for n in ("obj_a", "obj_b", "obj_c")], ["x"], rep_dir,
                   solve=lambda *a: object(), export=peek, log_dir=rep_dir,
                   calibrate=lambda f, i, lg: (None, "pca", "pca"))
    finally:
        B.free_memory = _free
    check("the report is there while the run goes on (a stopped run still leaves one), "
          "and each object's times are in it",
          seen_log and "Not finished yet" in seen_log[0] and "object 1 of 3" in seen_log[0]
          and any("solved in" in ln for ln in r3["lines"]) and r3["lines"][-1].startswith("Time"),
          seen_log[:1])
    check("memory is given back between objects and at the end", len(freed) == 3, freed)
    nan = np.full(3, np.nan, np.float32)
    part = np.array([[0, .5, .8], nan, [.5, 0, .8], [0, -.5, .8], [-.5, 0, .8], [.3, .3, .8]], np.float32)
    bare = tempfile.mkdtemp(prefix="helio_ball_")
    Lp, srcp, _k = B.calibration_for(bare, ["a"] * 6, detect=lambda p: part, require_ball=True)
    check("a ball with no highlight in some frames: those frames are left out and named, the rest solved",
          "5 of 6 lights" in srcp and "frame 2 " in srcp and np.isnan(Lp[1]).all(), srcp)
    few = part.copy(); few[2:5] = np.nan
    try:
        B.calibration_for(bare, ["a"] * 6, detect=lambda p: few, require_ball=True)
        msg = ""
    except B.NoBall as e:
        msg = str(e)
    check("…too few frames with a highlight: skipped, saying how many it had",
          "only 2 of 6" in msg, msg)
    print("\nShape views in grey, lit a little off overhead")
    from types import SimpleNamespace
    from helio_qt import publish as PB
    from helio.domain.registry import RELIEF_VIEWS, RENDER_ENGINES
    check("grey shape views on by default, light 315° at 60°",
          dlg.chk_grey.isChecked() and (dlg.light_az.value(), dlg.light_el.value()) == (315, 60))
    sh = dlg._batch_shared()
    check("…and each object is made with them", sh.get("relief_grey") == 1 and sh.get("views_light") == (315.0, 60.0), sh)
    dlg.chk_grey.setChecked(False)
    check("unticked: the shape views keep their colour", dlg._batch_shared().get("relief_grey") == 0)
    dlg.chk_grey.setChecked(True)
    check("every shape view is a view Helio has", set(RELIEF_VIEWS) <= set(RENDER_ENGINES),
          set(RELIEF_VIEWS) - set(RENDER_ENGINES))
    fake = SimpleNamespace(shared=dict(relief_grey=1, views_light=(315, 60)))
    check("Ridge and Groove and Exaggerated Shading are drawn grey; Standard PBR and Multi-Light Fusion in colour",
          PB._view_mode(fake, "Ridge and Groove Detector", "Combined Colour") == "Shading"
          and PB._view_mode(fake, "Exaggerated Shading", "Combined Colour") == "Shading"
          and PB._view_mode(fake, "Standard PBR", "Combined Colour") == "Combined Colour"
          and PB._view_mode(fake, "Multi-Light Fusion", "Combined Colour") == "Combined Colour")
    off = SimpleNamespace(shared=dict(relief_grey=0))
    check("…grey off: as the screen shows them, PCA still grey",
          PB._view_mode(off, "Exaggerated Shading", "Combined Colour") == "Combined Colour"
          and PB._view_mode(off, "PCA 1", "Combined Colour") == "Shading")
    st = PB._lit(fake, dict(lx=0.0, ly=0.0, lz=1.0))
    check("the views' light is a little off overhead, from the upper left",
          st["lx"] < 0 and st["ly"] < 0 and abs(st["lz"] - np.sin(np.radians(60))) < 1e-6, st)
    rk = PB._lit(fake, dict(hs_alt=30.0, hs_azi=90.0, lx=0.0, ly=0.0, lz=1.0))
    check("a raking (hillshade) view takes the direction but keeps its own low height",
          rk["hs_alt"] == 30.0 and abs(rk["hs_azi"] - 315) < 1e-6, rk)
    check("no light set: each view's own", PB._lit(off, dict(lz=1.0)) == dict(lz=1.0))
    dlg.close()
    w.close()
    app.processEvents()
    print("\n" + "=" * 60)
    print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
    print("=" * 60)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()
