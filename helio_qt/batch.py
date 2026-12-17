"""File › Batch Process Folders (the classic Overnight Batch).

Choose a parent folder whose subfolders are objects, how each is to be
calibrated and what to export; the run solves and exports each in turn in
the background, with a log.  helio.application.batch holds the scan, the
calibration chain and the loop; the exports are Publish's own.
"""
from __future__ import annotations

import dataclasses
import os

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QHBoxLayout, QListWidget, QListWidgetItem, QProgressBar,
                               QVBoxLayout, QWidget)

from helio_qt.controls import Section, VScroll
from helio_qt.widgets import button, label


# Publish formats a batch does not offer: they need a person (a chart to pick, a
# second view to set side by side) or are not about the object (the QGIS plugin).
BATCH_SKIP_FORMATS = ("qgis", "compare", "colour_validation")


class _Sig(QObject):
    progress = Signal(int, int, str)
    step = Signal(str, float)           # what the current object is at, and how far through it
    state = Signal(int, str, str)            # row in the run, working/done/skipped/failed…, note


# How each object's row reads, by what has happened to it.
STATE_MARKS = {"working": "▶ working", "done": "✓ done", "skipped": "– skipped, no ball read",
               "failed": "✗ problem", "already": "✓ done earlier", "stopped": "■ stopped",
               "ball": "● ball found", "noball": "○ no ball read"}


def source_for(result, images, name, *, shared=None, mm_per_px=None, estimated=False):
    """A Publish source for a solve made outside the project."""
    from helio.application import exports as X
    from helio.application.pipeline import store
    from helio.data_manager import DataManager
    from helio.domain.registry import default_engine_settings
    from helio_qt import publish
    D = DataManager()
    store(result, D)
    D.plate_paths = list(images)
    es = default_engine_settings()
    D.engine_settings = es
    return publish.Source(result=result, lights=result.light_matrix,
                          light_source="estimated" if estimated else "measured",
                          images=list(images), name=name, mm_per_px=float(mm_per_px or 0.0),
                          shared=dict(shared or X.shared_defaults()), data=D, view="Standard PBR",
                          view_settings=dict(es.get("Standard PBR", {})), engine_settings=es,
                          tone=result.settings.photo_tone)


def export_for(key: str, src, out_dir: str, name: str) -> list[str]:
    """One batch export: a Publish format, or the two batch-only sets."""
    from helio.application import batch as B
    from helio_qt import publish
    if key.startswith("pub:"):
        return publish.export_one(key[4:], src, out_dir)
    pk = B.batch_keys().get(key, key)
    if pk == "hillshade":
        return B.multi_hillshade(src.result.depth_vis_p, out_dir, publish.file_stem(name))
    if pk == "raking":
        from helio.application.render import composite, render
        D = src.data
        base = dict(src.engine_settings.get("Standard PBR", {}))

        def draw(lx, ly, lz):
            st = dict(base, lx=lx, ly=ly, lz=lz)
            img = render("Standard PBR", D, st, D.h, D.w, False)
            return composite("Standard PBR", img, D, st, D.h, D.w, False, view_mode="Combined Colour")
        return B.raking_set(draw, out_dir, publish.file_stem(name))
    return publish.export_one(pk, src, out_dir)


def _new_entries(out_dir: str, before: set) -> list[str]:
    return [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f not in before]


def _size(paths) -> int:
    total = 0
    for p in paths:
        if os.path.isdir(p):
            for root, _d, files in os.walk(p):
                total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
        elif os.path.exists(p):
            total += os.path.getsize(p)
    return total


def fitted_export(key: str, src, out_dir: str, name: str, limit: float,
                  tries: int = 8) -> tuple[list[str], str]:
    """*key*'s export, made again smaller (batch.smaller_model) until what is uploaded
    (its zip, else everything it wrote) is within *limit* bytes.  (files, what it ended at)."""
    import shutil
    from helio.application.batch import smaller_model
    src.shared = dict(src.shared)
    steps = []
    for _ in range(tries):
        before = set(os.listdir(out_dir))
        files = export_for(key, src, out_dir, name)
        new = _new_entries(out_dir, before)
        zips = [f for f in files if f.endswith(".zip")]
        size = _size(zips) if zips else _size(new)
        nxt = smaller_model(src.shared)
        if size <= limit or nxt is None:
            how = ("as set" if not steps else ", ".join(steps))
            return files, (f"Sketchfab package {size / 1e6:.0f} MB ({how})" if size <= limit else
                           f"Sketchfab package {size / 1e6:.0f} MB, still over {limit / 1e6:g} MB at "
                           f"the smallest ({how})")
        for p in new:                               # too big: made again smaller
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        src.shared.update(nxt[0])
        steps.append(nxt[1])
    return files, f"Sketchfab package {size / 1e6:.0f} MB after {tries} tries ({', '.join(steps)})"


class BatchDialog(QDialog):
    def __init__(self, win):
        from helio.application.batch import BATCH_EXPORTS
        super().__init__(win)
        self.win, self.project = win, win.project
        self.parent_dir = ""
        self.shared_lp = None
        self.out_root = None
        self.result = None
        self.stop = False
        self._title = "Batch process folders"
        self.setWindowTitle(self._title)
        self.setMinimumSize(640, 720)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 16)
        lay.setSpacing(8)
        lay.addWidget(label("Batch process folders", "title"))
        lay.addWidget(label("Add the objects' folders from anywhere: each is calibrated, solved and "
                            "exported in turn.", "secondary", wrap=True))
        self.setAcceptDrops(True)
        self._run_rows: list[int] = []
        self._t0 = None
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 6, 0)
        bl.setSpacing(12)

        sec = Section("Folders", "batch_folders", win.prefs)
        row = QHBoxLayout()
        b = button("Add folders…", "outline", "Add an object's folder (its photographs) or a folder "
                                              "of objects (one subfolder each). Add as many as "
                                              "you like, from any drive; or drag folders here "
                                              "from the Finder.")
        b.clicked.connect(self.add_folder)
        row.addWidget(b)
        self.btn_remove = button("Remove", "quiet", "Take the selected folders off the list.")
        self.btn_remove.clicked.connect(self.remove_selected)
        row.addWidget(self.btn_remove)
        b = button("Clear", "quiet", "Empty the list.")
        b.clicked.connect(self.clear_folders)
        row.addWidget(b)
        row.addStretch(1)
        b = button("Open list…", "quiet", "A batch list saved before: its folders and exports.")
        b.clicked.connect(self.open_list)
        row.addWidget(b)
        b = button("Save list…", "quiet", "Keep this list of folders and the exports ticked, to "
                                          "run again or carry on later.")
        b.clicked.connect(self.save_list)
        row.addWidget(b)
        sec.add_layout(row)
        self.folders = QListWidget()
        self.folders.setAccessibleName("Object folders")
        self.folders.setToolTip("Untick an object to leave it out of this run. Each row shows how "
                                "it went once the run starts.")
        self.folders.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.folders.setMinimumHeight(160)
        sec.add(self.folders)
        row = QHBoxLayout()
        self.folders_note = label("No folders yet: Add folders…, or drag them here.", "caption",
                                  wrap=True)
        row.addWidget(self.folders_note, 1)
        self.btn_check = button("Check the balls", "quiet", "Look for the chrome ball in each "
                                "ticked folder now, without solving, so a folder that would be "
                                "skipped shows before the run.")
        self.btn_check.clicked.connect(self.check_balls)
        row.addWidget(self.btn_check)
        sec.add_layout(row)
        bl.addWidget(sec)

        sec = Section("Calibration", "batch_cal", win.prefs)
        sec.add(label("A light file in an object's own folder is always used first.", "caption", wrap=True))
        P = win.prefs
        self.chk_auto = QCheckBox("Find the chrome ball in each folder")
        self.chk_auto.setChecked(True)
        sec.add(self.chk_auto)
        self.chk_skip = QCheckBox("Skip an object whose ball is not found")
        self.chk_skip.setToolTip("Rather than solve it without lights: it is left out and listed "
                                 "in the report at the end, to shoot again or give a light file.")
        self.chk_skip.setChecked(str(P.value("batch_skip_no_ball", "1")) == "1")
        self.chk_skip.toggled.connect(lambda on: P.setValue("batch_skip_no_ball", "1" if on else "0"))
        self.chk_auto.toggled.connect(self.chk_skip.setEnabled)
        under = QWidget()
        ul = QHBoxLayout(under)
        ul.setContentsMargins(22, 0, 0, 0)
        ul.addWidget(self.chk_skip)
        sec.add(under)
        cal = getattr(self.project, "calibration", None)
        self.chk_roi = QCheckBox("Look for the ball where it sits in this project")
        self.chk_roi.setEnabled(cal is not None and getattr(cal, "sphere", None) is not None)
        self.chk_roi.setToolTip("For captures made on the same stand: the ball is read in the same "
                                "place in every folder (RTIBuilder's way).")
        sec.add(self.chk_roi)
        self.chk_proj = QCheckBox("Otherwise use this project's light positions")
        self.chk_proj.setEnabled(self.project.lights is not None)
        sec.add(self.chk_proj)
        row = QHBoxLayout()
        b = button("Shared light file…", "quiet")
        b.clicked.connect(self.choose_lp)
        row.addWidget(b)
        self.lp_note = label("None: uncalibrated as a last resort.", "caption")
        row.addWidget(self.lp_note, 1)
        sec.add_layout(row)
        self.chk_scale = QCheckBox("Apply this project's scale (same camera set-up)")
        self.chk_scale.setEnabled(bool(self.project.scale_mm_per_px))
        sec.add(self.chk_scale)
        bl.addWidget(sec)

        sec = Section("Before solving", "batch_prep", win.prefs)
        self.chk_align = QCheckBox("Line up shifted frames")
        self.chk_align.setToolTip("Register frames that moved slightly between shots (a nudged "
                                  "camera or stand) to the median frame before each solve, as "
                                  "Process › Preparing the frames does.")
        self.chk_align.setChecked(str(P.value("batch_align", "1")) == "1")
        self.chk_align.toggled.connect(lambda on: P.setValue("batch_align", "1" if on else "0"))
        sec.add(self.chk_align)
        from helio.application import upright as _up
        self.chk_upright = QCheckBox("Turn pages and bindings the right way up, by their writing")
        if _up.available():
            self.chk_upright.setToolTip(
                "Before each solve, read which way the writing on the object stands and turn the "
                "object to read upright: a page or a lettered binding photographed sideways or "
                "upside down comes out the right way up in every export, its lights turned with "
                "it. Turned only when the reading is sure; an object with no writing, or writing "
                "too faint or unclear to read, is left as photographed. The report says what "
                "was done to each. Not for coins, seals or symbols.")
            self.chk_upright.setChecked(str(P.value("batch_upright", "0")) == "1")
        else:
            self.chk_upright.setEnabled(False)
            self.chk_upright.setToolTip("Needs the text reader Tesseract, which was not found. "
                                        "It comes with HELIO's installer; on a computer running "
                                        "HELIO from its source, install Tesseract (brew install "
                                        "tesseract).")
        self.chk_upright.toggled.connect(lambda on: P.setValue("batch_upright", "1" if on else "0"))
        sec.add(self.chk_upright)
        bl.addWidget(sec)

        from helio.application.auto_crop import DEFAULT_MARGIN_PCT
        sec = Section("Crop", "batch_crop", win.prefs)
        self.chk_crop = QCheckBox("Crop round each object, with an even margin")
        self.chk_crop.setToolTip("After solving, each object is cut to a box round it with the "
                                 "margin below on every side the photograph has room for. A ball "
                                 "or scale beyond the margin is left out; one inside it stays at "
                                 "the edge unless the box below is ticked. For objects on a dark "
                                 "surround. Inspect's Auto button does the same to one.")
        self.chk_crop.setChecked(str(P.value("batch_crop", "1")) == "1")
        self.chk_crop.toggled.connect(lambda on: P.setValue("batch_crop", "1" if on else "0"))
        sec.add(self.chk_crop)
        self.chk_crop_out = QCheckBox("Always leave the ball and scale out, even if a margin narrows")
        self.chk_crop_out.setToolTip("Off: the margin comes first, and a ball or scale close to the "
                                     "object stays at the edge of the picture. On: that side is "
                                     "pulled in past it, however narrow its margin becomes.")
        self.chk_crop_out.setChecked(str(P.value("batch_crop_strict", "0")) == "1")
        self.chk_crop_out.toggled.connect(lambda on: P.setValue("batch_crop_strict", "1" if on else "0"))
        sec.add(self.chk_crop_out)
        self.chk_grey = QCheckBox("Shape views in grey (Ridge and Groove, Exaggerated Shading, …)")
        self.chk_grey.setToolTip("The views that show only the surface's shape are drawn in grey, "
                                 "not tinted by the photograph's colour; colour views stay colour.")
        self.chk_grey.setChecked(str(P.value("batch_relief_grey", "1")) == "1")
        self.chk_grey.toggled.connect(lambda on: P.setValue("batch_relief_grey", "1" if on else "0"))
        sec.add(self.chk_grey)
        lrow = QHBoxLayout()
        lrow.addWidget(label("Views lit from (azimuth°, height°)", "secondary"))
        self.light_az, self.light_el = QDoubleSpinBox(), QDoubleSpinBox()
        for w, lo, hi, key, dflt in ((self.light_az, 0, 359, "batch_light_az", 315),
                                     (self.light_el, 10, 90, "batch_light_el", 60)):
            w.setRange(lo, hi)
            w.setDecimals(0)
            w.setValue(float(P.value(key, dflt)))
            w.valueChanged.connect(lambda v, k=key: P.setValue(k, v))
            lrow.addWidget(w)
        self.light_az.setToolTip("Where the light comes from for every view: 315 is upper left, "
                                 "a little off overhead, so shading reads. 90° height is straight down.")
        sec.add_layout(lrow)
        rrow = QHBoxLayout()
        rrow.addWidget(label("Relight (PTM, HSH): virtual dome", "secondary"))
        self.relight_dome = QComboBox()
        for key, text in (("auto", "Automatic: where the lights are too few"), ("always", "Always"),
                          ("never", "Never: the photographs alone")):
            self.relight_dome.addItem(text, key)
        self.relight_dome.setToolTip(
            "PTM wants about 12 photographs and HSH about 20, at more than one height. With "
            "fewer, or all at one height, Automatic fills the gaps with a virtual dome lit from "
            "the surface's shape, so every object gets a usable relight and the OpenLIME HSH "
            "export works from four photographs. The read-me and paradata say which was used.")
        self.relight_dome.setCurrentIndex(max(0, self.relight_dome.findData(
            str(P.value("batch_relight_dome", "auto")))))
        self.relight_dome.currentIndexChanged.connect(
            lambda _i: P.setValue("batch_relight_dome", self.relight_dome.currentData()))
        rrow.addWidget(self.relight_dome, 1)
        sec.add_layout(rrow)
        row = QHBoxLayout()
        row.addWidget(label("Margin round the object", "secondary"))
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0.0, 40.0)
        self.margin.setSingleStep(1.0)
        self.margin.setDecimals(0)
        self.margin.setSuffix(" %")
        self.margin.setAccessibleName("Margin round the object")
        self.margin.setToolTip("On each side, as a share of the object's shorter side. 10% leaves "
                               "a dark border about a tenth of the object's width all round.")
        self.margin.setValue(float(P.value("autocrop_margin", DEFAULT_MARGIN_PCT)))
        self.margin.valueChanged.connect(lambda v: P.setValue("autocrop_margin", float(v)))
        row.addWidget(self.margin)
        row.addStretch(1)
        sec.add_layout(row)
        bl.addWidget(sec)

        sec = Section("Exports", "batch_exports", win.prefs)
        b3d = button("3D models for Sketchfab only", "quiet",
                     "Tick the Sketchfab PBR package alone.")
        b3d.clicked.connect(self.sketchfab_only)
        sec.add(b3d)
        self.export_chk: dict[str, QCheckBox] = {}
        kept = str(P.value("batch_exports_ticked", "") or "")
        kept = set(kept.split(",")) if kept else None
        for group, items in BATCH_EXPORTS:
            sec.add(label(group, "section"))
            for key, text, default, what, _pk in items:
                c = QCheckBox(text)
                c.setChecked((key in kept or f"pub:{_pk}" in kept) if kept is not None else default)
                c.toggled.connect(lambda _on: P.setValue("batch_exports_ticked",
                                                         ",".join(self.chosen_exports()) or "-"))
                c.setToolTip(what)
                self.export_chk[key] = c
                sec.add(c)
        # every other Publish format, as Publish groups them
        from helio.application.batch import batch_keys
        from helio_qt.publish_catalog import DESTINATIONS, available
        have = set(batch_keys().values())
        more = Section("More formats, as in Publish", "batch_more_formats", win.prefs, open_=False,
                       tip="Any format Publish writes, made for every object. Those that need a "
                           "scale use this project's when Apply this project's scale is ticked.")
        for dest, fmts in DESTINATIONS.items():
            fmts = [f for f in fmts if available(f) and f.key not in have
                    and f.key not in BATCH_SKIP_FORMATS]
            if not fmts:
                continue
            more.add(label(dest, "section"))
            for f in fmts:
                key = "pub:" + f.key
                c = QCheckBox(f.name + ("  (needs a scale)" if f.needs == "scale" else ""))
                c.setToolTip(f.what)
                c.setChecked(kept is not None and key in kept)
                c.toggled.connect(lambda _on: P.setValue("batch_exports_ticked",
                                                         ",".join(self.chosen_exports()) or "-"))
                self.export_chk[key] = c
                more.add(c)
        sec.add(more)
        self.model_note = label("", "caption", wrap=True)
        sec.add(self.model_note)
        from helio.application.batch import TEXTURE_FILES
        sec.add(label("3D model size", "section"))
        row = QHBoxLayout()
        row.addWidget(label("Texture files", "secondary"))
        self.tex_files = QComboBox()
        self.tex_files.setAccessibleName("Texture files")
        self.tex_files.setToolTip("PNG keeps every map lossless and largest. JPEG colour maps "
                                  "keeps the normal map PNG. JPEG, every map makes the normal, "
                                  "occlusion and displacement maps JPEG too, and the model's own "
                                  "textures: a fraction of the size, for uploading.")
        for key, text, _vals in TEXTURE_FILES:
            self.tex_files.addItem(text, key)
        self.tex_files.setCurrentIndex(max(0, self.tex_files.findData(
            str(P.value("batch_tex_files", "publish")))))
        self.tex_files.currentIndexChanged.connect(
            lambda _i: (P.setValue("batch_tex_files", self.tex_files.currentData()), self._model_note()))
        row.addWidget(self.tex_files, 1)
        sec.add_layout(row)
        from helio.application.export_web import RTI_3D_SIZES
        row = QHBoxLayout()
        row.addWidget(label("Relight and 3D viewer", "secondary"))
        self.rti3d = QComboBox()
        self.rti3d.setAccessibleName("Relight and 3D viewer size")
        self.rti3d.setToolTip("How much detail the one-file Relight and 3D viewer carries: for "
                              "e-mail under 50 MB, or more of a large capture's detail for a "
                              "desktop browser.")
        self.rti3d.addItem("As set in Publish", "publish")
        for k, v in RTI_3D_SIZES.items():
            self.rti3d.addItem(v[0], k)
        self.rti3d.setCurrentIndex(max(0, self.rti3d.findData(str(P.value("batch_rti3d", "publish")))))
        self.rti3d.currentIndexChanged.connect(lambda _i: P.setValue("batch_rti3d", self.rti3d.currentData()))
        row.addWidget(self.rti3d, 1)
        sec.add_layout(row)
        row = QHBoxLayout()
        self.chk_fit = QCheckBox("Keep each Sketchfab package under")
        self.chk_fit.setToolTip("After each object's package is written it is measured; one over "
                                "the limit is made again smaller, losing least first: every map "
                                "as JPEG, then the textures halved (to 1K), then a coarser mesh. "
                                "The report says what each ended at. Off: every package as set, "
                                "whatever its size.")
        self.chk_fit.setChecked(str(P.value("batch_fit", "0")) == "1")
        self.chk_fit.toggled.connect(lambda on: P.setValue("batch_fit", "1" if on else "0"))
        row.addWidget(self.chk_fit)
        self.fit_mb = QDoubleSpinBox()
        self.fit_mb.setRange(10, 5000)
        self.fit_mb.setDecimals(0)
        self.fit_mb.setSingleStep(10)
        self.fit_mb.setSuffix(" MB")
        self.fit_mb.setAccessibleName("Largest package")
        self.fit_mb.setToolTip("The most each package may be: your Sketchfab plan's upload limit, "
                               "or less.")
        self.fit_mb.setValue(float(P.value("batch_fit_mb", 200)))
        self.fit_mb.valueChanged.connect(lambda v: P.setValue("batch_fit_mb", float(v)))
        self.chk_fit.toggled.connect(self.fit_mb.setEnabled)
        self.fit_mb.setEnabled(self.chk_fit.isChecked())
        row.addWidget(self.fit_mb)
        row.addStretch(1)
        sec.add_layout(row)
        self._model_note()
        bl.addWidget(sec)

        from helio.application.batch import OUTPUT_MODES
        sec = Section("Output", "batch_out", win.prefs)
        self.out_mode = QComboBox()
        self.out_mode.setAccessibleName("Where the exports go")
        for key, text, tip in OUTPUT_MODES:
            self.out_mode.addItem(text, key)
            self.out_mode.setItemData(self.out_mode.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        sec.add(self.out_mode)
        row = QHBoxLayout()
        self.btn_out = button("Choose the output folder…", "quiet")
        self.btn_out.clicked.connect(lambda: self.choose_out())
        row.addWidget(self.btn_out)
        self.out_note = label("", "caption", wrap=True)
        row.addWidget(self.out_note, 1)
        sec.add_layout(row)
        self.out_root = str(P.value("batch_out_root", "") or "") or None
        mode = str(P.value("batch_out_mode", "inside"))
        i = self.out_mode.findData(mode)
        self.out_mode.setCurrentIndex(max(0, i))
        self.out_mode.currentIndexChanged.connect(lambda _i: self._out_changed())
        self.chk_resume = QCheckBox("Skip objects already exported (to carry on a stopped run)")
        self.chk_resume.setToolTip("An object whose output folder holds a finished run of these "
                                   "same exports is passed over.")
        self.chk_resume.setChecked(str(P.value("batch_resume", "1")) == "1")
        self.chk_resume.toggled.connect(lambda on: P.setValue("batch_resume", "1" if on else "0"))
        sec.add(self.chk_resume)
        self.chk_open = QCheckBox("Open the output when the run finishes")
        self.chk_open.setChecked(str(P.value("batch_open_out", "1")) == "1")
        self.chk_open.toggled.connect(lambda on: P.setValue("batch_open_out", "1" if on else "0"))
        sec.add(self.chk_open)
        self._out_changed()
        bl.addWidget(sec)
        bl.addStretch(1)
        lay.addWidget(VScroll(body), 1)

        self.bar = QProgressBar()
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.status = label("", "caption", wrap=True)
        lay.addWidget(self.status)
        row = QHBoxLayout()
        close = button("Close", "quiet")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        row.addStretch(1)
        self.btn_stop = button("Stop after this object", "outline")
        self.btn_stop.setVisible(False)
        self.btn_stop.clicked.connect(self.request_stop)
        self.btn_run = button("Start", "primary")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.start)
        self.btn_log = button("Show the log", "outline")
        self.btn_log.setVisible(False)
        self.btn_log.clicked.connect(self.show_log)
        for w in (self.btn_stop, self.btn_run, self.btn_log):
            row.addWidget(w)
        lay.addLayout(row)
        self.sig = _Sig()
        self.sig.progress.connect(self._progress)
        self.sig.state.connect(self._state)
        self.sig.step.connect(self._step)
        from PySide6.QtCore import QTimer
        self._tick = QTimer(self)               # the clock moves even while one step is long
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._show_status)
        self._cur, self._n, self._name, self._what, self._frac = 0, 0, "", "", 0.0
        self.running = False
        self._update_note()

    def sketchfab_only(self):
        for k, c in self.export_chk.items():
            c.setChecked(k == "sketchfab")

    def _batch_shared(self) -> dict:
        """The 3D and export settings each object is made with: Publish's, with the
        batch's texture-file choice over them."""
        from helio.application.batch import TEXTURE_FILES
        sh = dict(self.win.shared)
        if hasattr(self, "tex_files"):
            sh.update(dict((k, v) for k, _t, v in TEXTURE_FILES).get(self.tex_files.currentData()) or {})
        if hasattr(self, "rti3d") and self.rti3d.currentData() != "publish":
            sh["rti3d_size"] = self.rti3d.currentData()
        if hasattr(self, "chk_grey"):
            sh["relief_grey"] = 1 if self.chk_grey.isChecked() else 0
            sh["views_light"] = (float(self.light_az.value()), float(self.light_el.value()))
        return sh

    def _model_note(self):
        sh = self._batch_shared()
        step = int(float(sh.get("export_step", 4) or 4))
        tex = str(sh.get("tex_size", "4096"))
        tex = {"mesh": "the mesh's own", "full": "full size", "8192": "8K", "4096": "4K",
               "2048": "2K"}.get(tex, tex)
        self.model_note.setText(
            f"3D models are made with the settings in Publish › 3D model: mesh 1 : {step}, height "
            f"exaggeration {float(sh.get('height', 90)):g}, edge trim {float(sh.get('edge_trim', 2)):g}%, "
            f"{tex} textures as "
            f"{'JPEG, every map' if sh.get('tex_jpeg_all') else 'JPEG' if sh.get('tex_jpeg') else 'PNG'}"
            f"{', a closed solid with a base' if sh.get('mesh_watertight') else ''}"
            f"{', colour on the model' if sh.get('mesh_vertex_colours') else ''}. Change them there "
            f"first; they are kept from one launch to the next.")

    def showEvent(self, e):
        super().showEvent(e)
        self._model_note()

    # ── choosing ──────────────────────────────────────────────────────
    def _listed(self) -> list[str]:
        return [self.folders.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.folders.count())]

    def add_paths(self, paths) -> int:
        """Add each path: an object's folder itself, or every object folder in it.
        Returns how many objects were added (one already listed is not added twice)."""
        from helio.application.batch import _captures, object_folders, scan
        have = {os.path.normpath(f) for f in self._listed()}
        added = 0
        for path in paths:
            if not path or not os.path.isdir(path):
                continue
            for folder, n in object_folders(path):
                if os.path.normpath(folder) in have:
                    continue
                have.add(os.path.normpath(folder))
                it = QListWidgetItem()
                it.setData(Qt.ItemDataRole.UserRole, folder)
                it.setData(Qt.ItemDataRole.UserRole + 1, n)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked)
                it.setToolTip(folder)
                self.folders.addItem(it)
                self._label_row(it, "")
                added += 1
            if not self.shared_lp and len(_captures(path)) < 3:
                lp = scan(path)[1]                # a folder of objects: its shared light file
                if lp:
                    self.set_lp(lp)
            self.parent_dir = path
            self.win.prefs.setValue("batch_last_dir", os.path.dirname(os.path.normpath(path)))
        self._update_note()
        return added

    def _label_row(self, it, state: str, note: str = ""):
        folder = it.data(Qt.ItemDataRole.UserRole)
        n = it.data(Qt.ItemDataRole.UserRole + 1)
        where = os.path.dirname(os.path.normpath(folder))
        home = os.path.expanduser("~")
        where = "~" + where[len(home):] if where.startswith(home) else where
        mark = STATE_MARKS.get(state, "")
        it.setText(f"{os.path.basename(os.path.normpath(folder))}   ·   {n} images   ·   {where}"
                   + (f"      {mark}" if mark else "") + (f"  ({note})" if note and state != "working"
                                                          else ""))

    def _update_note(self):
        n = self.folders.count()
        total = sum(int(self.folders.item(i).data(Qt.ItemDataRole.UserRole + 1) or 0) for i in range(n))
        places = {os.path.dirname(os.path.normpath(f)) for f in self._listed()}
        self.folders_note.setText(
            (f"{n} object{'s' if n != 1 else ''}, {total} images"
             + (f", from {len(places)} places" if len(places) > 1 else "") + ".") if n else
            "No folders yet: Add folders…, or drag them here. A folder of photographs is one "
            "object; a folder of such folders adds each.")
        self.btn_run.setEnabled(n > 0) if hasattr(self, "btn_run") else None
        self.btn_check.setEnabled(n > 0)

    def choose_parent(self, path: str | None = None):
        """A folder of objects (or one object's folder) added to the list."""
        self.add_folder(path)

    def add_folder(self, path: str | None = None):
        if not path:
            path = QFileDialog.getExistingDirectory(
                self, "An object's folder, or a folder of objects",
                str(self.win.prefs.value("batch_last_dir", "") or self.win.prefs.value("last_folder", "")))
        if not path:
            return
        n = self.add_paths([path])
        if not n:
            self.status.setText(f"Nothing new in {os.path.basename(path)}: no folder with 3 or more "
                                "photographs that is not already listed.")

    def remove_selected(self):
        for it in self.folders.selectedItems():
            self.folders.takeItem(self.folders.row(it))
        self._update_note()

    def clear_folders(self):
        self.folders.clear()
        self._update_note()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        n = self.add_paths([p for p in paths if os.path.isdir(p)])
        self.status.setText(f"{n} object{'s' if n != 1 else ''} added." if n else
                            "No folders with 3 or more photographs in what was dropped.")
        e.acceptProposedAction()

    def save_list(self, path: str | None = None):
        import json
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save the batch list", os.path.join(
                str(self.win.prefs.value("batch_last_dir", "") or ""), "Helio batch.heliobatch"),
                "Helio batch list (*.heliobatch)")
        if not path:
            return
        ticked = set(self.chosen_folders())
        data = {"folders": [{"path": f, "ticked": f in ticked} for f in self._listed()],
                "exports": self.chosen_exports(), "output": self.out_mode.currentData(),
                "output_folder": self.out_root or ""}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
        self.status.setText(f"List saved: {os.path.basename(path)}")

    def open_list(self, path: str | None = None):
        import json
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open a batch list",
                                                  str(self.win.prefs.value("batch_last_dir", "") or ""),
                                                  "Helio batch list (*.heliobatch);;All files (*)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            self.status.setText(f"Could not read the list: {e}")
            return
        self.folders.clear()
        missing = []
        for entry in data.get("folders", []):
            f = entry.get("path", "")
            if not os.path.isdir(f):
                missing.append(f)
                continue
            before = self.folders.count()
            self.add_paths([f])
            for i in range(before, self.folders.count()):
                if not entry.get("ticked", True):
                    self.folders.item(i).setCheckState(Qt.CheckState.Unchecked)
        if data.get("exports"):
            for k, c in self.export_chk.items():
                c.setChecked(k in data["exports"])
        i = self.out_mode.findData(data.get("output", ""))
        if i >= 0:
            self.out_mode.setCurrentIndex(i)
        if data.get("output_folder"):
            self.out_root = data["output_folder"]
        self._out_changed()
        self.status.setText(f"List opened: {self.folders.count()} objects"
                            + (f"; {len(missing)} folders not found (a drive not plugged in?): "
                               + ", ".join(os.path.basename(m) for m in missing[:4]) if missing else "")
                            + ".")

    def set_lp(self, path):
        self.shared_lp = path
        self.lp_note.setText(os.path.basename(path) if path else "None: uncalibrated as a last resort.")

    def choose_lp(self):
        p, _ = QFileDialog.getOpenFileName(self, "Shared light-position file", self.parent_dir,
                                           "Light files (*.lp *.dome *.txt);;All files (*)")
        if p:
            self.set_lp(p)

    def choose_out(self, path: str | None = None):
        """The folder the "In one folder" choices write into (choosing one picks that way)."""
        if not path:
            path = QFileDialog.getExistingDirectory(self, "Output folder", self.out_root or "")
        if path:
            self.out_root = path
            self.win.prefs.setValue("batch_out_root", path)
            if self.out_mode.currentData() not in ("one", "mirror"):
                self.out_mode.setCurrentIndex(self.out_mode.findData("one"))
            self._out_changed()

    def _out_changed(self):
        mode = self.out_mode.currentData()
        self.win.prefs.setValue("batch_out_mode", mode)
        one = mode in ("one", "mirror")
        self.btn_out.setVisible(one)
        tip = self.out_mode.itemData(self.out_mode.currentIndex(), Qt.ItemDataRole.ToolTipRole)
        if one:
            self.out_note.setText(self.out_root or "Choose the folder.")
        else:
            self.out_note.setText(tip)
        self.out_note.setToolTip(tip)

    def out_for(self):
        """(folder, name) → that object's output folder, as the Output choice says."""
        from helio.application.batch import common_parent, output_dir
        mode, root = self.out_mode.currentData(), self.out_root
        common = common_parent(self.chosen_folders())
        return lambda folder, name: output_dir(mode, folder, name, root, common)

    def chosen_folders(self) -> list[str]:
        return [self.folders.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.folders.count())
                if self.folders.item(i).checkState() == Qt.CheckState.Checked]

    def chosen_exports(self) -> list[str]:
        return [k for k, c in self.export_chk.items() if c.isChecked()]

    # ── running ───────────────────────────────────────────────────────
    def start(self):
        from helio.application import batch as B
        from helio.application import pipeline
        from helio.application.jobs import Cancelled
        folders, keys = self.chosen_folders(), self.chosen_exports()
        if not folders:
            self.status.setText("Tick at least one folder.")
            return
        if not keys:
            self.status.setText("Tick at least one export.")
            return
        if self.out_mode.currentData() in ("one", "mirror") and not self.out_root:
            self.choose_out()
            if not self.out_root:
                self.status.setText("Choose the output folder first.")
                return
        p = self.project
        cal = getattr(p, "calibration", None)
        roi = None
        if self.chk_roi.isChecked() and cal is not None and getattr(cal, "sphere", None) is not None:
            s = cal.sphere
            roi = (int(round(s.cx)), int(round(s.cy)), int(round(s.r)))
        proj_L = p.solve_lights() if (self.chk_proj.isChecked() and p.lights is not None) else None
        auto, shared_lp = self.chk_auto.isChecked(), self.shared_lp
        need_ball = auto and self.chk_skip.isChecked()
        do_crop, margin = self.chk_crop.isChecked(), float(self.margin.value())
        crop_strict = self.chk_crop_out.isChecked()
        align = self.chk_align.isChecked()
        do_upright = self.chk_upright.isEnabled() and self.chk_upright.isChecked()
        self.win.keep_shared()
        from dataclasses import replace as _replace
        settings = _replace(p.settings, relight_dome=self.relight_dome.currentData() or "auto")
        shared = self._batch_shared()
        fit = self.fit_mb.value() * 1e6 if self.chk_fit.isChecked() else None
        mm = p.photo_scale() if self.chk_scale.isChecked() else None
        mode = self.out_mode.currentData()
        out_root = self.out_root if mode in ("one", "mirror") else None
        out_for, names = self.out_for(), B.unique_names(folders)
        skip_done = self.chk_resume.isChecked()
        self.stop = False
        rows = [i for i in range(self.folders.count())
                if self.folders.item(i).checkState() == Qt.CheckState.Checked]
        self._run_rows = rows
        for i in rows:
            self._label_row(self.folders.item(i), "")
        self._t0, self._done_n = __import__("time").time(), 0

        step = self.sig.step.emit
        shown = {k: c.text().split("  ")[0] for k, c in self.export_chk.items()}

        def export_name(key):
            return shown.get(key, key)

        def calibrate(folder, imgs, log):
            step("finding the chrome ball" if auto else "reading the lights", 0.02)
            return B.calibration_for(folder, imgs, roi=roi, auto_sphere=auto,
                                     sphere_L=None if need_ball else proj_L,
                                     shared_lp=None if need_ball else shared_lp, log=log,
                                     require_ball=need_ball)

        def after_solve(solved, log):
            r, imgs, est = solved
            step("cropping round the object", 0.62)
            if not do_crop:
                return solved
            from helio.application.auto_crop import object_box
            pic = r.albedo_rgb_full if r.albedo_rgb_full is not None else r.albedo_grey_full
            found = object_box(pic, margin, always_leave_out=crop_strict)
            if found is None:
                log.append("crop — no object stood out from the surround; the whole frame kept")
                return solved
            x1, y1, x2, y2 = found["box"]
            r = pipeline.crop_result(r, found["box"])
            n, kin = found["left_out"], found.get("kept_in", 0)
            log.append(f"cropped to {x2 - x1} × {y2 - y1} px round the object, {margin:g}% margin"
                       + (f", {n} other thing{'s' if n > 1 else ''} (ball, scale) left out" if n else "")
                       + (f"; {kin} close to the object kept at the edge rather than narrow the margin"
                          if kin else ""))
            return (r, imgs, est)

        def solve(folder, imgs, L, kind):
            eng = settings.resolved_normal_engine()
            if kind == "pca":
                eng = "Uncalibrated PCA"
            elif kind in ("sphere", "vdc") or eng == "Uncalibrated PCA":
                eng = "Linear Least Squares"
            st = dataclasses.replace(settings, normal_engine=eng, auto_align=align)
            req = pipeline.SolveRequest(paths=imgs, lights=L, settings=st, mm_per_px=mm,
                                        depth_clip_pct=float(shared.get("depth_clip_pct", 0.5)))
            step("reading the photographs", 0.05)

            def said(stage, frac, detail=None):           # the solve is 5 to 60% of each object
                text = detail or stage
                if text:
                    step(text[0].lower() + text[1:], 0.05 + 0.55 * float(frac or 0.0))
            return (pipeline.solve(req, progress=said, check=check), imgs, L is None)

        def export(key, solved, out_dir, name):
            r, imgs, est = solved
            k = keys.index(key) if key in keys else 0
            step(f"writing {export_name(key)} ({k + 1} of {len(keys)})", 0.65 + 0.35 * k / max(1, len(keys)))
            src = source_for(r, imgs, name, shared=shared, mm_per_px=mm, estimated=est)
            if fit and key == "sketchfab":
                files, note = fitted_export(key, src, out_dir, name, fit)
                export.notes.setdefault(name, []).append(note)
                return files
            return export_for(key, src, out_dir, name)
        export.notes = {}

        def check():
            if self.stop:
                raise Cancelled()

        def upright(imgs):
            from helio.application.upright import upright_for
            step("reading which way up the writing stands", 0.04)
            return upright_for(imgs)

        def work():
            return B.run(folders, keys, out_root, solve=solve, export=export, calibrate=calibrate,
                         progress=lambda i, n, name: self.sig.progress.emit(i, n, name), check=check,
                         after_solve=after_solve, settings_lines=settings_lines, out_for=out_for,
                         names=names, log_dir=out_root, skip_done=skip_done,
                         status=lambda i, st, note: self.sig.state.emit(i, st, note),
                         upright=upright if do_upright else None)

        settings_lines = [
            "Calibration: " + ("the chrome ball in each folder" if auto else "as set")
            + ("; an object without one is skipped" if need_ball else ""),
            f"Crop: round each object, {margin:g}% margin" if do_crop else "Crop: none (whole frame)",
            "Line up shifted frames: " + ("on" if align else "off"),
            "Turn pages and bindings the right way up: " + ("on" if do_upright else "off"),
            "Output: " + self.out_mode.currentText() + (f" ({out_root})" if out_root else "")]
        if fit:
            settings_lines.append(f"Sketchfab packages kept under {fit / 1e6:g} MB")
        if "sketchfab" in keys or "glb" in keys:
            settings_lines.append("3D model: " + self.model_note.text().split(": ", 1)[-1]
                                  .split(" Change them")[0])

        self.bar.setRange(0, len(folders) * 100)
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self._cur, self._n, self._name, self._what, self._frac = 0, len(folders), "", "starting", 0.0
        self.running = True
        self._tick.start()
        self.btn_run.setEnabled(False)
        self.btn_stop.setVisible(True)
        self.btn_log.setVisible(False)
        self._name = os.path.basename(os.path.normpath(folders[0])) if folders else ""
        self._show_status()
        self.win.run_background(work, self._done)

    def request_stop(self):
        self.stop = True
        self._show_status()

    def reject(self):
        """Closing the window while a batch runs only hides it: the batch goes on, and
        Batch Process Folders brings this window back."""
        if self.running:
            self.hide()
            self.win.flash("The batch carries on. Publish › Batch Process Folders shows its progress.")
            return
        super().reject()

    def _progress(self, i, n, name):
        self._cur, self._n = i, n
        if name:
            self._name, self._what, self._frac = name, "starting", 0.0
        self._show_status()

    def _step(self, what, frac):
        self._what, self._frac = what, max(0.0, min(1.0, frac))
        self._show_status()

    def _show_status(self):
        """Which object, what it is doing, how long so far and how long to go:
        redrawn every second so a long step still shows the batch is alive."""
        import time
        if not self.running or not self._n:
            return
        whole = min(1.0, (self._cur + self._frac) / self._n)
        self.bar.setValue(int(round(whole * self._n * 100)))
        spent = time.time() - (self._t0 or time.time())

        def clock(sec):
            sec = int(sec)
            return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"
        left = ""
        if whole >= 0.03 and spent > 20:                 # too early, and any guess is wild
            rest = spent / whole * (1 - whole) / 60.0
            left = (f"  ·  about {rest:.0f} min left" if rest >= 1.5 else "  ·  about a minute left"
                    if rest >= 0.5 else "  ·  nearly done")
        stop = "  ·  stopping after this step" if self.stop else ""
        self.status.setText(f"Object {self._cur + 1} of {self._n}: {self._name} — {self._what}"
                            f"\n{whole * 100:.0f}% done  ·  {clock(spent)} so far{left}{stop}")
        self.setWindowTitle(f"Batch — {whole * 100:.0f}%, object {self._cur + 1} of {self._n}")

    def _state(self, i, state, note):
        if 0 <= i < len(self._run_rows):
            it = self.folders.item(self._run_rows[i])
            if it is not None:
                self._label_row(it, state, note)
                if state == "working":
                    self.folders.scrollToItem(it)
        if state in ("done", "failed", "skipped"):
            self._done_n = getattr(self, "_done_n", 0) + 1

    def check_balls(self):
        """The chrome ball looked for in each ticked folder, without solving."""
        from helio.application import batch as B
        rows = [i for i in range(self.folders.count())
                if self.folders.item(i).checkState() == Qt.CheckState.Checked]
        folders = [self.folders.item(i).data(Qt.ItemDataRole.UserRole) for i in rows]
        if not folders:
            return
        self._run_rows = rows
        self.btn_check.setEnabled(False)
        self.status.setText(f"Looking for the ball in {len(folders)} folders…")

        def work():
            found = 0
            for i, f in enumerate(folders):
                if self.stop:
                    break
                self.sig.state.emit(i, "working", "")
                imgs = B._captures(f)
                try:
                    L, source, _kind = B.calibration_for(f, imgs, auto_sphere=True, require_ball=True)
                    ok = L is not None
                except B.NoBall:
                    ok, source = False, ""
                found += ok
                self.sig.state.emit(i, "ball" if ok else "noball",
                                    source if ok and "light file" in source else "")
            return found, len(folders)

        def done(res, err):
            self.btn_check.setEnabled(True)
            if err:
                self.status.setText(err.split(": ", 1)[-1])
                return
            found, n = res
            self.status.setText(f"Ball read in {found} of {n} folders."
                                + (" Those without one would be skipped." if found < n else ""))
        self.win.run_background(work, done)

    def _done(self, res, err):
        self.running = False
        self._tick.stop()
        self.setWindowTitle(self._title)
        self.btn_run.setEnabled(True)
        self.btn_stop.setVisible(False)
        if err:
            self.status.setText(err.split(": ", 1)[-1])
            return
        self.result = res
        self.bar.setValue(res["total"])
        self.btn_log.setVisible(bool(res["log"]))
        bad = len(res["errors"]) + sum(1 for o in res["objects"].values() if o["failed"])
        skipped = res.get("skipped") or []
        self.status.setText(f"Done: {res['ok']} of {res['total']} objects processed"
                            + (f"; {len(skipped)} skipped, no ball read: "
                               + ", ".join(t.split(':')[0] for t in skipped[:6])
                               + ("…" if len(skipped) > 6 else "") if skipped else "")
                            + (f"; {bad} with problems" if bad else "")
                            + (". The report lists each." if (bad or skipped) else "."))
        self.win.flash(f"Batch finished: {res['ok']}/{res['total']}.")
        if self.chk_open.isChecked() and res["objects"]:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            outs = [o["out"] for o in res["objects"].values()]
            where = self.out_root if self.out_mode.currentData() in ("one", "mirror") and self.out_root \
                else (outs[0] if len(outs) == 1 else os.path.dirname(outs[0]))
            QDesktopServices.openUrl(QUrl.fromLocalFile(where))

    def show_log(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        if self.result and self.result["log"]:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.result["log"]))
