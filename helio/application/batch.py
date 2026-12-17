"""Batch processing, GUI-free (the classic Overnight Batch).

A parent folder holds one subfolder per object.  Each is calibrated by the
classic priority chain, solved, and given the chosen exports in its own
output folder; a log records what happened to each.  Both apps call
scan() and calibration_for(); the new interface also runs the loop here.

Changed from HELIO 2: a light file in an object's folder that could not be
read used to leave the previous object's lights in place, so the object was
solved with another object's calibration and the log said ".lp file"; now
an unreadable file is logged and the chain moves on.  Only files that look
like light files count (.lp, .dome, or a .txt named for lights), not every
.txt (notes, checksums).
"""
from __future__ import annotations

import math
import os
import time
from typing import Callable

import numpy as np

LIGHT_EXTS = (".lp", ".dome")


class NoBall(Exception):
    """The chrome ball was not found and the run was asked to skip such objects."""


def _captures(folder: str) -> list[str]:
    from helio.io.capture import captures_in
    return captures_in([folder])


def _light_files(folder: str) -> list[str]:
    out = []
    for f in sorted(os.listdir(folder)):
        lo = f.lower()
        if lo.endswith(LIGHT_EXTS) or (lo.endswith(".txt") and "light" in lo):
            out.append(os.path.join(folder, f))
    return out


def scan(parent: str) -> tuple[list[tuple[str, int]], str | None]:
    """The subfolders of *parent* with at least 3 captures, with their
    counts, and a shared light file found in *parent* (one named for
    lights first), as the classic Scan Directory."""
    folders = []
    for d in sorted(os.listdir(parent)):
        p = os.path.join(parent, d)
        if os.path.isdir(p):
            n = len(_captures(p))
            if n >= 3:
                folders.append((p, n))
    files = [f for f in sorted(os.listdir(parent)) if os.path.isfile(os.path.join(parent, f))]
    lp = [f for f in files if f.lower().endswith(LIGHT_EXTS + (".txt",)) and "light" in f.lower()]
    lp = lp or [f for f in files if f.lower().endswith(LIGHT_EXTS)]
    return folders, (os.path.join(parent, lp[0]) if lp else None)


def read_lights(path: str, images=None, log: list | None = None):
    """The light directions in a file (+Y up), or None if it cannot be read.

    With *images*, put in their order: by name when the file names them,
    else in natural (shot) order (helio.io.lp.pair_lights); a warning about
    the pairing goes to *log*."""
    from helio.io.lp import pair_lights, read_lp_named
    try:
        names, L = read_lp_named(path)
        L = np.asarray(L, np.float32)
    except (OSError, ValueError):
        return None
    if L.ndim != 2 or len(L) < 3:
        return None
    if images:
        L, _how, warn = pair_lights(names, L, images)
        if warn and log is not None:
            log.append(f"         {os.path.basename(path)}: {warn}")
    return L


def object_folders(path: str) -> list[tuple[str, int]]:
    """The object folders in *path*: *path* itself when it holds 3 or more captures (one
    object chosen directly), else its subfolders that do (a parent of several)."""
    n = len(_captures(path))
    if n >= 3:
        return [(path, n)]
    return scan(path)[0]


def unique_names(folders: list[str]) -> dict[str, str]:
    """A name for each folder's outputs: its own name, with its parent's put in front
    where two folders from different places share one (two "Front cover" folders)."""
    base = {f: os.path.basename(os.path.normpath(f)) for f in folders}
    out = {}
    for f in folders:
        b = base[f]
        if sum(1 for g in folders if base[g] == b) > 1:
            parent = os.path.basename(os.path.dirname(os.path.normpath(f)))
            b = f"{parent} - {b}" if parent else b
        k, i = b, 2
        while k in out.values():
            k, i = f"{b} ({i})", i + 1
        out[f] = k
    return out


# Where each object's exports go (Batch › Output).
OUTPUT_MODES = (
    ("inside", "Inside each object's folder", "A folder named object_HELIO_exports inside each "
               "object's own folder, with its photographs."),
    ("beside", "Next to each object's folder", "A folder named object_HELIO_exports beside each "
               "object's own folder, wherever that is."),
    ("one", "In one folder, a subfolder per object", "Everything in the folder you choose: one "
            "subfolder for each object."),
    ("mirror", "In one folder, arranged as the sources are", "The folder you choose holds the "
               "objects' folders arranged as they are on disk (below the folder they all share), "
               "so objects from several drives or projects stay apart."),
)


def output_dir(mode: str, folder: str, name: str, root: str | None, common: str | None = None) -> str:
    """The folder one object's exports go into, for the OUTPUT_MODES *mode*."""
    if mode == "inside":
        return os.path.join(folder, f"{name}_HELIO_exports")
    if mode in ("one", "mirror") and root:
        if mode == "mirror" and common:
            rel = os.path.relpath(os.path.normpath(folder), common)
            if not rel.startswith(".."):
                return os.path.join(root, rel if rel != "." else name)
        return os.path.join(root, name)
    return os.path.join(os.path.dirname(os.path.normpath(folder)), f"{name}_HELIO_exports")


def common_parent(folders: list[str]) -> str | None:
    try:
        c = os.path.commonpath([os.path.dirname(os.path.normpath(f)) for f in folders])
    except ValueError:                       # different drives (Windows)
        return None
    return c if c not in ("", os.sep) else None


DONE_MARK = "helio_batch_done.json"


def already_done(out_dir: str, keys: list[str]) -> bool:
    """True when a finished run left *out_dir* with every one of *keys* (to resume a stopped run)."""
    import json
    try:
        with open(os.path.join(out_dir, DONE_MARK), encoding="utf-8") as fh:
            done = json.load(fh)
    except (OSError, ValueError):
        return False
    return set(keys) <= set(done.get("exports", ()))


def mark_done(out_dir: str, keys: list[str], source: str, files: list[str]) -> None:
    import json
    try:
        with open(os.path.join(out_dir, DONE_MARK), "w", encoding="utf-8") as fh:
            json.dump({"exports": list(keys), "calibration": source, "files": len(files),
                       "when": time.strftime("%Y-%m-%d %H:%M")}, fh, indent=1)
    except OSError:
        pass


MIN_BALL_FRAMES = 4      # the fewest photographs with a highlight on the ball a batch object is solved from


def calibration_for(folder: str, images: list[str], *, roi=None, auto_sphere: bool = True,
                    sphere_L=None, vdc_L=None, shared_lp: str | None = None,
                    detect: Callable | None = None, log: list | None = None,
                    require_ball: bool = False):
    """(lights or None, how they were found, kind) for one object folder.

    The classic chain: a light file in the folder; the chrome ball in the
    drawn region (else the shared sphere lights, else uncalibrated); the
    ball found automatically; the shared sphere lights; the dome
    calibrator's; the shared light file; uncalibrated PCA (lights None).
    *kind* is file, sphere, vdc or pca: the classic switched the normal
    solver to least squares for sphere and dome lights, and to
    Uncalibrated PCA without lights."""
    if detect is None:
        from helio.core.processing import auto_detect_sphere

        def detect(paths):
            return auto_detect_sphere(paths, roi, allow_missing=True)
    for lp in _light_files(folder):
        L = read_lights(lp, images, log)
        if L is not None:
            return L, f"light file: {os.path.basename(lp)}", "file"
        if log is not None:
            log.append(f"         {os.path.basename(lp)} could not be read; not used")

    def fallback_chain(prefix=""):
        if sphere_L is not None:
            return np.asarray(sphere_L, np.float32), prefix + "shared sphere lights", "sphere"
        if vdc_L is not None:
            return (np.asarray(vdc_L, np.float32),
                    prefix + f"dome calibrator ({len(vdc_L)} lights)", "vdc")
        if shared_lp and os.path.exists(shared_lp):
            L = read_lights(shared_lp, images, log)
            if L is not None:
                return L, prefix + f"shared light file: {os.path.basename(shared_lp)}", "file"
        return None, prefix + "Uncalibrated PCA (no calibration found)", "pca"

    if roi is not None:
        L = detect(images)
        if L is not None and len(L) >= 3:
            return np.asarray(L, np.float32), f"the ball in the drawn region ({len(L)} lights)", "sphere"
        if sphere_L is not None:
            return (np.asarray(sphere_L, np.float32),
                    "the drawn region failed: shared sphere lights", "sphere")
        return None, "the drawn region failed: Uncalibrated PCA", "pca"
    if auto_sphere:
        L = detect(images)
        try:
            from helio.core.sphere_search import LAST_NOTES
            if L is not None and LAST_NOTES and log is not None:
                log += [f"         {t}" for t in LAST_NOTES]
        except ImportError:
            pass
        if L is not None and len(L) >= 3:
            L = np.asarray(L, np.float32)
            have = np.isfinite(L).all(axis=1)
            if have.all():
                return L, f"chrome ball found ({len(L)} lights)", "sphere"
            missing = [str(i + 1) for i in np.flatnonzero(~have)]
            if have.sum() >= max(MIN_BALL_FRAMES, (len(L) + 1) // 2):
                # Frames whose light the ball does not show are left out (run drops
                # the NaN rows with their photographs); the rest are solved.
                return L, (f"chrome ball found ({int(have.sum())} of {len(L)} lights; frame"
                           f"{'s' if len(missing) > 1 else ''} {', '.join(missing)} "
                           f"showed no highlight on the ball and {'were' if len(missing) > 1 else 'was'} "
                           f"left out)"), "sphere"
            if require_ball:
                raise NoBall(f"the chrome ball shows a highlight in only {int(have.sum())} of "
                             f"{len(L)} photographs (at least {max(MIN_BALL_FRAMES, (len(L) + 1) // 2)} "
                             f"needed)")
            L = None
        if require_ball:
            raise NoBall("no chrome ball could be read: none found, or its highlight is "
                         "missing or out of place in some photographs (frames that moved, "
                         "or extra shots in the folder)")
        return fallback_chain("no ball found: ")
    return fallback_chain()


# The batch's quick list: (key, words, ticked to start, what it makes, Publish's format).
# Each is one of Publish's own current formats, named as Publish names it (the keys
# are kept from earlier versions so remembered ticks still apply).  Every other
# Publish format is under More formats.
BATCH_EXPORTS = (
    ("Viewers and 3D", (
        ("rti_3d", "Combined viewer: relight and 3D in one file", True, "One HTML file with two "
         "tabs: relight the object, and turn its 3D model. Opens offline in any browser; its size "
         "is chosen below", "rti_3d"),
        ("rti_combined", "Combined RTI viewer (relight only)", False, "One HTML file: relight, "
         "specular, normals and the PCA layers, small enough to e-mail", "rti_combined"),
        ("hf_viewer", "3D viewer: fine detail", False, "A web 3D viewer built from the normals' "
         "fine detail, for engraving and tool marks", "hf_viewer"),
        ("openlime_hsh", "HSH RTI for RelightLab and OpenLIME", False,
         "Colour HSH relighting, 27 coefficients, as RelightLab writes it, tiled for OpenLIME, "
         "with a viewer that opens with a double-click. With the virtual dome on Automatic, made "
         "for each object with four or more photographs (the gaps filled from the surface's "
         "shape); on Never, nine. One with too few is noted in the report and not made",
         "openlime_hsh"),
        ("web3d", "GLB web viewer", False, "An orbiting HTML viewer with its GLB", "glb"),
        ("sketchfab", "Sketchfab PBR package", False, "GLB with base colour, normal, roughness, "
         "specular, occlusion and displacement maps, zipped for upload, made with the 3D model "
         "settings below", "sketchfab"),
        ("glb", "GLB model", True, "The textured 3D model alone", "glb_mesh"),
        ("pbr_suite", "16-bit PBR suite", False, "Albedo, normal, roughness and displacement",
         "pbr"))),
    ("Images", (
        ("snapshot_all", "Every view at once", True, "Every view as an image", "all_views"),
        ("heatmap", "Elevation heatmap", True, "Depth in colour, with its key", "heatmap"),
        ("combined", "Normal map set", False, "The normal map in its usual conventions", "normal_map"),
        ("spec_diff", "Specular and diffuse", False, "The shine and the colour separated", "sds"),
        ("sfs", "Raking set", False, "Eight raking renders at 30°", "raking"),
        ("freq_maps", "Frequency maps (32-bit)", False, "High and low frequency TIFFs", "freq_maps"),
        ("pca", "Material PCA", False, "Three-channel PCA TIFF", "pca"),
        ("ptm", "PTM coefficients", False, "Six coefficients per pixel", "ptm"))),
    ("Reports and archive", (
        ("pub_sheet", "Publication sheet", False, "The object, its views, scale and lighting on "
         "one sheet (PDF), as Publish makes it", "pub_sheet"),
        ("archive_zip", "Heritage archive", False, "A self-contained scholarly package", "heritage"))),
    ("GIS and depth", (
        ("gis_dem", "GIS DEM package", True, "Both integrators' depths, the colour and a READ ME",
         "geotiff"),
        ("gis_hillshade", "Multi-direction hillshade", False, "Eight azimuths averaged", "hillshade"),
        ("gis_analysis", "Terrain analysis maps", False, "Openness, relief, curvature, sky-view",
         "gis_maps"))),
)


# Texture files for the batch's 3D models: (key, words, shared settings).
TEXTURE_FILES = (
    ("publish", "As set in Publish › 3D model", None),
    ("png", "PNG, lossless", {"tex_jpeg": 0, "tex_jpeg_all": 0}),
    ("jpeg", "JPEG colour maps (the normal map PNG)", {"tex_jpeg": 1, "tex_jpeg_all": 0}),
    ("jpeg_all", "JPEG, every map (smallest)", {"tex_jpeg": 1, "tex_jpeg_all": 1}),
)

_TEX_DOWN = {"full": "8192", "8192": "4096", "4096": "2048", "2048": "1024"}


def smaller_model(shared: dict) -> tuple[dict, str] | None:
    """The next step down in size for a 3D model, the one that costs least detail
    first: every map as JPEG, then the textures halved (to 1K at least), then the
    mesh coarser (to 1 : 32).  (changes, words) or None when nothing is left."""
    if not shared.get("tex_jpeg_all"):
        return {"tex_jpeg": 1, "tex_jpeg_all": 1}, "every map as JPEG"
    t = str(shared.get("tex_size", "4096"))
    if t in _TEX_DOWN:
        return {"tex_size": _TEX_DOWN[t]}, f"textures {_TEX_DOWN[t][:-3] if _TEX_DOWN[t] != '1024' else '1'}K"
    step = int(float(shared.get("export_step", 4) or 4))
    if step < 32:
        return {"export_step": min(32, step * 2)}, f"mesh 1 : {min(32, step * 2)}"
    return None


def free_memory() -> None:
    """Give back what the last object held before the next is read: Python's own
    cycles first, then the C allocator's free pages to the system (macOS keeps them
    otherwise, and a second 150-megapixel object would stack on the first)."""
    import gc
    gc.collect()
    try:
        import ctypes
        import sys
        if sys.platform == "darwin":
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.malloc_zone_pressure_relief(None, 0)
        elif sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def batch_keys() -> dict[str, str]:
    return {k: pk for _g, items in BATCH_EXPORTS for k, _l, _d, _w, pk in items}


def raking_set(draw: Callable, out_dir: str, name: str, *, elevation: float = 30.0) -> list[str]:
    """The classic Shade-from-Shade set: the view relit from eight compass
    directions at *elevation*.  *draw(lx, ly, lz)* renders with the light
    in the screen frame (+Y down); azimuth 0° is the top of the image,
    clockwise, as everywhere else in HELIO (HELIO 2 started at the right
    and went anticlockwise on screen)."""
    import cv2
    files = []
    e = math.radians(elevation)
    for az in range(0, 360, 45):
        a = math.radians(az)
        lx, ly_up, lz = math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), max(0.05, math.sin(e))
        img = draw(lx, -ly_up, lz)
        p = os.path.join(out_dir, f"{name}_SfS_{az:03d}deg.jpg")
        cv2.imwrite(p, cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        files.append(p)
    return files


def multi_hillshade(depth, out_dir: str, name: str) -> list[str]:
    """Hillshades from eight azimuths (export_images.hillshade) averaged:
    marks show whatever their direction."""
    import cv2
    from helio.application.export_images import hillshade
    hs = np.mean([hillshade(depth, az) for az in range(0, 360, 45)], axis=0)
    p = os.path.join(out_dir, f"{name}_Hillshade_MultiDir.tif")
    cv2.imwrite(p, (cv2.normalize(hs, None, 0, 1, cv2.NORM_MINMAX) * 255).astype(np.uint8))
    return [p]


def run(folders: list[str], keys: list[str], out_root: str | None, *,
        solve: Callable, export: Callable, calibrate: Callable,
        progress: Callable | None = None, check: Callable | None = None,
        after_solve: Callable | None = None, settings_lines: list | None = None,
        out_for: Callable | None = None, names: dict | None = None, log_dir: str | None = None,
        skip_done: bool = False, status: Callable | None = None,
        upright: Callable | None = None) -> dict:
    """Process each folder: *calibrate(folder, images, log)* → (lights,
    source, kind); *solve(folder, images, lights, kind)* → result;
    *export(key, result, out_dir, name)* → files; *after_solve(result, log)* →
    result (the auto-crop), when given.  An object whose ball is not found,
    when the calibration was told to require one (NoBall), is skipped and
    listed in the log.  Each object's exports go
    to out_root/name, or name_HELIO_exports inside its own folder.  A
    failure is logged and the run moves on.  Writes and returns the log.

    *out_for(folder, name)* → that object's output folder (else out_root/name, or
    name_HELIO_exports beside it); *names* {folder: name} for the outputs (unique_names);
    *skip_done* passes over an object a finished run already exported (to resume);
    *status(i, state, note)* says what happened to each: working, done, skipped,
    failed or already.  *upright(images)* → helio.application.upright.Upright, when
    given, says which way up the object stands: one to be turned has its photographs
    read turned (helio.io.frame_turn) and its lights turned with them, for the solve
    and every export, and the report says so."""
    from helio.io import frame_turn
    progress = progress or (lambda *a: None)
    status = status or (lambda *a: None)
    names = names or {}
    check = check or (lambda: None)
    lines = [f"Helio Batch — {time.strftime('%Y-%m-%d %H:%M')}", f"Folders: {len(folders)}",
             f"Exports: {', '.join(keys)}"] + list(settings_lines or []) + [""]
    ok, errors, per, skipped = 0, [], {}, []
    # The report is written from the start and again after each object, so a run that
    # is stopped, or a Helio that is quit, still leaves a record of what was done.
    log_root = log_dir or out_root or (os.path.dirname(os.path.normpath(folders[0])) if folders else ".")
    log_path = os.path.join(log_root, f"HELIO_batch_{time.strftime('%Y%m%d_%H%M%S')}.log")

    def write_report(body):
        nonlocal log_path
        if not log_path:
            return
        try:
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(body) + "\n")
        except OSError:
            log_path = ""
    t_run = time.time()

    def mins(sec):
        sec = int(sec)
        return f"{sec // 60}:{sec % 60:02d}"
    for i, folder in enumerate(folders):
        frame_turn.clear()                 # the last object's turn, if any, is not this one's
        if i:
            free_memory()                  # the last object's photographs and maps given back first
        write_report(lines + ["", f"Running: object {i + 1} of {len(folders)} "
                                  f"({mins(time.time() - t_run)} so far). Not finished yet."])
        t_obj = time.time()
        check()
        name = names.get(folder) or os.path.basename(os.path.normpath(folder))
        out = (out_for(folder, name) if out_for else
               os.path.join(out_root, name) if out_root else
               os.path.join(folder, f"{name}_HELIO_exports"))
        if skip_done and already_done(out, keys):
            lines.append(f"  DONE  {name}  — already exported in {out}; not redone")
            per[name] = {"out": out, "files": [], "failed": [], "calibration": "earlier run",
                         "already": True}
            status(i, "already", out)
            continue
        progress(i, len(folders), name)
        status(i, "working", "")
        try:
            imgs = _captures(folder)
            if len(imgs) < 3:
                errors.append(f"{name}: fewer than 3 images, skipped")
                lines.append(f"  SKIP  {name}  — fewer than 3 images")
                continue
            sub = []
            try:
                L, source, kind = calibrate(folder, imgs, sub)
            except NoBall as e:
                lines += sub
                skipped.append(f"{name}: {e}")
                lines.append(f"  SKIP  {name}  — {e}; not processed")
                status(i, "skipped", str(e))
                continue
            lines += sub
            if L is not None and len(L) == len(imgs):
                keep = [j for j in range(len(L)) if np.isfinite(L[j]).all()]
                if len(keep) < len(L):           # frames the light file does not name
                    imgs, L = [imgs[j] for j in keep], np.asarray(L)[keep]
            lines.append(f"  …     {name}: calibration — {source}")
            turned = 0
            if upright is not None:
                u = upright(imgs)
                lines.append(f"  …     {name}: {u.note}")
                if u.k:
                    frame_turn.set_turn(imgs, u.k)
                    L = frame_turn.turn_lights(L, u.k)
                    turned = int(u.turn_cw)
            result = solve(folder, imgs, L, kind)
            t_solved = time.time()
            if after_solve is not None:
                sub = []
                result = after_solve(result, sub)
                lines += [f"  …     {name}: {t}" for t in sub]
            os.makedirs(out, exist_ok=True)
            files, failed, not_made = [], [], []
            took = []
            for k in keys:
                check()
                t_k = time.time()
                try:
                    files += export(k, result, out, name) or []
                except Exception as e:                     # one export failing is not the object failing
                    if type(e).__name__ == "NothingToExport":
                        # the format does not apply to this object (too few photographs for
                        # HSH, say): said in the report, not a failure, and not tried again
                        not_made.append(f"{k} not made — {e}")
                    else:
                        failed.append(f"{k}: {type(e).__name__}: {e}")
                took.append(f"{k} {mins(time.time() - t_k)}")
            lines.append(f"  …     {name}: solved in {mins(t_solved - t_obj)}; " + ", ".join(took))
            lines += [f"  …     {name}: {t}" for t in not_made]
            per[name] = {"out": out, "files": files, "failed": failed, "calibration": source,
                         "not_made": not_made, "turned_cw": turned}
            for note in (getattr(export, "notes", None) or {}).pop(name, []):
                lines.append(f"  …     {name}: {note}")
            ok += 1
            lines.append(f"  OK    {name}  — {len(files)} files" + (f", {len(failed)} exports failed"
                                                                      if failed else "")
                         + f", {mins(time.time() - t_obj)}")
            lines += [f"          {f}" for f in failed]
            lines.append(f"          → {out}")
            if not failed:
                mark_done(out, keys, source, files)
            status(i, "done" if not failed else "failed",
                   f"{len(files)} files" + (f", {len(failed)} exports failed" if failed else ""))
            result = None
        except Exception as e:
            if type(e).__name__ == "Cancelled":
                lines.append(f"  STOP  cancelled at {name}")
                status(i, "stopped", "")
                break
            errors.append(f"{name}: {e}")
            lines.append(f"  ERR   {name}  — {type(e).__name__}: {e}")
            status(i, "failed", str(e))
    lines += ["", f"Complete: {ok}/{len(folders)} succeeded, {len(skipped)} skipped, "
                  f"{len(errors)} errors"]
    if skipped:
        lines += ["", "Skipped (no chrome ball could be read — check the ball is in every "
                      "photograph and only the capture's own frames are in the folder, or put a "
                      "light file there, then run these again):"] + [f"  {e}" for e in skipped]
    if errors:
        lines += ["", "Errors:"] + [f"  {e}" for e in errors]
    result = None
    frame_turn.clear()
    free_memory()                          # the last object let go of too
    lines.append(f"Time: {mins(time.time() - t_run)}")
    write_report(lines)
    progress(len(folders), len(folders), "")
    return {"ok": ok, "total": len(folders), "errors": errors, "objects": per, "log": log_path,
            "lines": lines, "skipped": skipped}
