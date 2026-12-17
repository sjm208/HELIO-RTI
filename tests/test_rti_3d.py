#!/usr/bin/env python3
"""Relight and 3D viewer (export_web.rti_3d_viewer): two whole viewers in one
HTML file behind tabs.  Each page is carried as a script string, so nothing in
it (a '</script>', a '<!--') can end the wrapper's script early; the mesh step
keeps the 3D tab light; the format is in Publish and the Quick Export menu."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASSED, FAILED = 0, []


def check(name, cond, detail=""):
    global PASSED
    if cond:
        PASSED += 1
        print(f"  ok   {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL {name}  {detail}")


def main():
    from helio.application import export_web as EW

    print("The mesh step")
    check("a 2177 x 2902 surface steps to stay under 100,000 vertices",
          (2177 // EW.rti_3d_step(2177, 2902)) * (2902 // EW.rti_3d_step(2177, 2902))
          <= EW.RTI_3D_MAX_VERTS)
    check("…and a small one is left at full density", EW.rti_3d_step(200, 300) == 1)

    print("\nThe page")
    nasty = ("<!doctype html><html><head><script>var a='</script>';</script></head>"
             "<body><!-- <script> --><p>RTI & \"quotes\"  </p></body></html>")
    model = "<!doctype html><html><body><script>var glb='data:model/gltf-binary;base64,AAAA'</script></body></html>"
    out = os.path.join(tempfile.mkdtemp(), "x.html")
    EW.rti_3d_viewer(out, nasty, model, "Binding <A&B>")
    doc = open(out, encoding="utf-8").read()
    scripts = re.findall(r"<script>(.*?)</script>", doc, re.S)
    check("two scripts in the wrapper (pages, then the graphics check): the pages' own "
          "'</script>'s did not end the first", len(scripts) == 2, f"{len(scripts)} scripts")
    body = scripts[0] if scripts else ""
    m = re.search(r'var PAGES=\{"rti":(".*?"),\n"3d":(".*?")\};', body, re.S)
    check("both pages are there as strings", m is not None)
    if m:
        check("…and decode back exactly as written",
              json.loads(m.group(1)) == nasty and json.loads(m.group(2)) == model)
        check("…with no '<' left in them raw", "<" not in m.group(1) + m.group(2))
    check("the title is escaped", "Binding &lt;A&amp;B&gt;" in doc and "<A&B>" not in doc)
    check("two tabs, Relight first and chosen",
          'id="t-rti" aria-selected="true"' in doc and 'id="t-3d" aria-selected="false"' in doc)
    check("the 3D frame waits until its tab is opened", 'id="f-3d" title="3D model" allow="fullscreen" hidden' in doc)

    print("\nHelp for someone whose browser shows no pictures")
    check("a 'Pictures not showing?' button is always there", 'id="help-btn"' in doc)
    check("the help panel is in the file, closed until needed",
          'id="help" role="dialog"' in doc and "graphics acceleration" in doc)
    check("the page checks by itself that the browser can draw a picture",
          "readPixels" in doc and "HELIO_GL" in doc and "webglcontextlost" in doc)
    check("…and nothing of the help script is left as a placeholder",
          "__WHY__" not in doc and "__PNG__" not in doc and "__NEED__" not in doc)
    txt = EW.rti_3d_readme("Binding", "Binding_relight_and_3d.html")
    check("the READ ME names the file and says how to open it",
          "Binding_relight_and_3d.html" in txt and "Double-click" in txt)
    check("…and every fix, in plain words, with no line over 80 characters",
          all(h in txt for h, _t in EW.RTI_3D_HELP_STEPS)
          and max(len(x) for x in txt.splitlines()) <= 80)
    from helio.io.exporters import _build_web_viewer_html
    page = _build_web_viewer_html("", "Binding", look=EW.RTI_3D_LOOK)
    check("the 3D tab has a Grey / Colour slider, starting at colour",
          'id="s_col"' in page and 'value="1"' in page.split('id="s_col"')[1][:60])
    check("…which mixes the colour toward grey in the shader, and G switches it",
          "mix(uGrey,diffuseColor.rgb,uColour)" in page and "e.key==='g'" in page)

    print("\nWhere it is offered")
    from helio_qt.publish import WEB_EXPORTS
    from helio_qt import publish_catalog as C
    keys = {f.key for fs in C.GROUPS.values() for f in fs} if hasattr(C, "GROUPS") else set()
    src = open(os.path.join(ROOT, "helio_qt", "publish_catalog.py"), encoding="utf-8").read()
    check("Publish lists Relight and 3D viewer", '"rti_3d", "Relight and 3D viewer"' in src or "rti_3d" in keys)
    check("…and can write it", "rti_3d" in WEB_EXPORTS)
    acts = open(os.path.join(ROOT, "helio_qt", "actions.py"), encoding="utf-8").read()
    check("File ▸ Quick Export has Relight and 3D Viewer…",
          '"export.rti_3d", "Relight and 3D Viewer…"' in acts)

    print("\nPCA maps in grey, and a quarter turn, in the browser viewers")
    import base64
    import cv2
    import numpy as np
    from helio.io.exporters import export_combined_rti_viewer_html
    h, w = 120, 180
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n = np.dstack([np.zeros((h, w)), np.zeros((h, w)), np.ones((h, w))]).astype(np.float32)
    alb = np.full((h, w, 3), 160, np.uint8)
    vivid = np.dstack([xx / w, yy / h, 1 - xx / w]).astype(np.float32)
    out = os.path.join(tempfile.mkdtemp(), "v.html")
    export_combined_rti_viewer_html(out, n, alb, None, None, h, w, (0, 0, w, h), obj_id="t",
                                    extra_layers=[("PCA 1", vivid), ("Multi-Light Fusion", vivid)])
    page = open(out, encoding="utf-8").read()
    block = re.search(r"BAKED=\[(.*?)\];", page, re.S).group(1)
    pics = [cv2.imdecode(np.frombuffer(base64.b64decode(m), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
            for m in re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", block)]
    chroma = [float(np.abs(p[..., 0] - p[..., 1]).mean() + np.abs(p[..., 1] - p[..., 2]).mean()) for p in pics]
    check("a colourful PCA layer is shown in grey in the combined RTI viewer",
          len(chroma) == 2 and chroma[0] < 2.0, chroma)
    check("…while a layer that is colour (Multi-Light Fusion) keeps its colour",
          len(chroma) == 2 and chroma[1] > 20.0, chroma)
    pub = open(os.path.join(ROOT, "helio_qt", "publish.py"), encoding="utf-8").read()
    check("the viewers' PCA layers are drawn in the grey view, not blended with the photograph",
          'if eng.upper().startswith("PCA"):\n        return "Shading"' in pub)
    check("combined RTI viewer (and the Relight tab): turn left and right buttons, T / Shift+T, "
          "the light turned back onto the picture",
          "rotView(-1)" in page and "rotView(1)" in page and "e.key==='t'" in page and "rlx=lx*Math.cos(ra)" in page)
    from helio.application.export_web import write_webrti_html
    d = tempfile.mkdtemp()
    write_webrti_html(d, 180, 120)
    wr = open(os.path.join(d, "index.html"), encoding="utf-8").read()
    check("Web RTI viewer: the same turns", "rotView(-1)" in wr and "rotView(1)" in wr and "rlx=lx*Math.cos(ra)" in wr)
    from helio.io.exporters import _build_web_viewer_html, _build_hf_normals_html
    v3 = _build_web_viewer_html()
    hf = _build_hf_normals_html()
    check("3D viewer (and the 3D tab): turn left and right buttons on the picture, and T / Shift+T",
          'id="turnbar"' in v3 and 'turnModel(-1)' in v3 and "turnModelOf(loadedModel" in v3 and "e.key==='t'" in v3)
    check("fine-detail 3D viewer: the same, and R goes back to the opening view "
          "(it had put the camera inside the model)",
          'id="turnbar"' in hf and 'turnModel(-1)' in hf and "turnModelOf(loadedMesh" in hf
          and "controls.reset()" not in hf and "openingView();" in hf)


if __name__ == "__main__":
    main()
    print(f"\nResults: {PASSED} passed, {len(FAILED)} failed out of {PASSED + len(FAILED)} tests")
    sys.exit(1 if FAILED else 0)
