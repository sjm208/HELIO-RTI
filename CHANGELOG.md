# Changelog

Newest first.

## Unreleased

- **Report a Problem** opens a new GitHub issue instead of an email.
- **Share to a phone** is removed. The exported WebRTI launchers serve the viewer to this computer only (127.0.0.1).
- AI and Sketchfab requests go through an opener that speaks only http and https.
- Security checks (pip-audit, Bandit, gitleaks) on every push and weekly; see [SECURITY.md](SECURITY.md).
- [docs/REFERENCES.md](docs/REFERENCES.md) lists the published methods, [CITATION.cff](CITATION.cff) says how to cite Helio, and `ruff.toml` holds the lint settings.

## 4.0 — 23 November 2026

First public release, with a Mac app for Apple silicon (macOS 13 or later).

- **Capture:** lights from chrome balls, a light file, a rig profile or a virtual dome.
- **Process:** 8 normal solvers and 10 depth methods, with Rust kernels for the heavy maths.
- **Inspect:** 36 views, all relit live, and a high-detail 3D window.
- **Measure:** distances, sections, areas and volumes, ISO 4287 roughness and ISO 25178 statistics.
- **Publish:** publication sheets, A3 plates, meshes (OBJ, STL, GLB, PLY, E57, USDZ), offline web viewers, heritage archives and GIS layers, with the Helio Relief QGIS plugin.
