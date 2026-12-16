# Changelog

Newest first.

## Unreleased

- **Batch** (Publish › Batch Process Folders) for many objects at once: each finds its own chrome ball (RAW folders too) and one without a readable ball is skipped and named in the report; frames lined up before solving; each object cropped round with a margin, leaving out the ball, scale and colour card; folders added from anywhere and saved as lists; outputs inside, beside, in one folder or arranged as the sources; resume; every Publish format offered.
- **3D model size:** JPEG for every map (normal, occlusion, displacement and the GLB's own textures too), in Publish and the batch; the batch can keep each Sketchfab package under a limit (200 MB to start), stepping down JPEG, then texture size, then mesh.
- **Relight and 3D viewer** in three sizes: for e-mail (under 50 MB), High (6K, a million points) and Highest (8K, no limit).
- **Inspect:** an Auto crop button beside Select; the surround black to start; the 3D relief and export settings kept between launches.
- **Legend unwrap** reads Inspect's selection, turned and mirrored as the screen shows it.
- Plainer words for low solve scores, shooting tips in Help, a grade badge on the publication sheet, and more AI tasks.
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
