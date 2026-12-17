# Helio: possible improvements (17 Dec 2026)

From the full test pass on 17 Dec (106 test files, all 172 menu items on the binding capture, every export on the full-size capture) and recent work in photometric stereo and RTI. Each item says why it matters and roughly how big it is (S / M / L).

---

## 1. Stability and everyday use

| # | Idea | Why | Size |
|---|------|-----|------|
| 1.1 | **Save the ball with the session** (its outline and each frame's highlight) | Reopening a session keeps the lights but loses the ball, so *Adjust Sphere Outline* is greyed until the ball is found again | S |
| 1.2 | **Batch: carry on after a crash** | A batch belongs to the app that started it. A per-object "done" marker plus *Skip objects already exported* (already there) covers most of it; add "resume the last batch" on the next launch | M |
| 1.3 | **Free-space check before a batch** | Today the T7 filled up (381 MB left) after two batches of 32 GB. Estimate each object's output (about 4–15 GB with every export) and warn before starting | S |
| 1.4 | **Batch report as a page** | One HTML page with each object's thumbnail, ball, lights left out, crop and links to its viewers, beside the text log | M |
| 1.5 | **Low-memory mode for 100 MP captures** | Peak memory reached 38 GB on the T7 books. Tile the solve and the views and keep the frames on disk, so 16–32 GB Macs can run the batch | L |
| 1.6 | **Ball found but undersized** (M5 group D: 209 px against about 265 px) | Compare a ball's radius across folders that share a rig and warn, or use the rig's known size | S |
| 1.7 | **Browser viewer tests always run** | The real-browser test for the 3D viewers is skipped because Playwright isn't installed; install it in the build | S |

## 2. Solving

| # | Idea | Source | Size |
|---|------|--------|------|
| 2.1 | **Learned "universal" solver as an option** (SDM-UniPS family, *Light of Normals* 2025, *Geometry Meets Light* 2025): normals without knowing the lights, robust to shine and shadow | Ikehata (CVPR 2022–23); arXiv 2511.13015 | L (bundled model about 100–300 MB, Core ML or ONNX) |
| 2.2 | **Near-light calibration from rough geometry**: the lamps' positions refined from a photogrammetry mesh, no second ball | Laurent et al., *J. Cultural Heritage* 73 (2025) | M |
| 2.3 | **Gaussian-splatting / inverse-rendering refine**: start from Helio's normals and optimise shape, albedo and shine together | Ducastel, Tschumperlé, Quéau, ICASSP 2026 (arXiv 2507.06684) | L |
| 2.4 | **Multi-view photometric stereo**: several camera positions with the dome, normals fused into one closed model (books: front, spine, back) | Brument et al., Meshroom integration (arXiv 2609.15833, 2026) | L |
| 2.5 | **Sphere-free light estimation for old captures**: a learned light-direction guess as a second opinion beside No Ball | Applied Sciences 15(23) 12779 (2025) | M |
| 2.6 | **Measured light positions for repro stands** (lamps on a fixed stand, measured once and reused) | Gaiani et al., *Heritage* 8(4) 129 (2025) | S (Helio already has saved calibrations; add a "stand profile") |

## 3. Relighting and presenting

| # | Idea | Source | Size |
|---|------|--------|------|
| 3.1 | **Neural RTI export** (small per-object network): sharper highlights and shadows than PTM/HSH at similar size, and runs in the browser | NeuralRTI (Dulecha et al.); DisK-NeuralRTI (*Computers & Graphics* 2025, arXiv 2510.24486) | M–L |
| 3.2 | **NRF-style relighting** (reflectance field with neighbourhood code): shadows and interreflections | Mengistu, Bergamasco, Pistellato, ACM TOG (2025–26); code on GitHub (NRF-RTI) | L |
| 3.3 | **OpenLIME export with annotations and layers**: Helio already writes OpenLIME HSH; add its annotation layer and the multispectral/BRDF layers | OpenLIME, Digital Heritage 2025 | M |
| 3.4 | **Viewer "lenses"**: a circle that shows another view (raking, curvature) over the colour, as OpenLIME's lens does | OpenLIME | M |
| 3.5 | **Guided tours** in the combined viewer: saved light, view and zoom stops with captions | User study on manuscript RTI viewing options (Righetto, Marchioro, Giachetti, SPIE 2025) | M |
| 3.6 | **IIIF 3D** (Helio already writes iiif3d JSON): test against the IIIF 3D viewers as the standard settles | IIIF 3D TSG | S |

## 4. More views

Shape views drawn in grey, light from 315° at 60°, is now the batch's default.

| # | View | What it shows |
|---|------|---------------|
| 4.1 | **Sky-view factor** (already in GIS terrain maps): add it as an Inspect view | Shallow incisions on flat surfaces |
| 4.2 | **Local Relief Model / "red relief"** (openness plus slope in one picture) | Archaeological standard for worn carving |
| 4.3 | **Directional derivative of albedo** | Ink and pigment edges, independent of relief |
| 4.4 | **Specular roughness map** (from the HSH or neural fit) | Polish, wear, gilding and varnish |
| 4.5 | **Change map against an earlier capture**, as a view, not only an export | Conservation monitoring |
| 4.6 | **Neural feature clusters** (k-means on the neural-RTI codes) | Material zones: segmentation of materials from neural RTI codes |
| 4.7 | **Damage / loss segmentation** (shape-informed) | arXiv 2611.39211 (*Preserve my Heritage*, 2026) |
| 4.8 | **Multispectral and UV-fluorescence layers** when a capture has them | Repairs and erased text |

## 5. Capture

| # | Idea | Size |
|---|------|------|
| 5.1 | **Coverage advice during capture**: which compass directions and heights are missing, from the lights found so far (the Light Coverage Map exists as a view; show it live) | S |
| 5.2 | **Polarised capture** (cross and parallel pairs) to separate shine before solving | M |
| 5.3 | **Smartphone RTI** (handheld phone light, phone pose from a printed marker), after "On-the-go RTI with ordinary smartphones" | L |

## 6. Batch

| # | Idea | Size |
|---|------|------|
| 6.1 | Turn the outputs (90° left/right, 180°) per batch; the T7 books are sideways | S |
| 6.2 | Choose which views the *Every view* export makes (all, shape views only, a saved list) | S |
| 6.3 | A preset per object type (book, coin, paper, metal): solver, views, crop margin, 3D settings | M |
| 6.4 | Group shifted frames automatically, as done by hand for M5 (phase correlation, 5 px rule) | M |

---

## Sources

- [Integrating Multi-view Multi-light Surface Reconstruction into Cultural Heritage Workflows (arXiv 2609.15833)](https://arxiv.org/pdf/2609.15833)
- [Bringing state-of-the-art photometric stereo to cultural heritage (Meshroom, 2026)](https://meshroom.org/2026/09/09/09-08-2026-bringing-state-of-the-art-photometric-stereo-to-cultural-heritage/)
- [Photometric Stereo Techniques for Paintings and Drawings with Custom-Built Repro Stands (Heritage 8(4) 129, 2025)](https://doi.org/10.3390/heritage8040129)
- [Fast and accurate neural RTI through knowledge distillation (arXiv 2510.24486)](https://arxiv.org/pdf/2510.24486)
- [A Neural Reflectance Field Model for Accurate Relighting in RTI Applications (ACM)](https://dl.acm.org/doi/10.1145/3759452), [code](https://github.com/DAISCVprojects/NRF-RTI)
- [Geometry Meets Light: universal photometric stereo with geometric priors (arXiv 2511.13015)](https://arxiv.org/pdf/2511.13015)
- [Light of Normals: unified feature representation for universal photometric stereo](https://www.researchgate.net/publication/392942719_Light_of_Normals_Unified_Feature_Representation_for_Universal_Photometric_Stereo)
- [Photometric Stereo using Gaussian Splatting and inverse rendering (arXiv 2507.06684)](https://arxiv.org/pdf/2507.06684)
- [PS-GS: multi-view photometric stereo with Gaussian splatting (arXiv 2507.18231)](https://arxiv.org/pdf/2507.18231v1)
- [Preserve my Heritage: shape-informed damage segmentation (arXiv 2611.39211)](https://arxiv.org/pdf/2611.39211)
- [OpenLIME (Digital Heritage 2025)](https://cnr-isti-vclab.github.io/publication/2025/OpenLIME)
- [Light direction estimation, Applied Sciences 15(23) 12779 (2025)](https://www.mdpi.com/2076-3417/15/23/12779)
- [Ancient coins surface inspection with web-based neural RTI (SPIE)](https://electronicimaging.spiedigitallibrary.org/conference-proceedings-of-spie/12620/126200D/Ancient-coins-surface-inspection-with-web-based-neural-RTI-visualization/10.1117/12.2674888.full)
- [On-the-go RTI with ordinary smartphones (arXiv 2210.09821)](https://arxiv.org/pdf/2210.09821)
- [Multimodal computational imaging pipeline for epigraphy (ComHum 2026)](https://wp.unil.ch/llist/files/2026/07/comhum26_multimodal-computational-imaging-pipeline-epigraphy.pdf)
