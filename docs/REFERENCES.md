# References

Helio implements published methods. These are the papers behind each stage, so work made with Helio can cite the method it used. The same list is in the app's help, under methods and references.

## Recovering surface normals

- **Woodham, R.J. (1980)** Photometric method for determining surface orientation from multiple images. Optical Engineering, 19(1).  
  *Used for:* the basis of every normal solver in the Lights panel.
- **Wu, L., Ganesh, A., Shi, B., Matsushita, Y., Wang, Y. & Ma, Y. (2010)** Robust photometric stereo via low-rank matrix completion and recovery. ACCV 2010.
- **Ikehata, S., Wipf, D., Matsushita, Y. & Aizawa, K. (2012)** Robust photometric stereo using sparse regression. CVPR 2012.  
  *Used for:* the shine- and shadow-resistant solvers.
- **Cho, D., Matsushita, Y., Tai, Y.-W. & Kweon, I.S. (2018)** Semi-calibrated photometric stereo. IEEE TPAMI.  
  *Used for:* finding each lamp's strength from the photographs.
- **Shi, B., Mo, Z., Wu, Z., Duan, D., Yeung, S.-K. & Tan, P. (2019)** A benchmark dataset and evaluation for non-Lambertian and uncalibrated photometric stereo. IEEE TPAMI, 41(2).  
  *Used for:* DiLiGenT, on which the solvers are measured (docs/BENCHMARK_DILIGENT.md).

## Turning normals into a height map

- **Frankot, R.T. & Chellappa, R. (1988)** A method for enforcing integrability in shape from shading algorithms. IEEE TPAMI, 10(4), 439-451.  
  *Used for:* the Frankot-Chellappa depth engine.
- **Simchony, T., Chellappa, R. & Shao, M. (1990)** Direct analytical methods for solving Poisson equations in computer vision problems. IEEE TPAMI, 12(5), 435-446.  
  *Used for:* the Simchony DCT depth engine.
- **Queau, Y., Durou, J.-D. & Aujol, J.-F. (2018)** Normal Integration: A Survey. Journal of Mathematical Imaging and Vision, 60(4).  
  *Used for:* the comparison these engines are judged against; its DCT solver with the natural boundary is Free-Boundary Poisson (DCT).
- **Queau, Y., Durou, J.-D. & Aujol, J.-F. (2018)** Variational methods for normal integration. Journal of Mathematical Imaging and Vision, 60(4).  
  *Used for:* Least-Squares (Free Boundary), and depth on the object alone.
- **Cao, X., Santo, H., Shi, B., Okura, F. & Matsushita, Y. (2022)** Bilateral normal integration. ECCV 2022.  
  *Used for:* Bilateral (Keeps Steps).

## Relighting (RTI)

- **Malzbender, T., Gelb, D. & Wolters, H. (2001)** Polynomial texture maps. SIGGRAPH 2001.  
  *Used for:* PTM coefficients and the PTM views.
- **Gautron, P., Krivanek, J., Pattanaik, S. & Bouatouch, K. (2004)** A novel hemispherical basis for accurate and efficient rendering. Eurographics Symposium on Rendering 2004.  
  *Used for:* the hemispherical harmonics (HSH) basis.
- **Ponchio, F., Corsini, M. & Scopigno, R. (2019)** RELIGHT: a compact and accurate RTI representation for the web. Graphical Models, 105.  
  *Used for:* the Relight / OpenLIME format the web exports write. The OpenLIME viewer (CNR-ISTI Visual Computing Lab) is loaded by the exported page; it is not part of HELIO.
- **Blinn, J.F. (1977)** Models of light reflection for computer synthesized pictures. SIGGRAPH 1977.  
  *Used for:* the shine in the relightable web views.

## Camera and lens calibration

- **Zhang, Z. (2000)** A flexible new technique for camera calibration. IEEE TPAMI, 22(11), 1330-1334.  
  *Used for:* lens correction and the camera-alignment check, through OpenCV.

## Separating shine from colour

- **Mallick, S.P. et al. (2005)** Beyond Lambert: reconstructing specular surfaces using colour. CVPR 2005.
- **Tan, P. et al. (2003)** Highlight removal by illumination-constrained inpainting. ICCV 2003.

## Relief visualisation

- **Zaksek, K., Ostir, K. & Kokalj, Z. (2011)** Sky-View Factor as a relief visualisation technique. Remote Sensing, 3(2), 398-415.
- **Kokalj, Z. & Hesse, R. (2017)** Airborne Laser Scanning Raster Data Visualization: A Guide to Good Practice. IIARR / ZRC SAZU.
- **Yokoyama, R. et al. (2002)** Visualizing topography by openness. PE&RS, 68(3).  
  *Used for:* the openness and horizon-scanning views.
- **Rusinkiewicz, S., Burns, M. & DeCarlo, D. (2006)** Exaggerated shading for depicting shape and detail. ACM Transactions on Graphics, 25(3) (SIGGRAPH 2006).
- **Vergne, R., Pacanowski, R., Barla, P., Granier, X. & Schlick, C. (2010)** Radiance scaling for versatile surface enhancement. I3D 2010.
- **Orengo, H.A. & Petrie, C.A. (2018)** Multi-scale relief model (MSRM). Earth Surface Processes and Landforms, 43(6).
- **Burt, P.J. & Kolczynski, R.J. (1993)** Enhanced image capture through fusion. ICCV 1993.
- **Mertens, T., Kautz, J. & Van Reeth, F. (2007)** Exposure fusion. Pacific Graphics 2007.  
  *Used for:* the fused views across lights.
- **Crameri, F., Shephard, G.E. & Heron, P.J. (2020)** The misuse of colour in science communication. Nature Communications, 11, 5444.
- **Borland, D. & Taylor, R.M. (2007)** Rainbow color map (still) considered harmful. IEEE Computer Graphics and Applications, 27(2).  
  *Used for:* why the height and uncertainty colour maps are perceptual.
- **Mara, H. & Kroemker, S. (2017)** Visual computing for archaeological artifacts with integral invariant filters. GCH 2017.  
  *Used for:* the multi-scale integral invariant (MSII) curvature view.

## Capture and calibration

- **Cultural Heritage Imaging (CHI), San Francisco** RTI Guide v2.0 (2013), and the RTIBuilder .lp format.  
  *Used for:* reflective-sphere light detection follows this standard, including the 200 px minimum sphere diameter. https://culturalheritageimaging.org
- **Gaiani, M. et al. (2025). Heritage, 8(4).**   
  *Used for:* the measured stand calibration method.
- **Laurent, L. et al. (2025)** Combining geometric and photometric 3D reconstruction for cultural heritage. Journal of Cultural Heritage.

Licences for the libraries Helio ships with are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Also used in the code

- **Burt, P.J. & Kolczynski, R.J. (1993)** Enhanced image capture through fusion. ICCV 1993.  
  *Used for:* Laplacian-pyramid fusion of the sharpest detail across frames.
- **He, K., Sun, J. & Tang, X. (2013)** Guided image filtering. IEEE TPAMI, 35(6).  
  *Used for:* edge-preserving smoothing of the relief.
- **Devereux, B.J., Amable, G.S. & Crow, P. (2008)** Visualisation of LiDAR terrain models for archaeological feature detection. Antiquity, 82(316).  
  *Used for:* principal components of multi-directional hillshades.
- **Kokalj, Ž. & Somrak, M. (2019)** Why not a single image? Combining visualizations to facilitate fieldwork and on-screen mapping. Remote Sensing, 11(7).  
  *Used for:* the VAT (Archaeological) blend.
- **Borland, D. & Taylor, R.M. (2007)** Rainbow color map (still) considered harmful. IEEE Computer Graphics and Applications, 27(2).  
  **Crameri, F., Shephard, G.E. & Heron, P.J. (2020)** The misuse of colour in science communication. Nature Communications, 11.  
  *Used for:* the choice of perceptually uniform colour maps for height and measurement figures.
- **arXiv:2303.03794 (2023)**  
  *Used for:* the chain-line and laid-line detection pipeline in the paper-structure tools.

## Data

- **DiLiGenT** (Shi et al., 2019) is used only to benchmark the solvers; the dataset is not included in this repository.
