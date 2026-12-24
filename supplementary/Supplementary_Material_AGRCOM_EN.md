# Supplementary Material

**Manuscript Title:** Decoupling bending from elongation in occluded tomato stems: geometry-regularized 3D Gaussian splatting and bottleneck diagnostics

**Target Journal:** *Agriculture Communications* (Elsevier)

**Authors:** Jiadong Tian<sup>a,1</sup>, Jian Fang<sup>a,1</sup>, Dandan Zhou<sup>a</sup>, Jiayu Mao<sup>a</sup>, Ruixi Wang<sup>a</sup>, Yane Duan<sup>a,*</sup>, Nengfu Xie<sup>b,*</sup>

**Affiliations:** <sup>a</sup> College of Intelligent Science and Engineering, Beijing University of Agriculture, Beijing 102206, China; <sup>b</sup> Agricultural Information Institute, Chinese Academy of Agricultural Sciences, Beijing 100081, China

**Equal Contribution:** <sup>1</sup> These authors contributed equally to this work.

**Corresponding Authors:** Yane Duan (E-mail: 20027712@bua.edu.cn); Nengfu Xie (E-mail: xienengfu@caas.cn)

---

## Contents

- **Supplementary Table 1.** Dataset summary, 34-to-27 same-date pairing ledger, extended thin-stem circumferential metrics, frozen physical thresholds, and three-fold LOPO presets.
- **Supplementary Table 2.** Complete 24-arm ($2^3$ full factorial × 3 developmental dates) short-budget loss ablation and full-budget baseline references on development plant BFS.
- **Supplementary Table 3.** Complete TomatoWUR v3 formal repair evaluation across all seven primary methods and two straight-line controls ($N = 95$ internodes, 14 plants), plus non-uniform axial growth material-slip ledger (gradients G0/G1/G3/G4).
- **Supplementary Table 4.** External cross-date leaf association generalization and skip-scan stress tests on Pheno4D (7 plants, 70 windows, 755 leaf links).
- **Supplementary Table 5.** Local spherical junction refinement (TJR) three-seed exact localization records, seed-792 component ablations, and four-date equal-step continuation compute comparison on BFS.
- **Supplementary Table 6.** Fixed-denominator six-stage sequential failure attribution ($N = 52$ metric-chord pairs), BFS semantic conditional diagnostics, single-plant learned front-end exploration, and 48-cell module-combination summary.
- **Supplementary Algorithm 1.** Rooted partial-order joint node–internode topological association (ITA) procedure.
- **Supplementary Fig. 1.** Local spherical junction refinement (TJR) visual convergence, localization ablation, and equal-step compute overhead on BFS.
- **Supplementary Fig. 2.** Full 48-cell system module-combination execution landscape and single-workstation compute profile on an Apple M5 machine.

---

## Supplementary Table 1. Dataset summary, 34-to-27 pairing ledger, extended circumferential metrics, physical thresholds, and LOPO presets

### Supplementary Table 1a. Observation scale, leak-free azimuthal splits, and four-tier reference eligibility

| Dataset and plant | Dates (img / scaled / checked / paired) | Views (model / buffer / held-out / unverified) | Candidates | Identity | Metric chord | Non-neg. | Path | Evaluation unit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| TomatoPGT · CH (held-out) | 16 / 13 / 13 / 11 | 749 / 194 / 128 / 0 | 59 | 43 | 27 | 25 | 10 | Cross-date internode pairs |
| TomatoPGT · BBH (held-out) | 13 / 9 / 8 / 5 | 600 / 146 / 104 / 21 | 22 | 4 | 0 | 0 | 3 | Cross-date internode pairs |
| TomatoPGT · BFS (dev.) | 13 / 13 / 13 / 11 | 574 / 188 / 104 / 5 | 46 | 31 | 25 | 22 | 9 | Cross-date internode pairs |
| **TomatoPGT primary total** | **42 / 35 / 34 / 27** | **1,923 / 528 / 336 / 26** | **127** | **78** | **52** | **47** | **22** | Cross-date internode pairs |
| TomatoWUR v3 (14 plants) | — | 210 verified camera views | — | — | — | — | — | 95 static main-stem internodes |
| Pheno4D (7 plants) | 77 | — | — | — | — | — | — | 70 windows, 755 leaf links (729 clean) |

### Supplementary Table 1b. Exact accounting of the 7 scans excluded between 34 baseline-checked dates and 27 paired dates

| Plant | Baseline-checked dates | Paired dates | Excluded scans (7 total) | Audit status in per-fold `reference_surface_error_fold*.csv` | Representative dates (paired / total) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| CH | 13 | 11 | 2025-06-10, 2025-06-17 | Both OpenMVS and GeoReg-3DGS failed multi-view reference alignment (`multiview_fallback_fail`) | 05-13, 06-24, 07-21 (3/3) |
| BBH | 8 | 5 | 2025-06-12, 2025-06-17, 2025-06-20* | 06-12 and 06-17 failed alignment on both branches; 06-20 passed GeoReg-3DGS (`0.657 / 0.345 mm`) but failed OpenMVS; note 06-05 failed both baseline check and alignment | 05-22, 06-12, 07-08 (2/3) |
| BFS | 13 | 11 | 2025-05-08, 2025-05-15 | 05-08 passed OpenMVS (`0.598 / 0.165 mm`) but failed Gaussian alignment; 05-15 failed alignment on both branches | 05-08, 06-17, 07-29 (2/3) |

*Note:* Subtracting these 7 scans (CH 2, BBH 3, BFS 2) from the 34 baseline-checked scans leaves 27 strict dual-branch same-date paired scans (CH 11, BBH 5, BFS 11). Among the 9 representative dates, 7 achieve paired reference alignment (CH 3, BBH 2, BFS 2) while BBH 06-12 and BFS 05-08 remain evaluated for depth residual, held-out appearance, and 478 loose cross-sections.

### Supplementary Table 1c. Extended representative appearance metrics and BFS circumferential thin-stem metrics

| Evaluation group and method | SSIM / LPIPS (9 dates) | 478 loose sections | 1,450 fixed stations | July dense canopy (/996) | Predicted stem strict pass | Valid sectors (/8) | Max empty gap (°) | Center shift (mm) | Full coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenMVS reference branch | — | — | 71 (4.90%) | 0 | 74/286 (25.9%) | 4 | 158.1 | 0.295 | 1/27 |
| 2DGS (shared mask) | **0.457** / 0.332 | 447/478 (93.5%) | — | — | — | — | — | — | — |
| Raw-3DGS (shared mask) | 0.454 / 0.343 | 449/478 (93.9%) | — | — | — | — | — | — | — |
| **GeoReg-3DGS primary branch** | 0.418 / **0.330** | **476/478 (99.6%)** | **453 (31.24%)** | **111** | **304/322 (94.4%)** | **8** | **53.9** | **0.121** | **21/28** |

### Supplementary Table 1d. Core physical threshold ledger and seven frozen LOPO hyperparameter presets

| Pipeline threshold / LOPO preset | Module / Role | Frozen setting | Scaling / Selection note |
| :--- | :--- | :--- | :--- |
| Green-plant seed NMS / min component | GeoStem-Mask | 35 px / 180 px | Scales linearly with long-side image resolution |
| Basal thin-stem corridor step / core radius | GeoStem-Mask | 2.0 mm / 2.9 mm | Scales with primary-stem radius $r_0$ ($\approx 1.0r_0$–$1.5r_0$) |
| Target fit residual / $P_D$–$P_E$ check | Metric scaling | $\le 1.0\text{ mm}$ / $32 \pm 1\text{ mm}$ | Fixed by physical calibration board |
| Primitive scale bounds $\sigma_g^- / \sigma_g^+$ | GeoReg-3DGS | 0.95 mm / 3.0 mm | Scales with $r_0$ and point spacing for thicker stems |
| Fused stem width / depth diff. / voxel size | GeoReg-3DGS | 0.16–7.0 / 1.75 / 0.85 mm | Adjust upper width to target stem diameter |
| Axis slice step / dual-stem radius & span | GeoStem-Graph | 1.5 / 0.75–4.5 / 22 mm | Scales dimensionlessly with $r_0$ |
| 3D shells / 2D neck band / NMS merge | GeoStem-Graph | 8×0.85 mm / $[1.1r,2.3r]$ / 3.3 & 5.0 mm | Merge distances scale with $r_0$ |
| Local sphere / repulsion $m$ / deadband | TJR | 15 / 4.5 / 1.5 mm | Sphere covers flanking stem and proximal petiole |
| Shell band / 8-sector gate / half-sample shift | PCC | $[0.38r_0,1.65r_0]$ / $K\ge 5, g\le 150^\circ$ / 0.50 mm | Shift limit scales with $r_0$ |
| Axis deviation / mid-section support / max gap | PCC | $>2.5\text{ mm}$ / $\ge 70\%$ / $\le 1.8\text{ mm}$ | Scales with radius ratio relative to 2 mm |
| LOPO Preset 1: Base (`bfs_frozen`) | Fold 1 (CH), Fold 3 (BFS) | corners/seg/margin 2/4/0.31; $w_h$=0.65, $w_p$=0.19, $w_a$=0.13, $w_b$=0.17, $\tau_0$=0.24 | Tie-break fallback preset |
| LOPO Preset 2: Conservative | Not selected | 3/5/0.26; base weights | Tighter candidate admission |
| LOPO Preset 3: High-recall | Not selected | 2/3/0.37; base weights | Relaxed candidate margin |
| LOPO Preset 4: Position-weighted | Not selected | 2/4/0.31; $w_h$=0.72, $w_p$=0.22, $w_a$=0.11, $w_b$=0.14 | Emphasizes 3D spatial proximity |
| LOPO Preset 5: Orientation-weighted | Fold 2 (BBH) | 2/4/0.31; $w_h$=0.58, $w_p$=0.16, $w_a$=0.15, $w_b$=0.20 | Selected on BFS validation fold |
| LOPO Preset 6 / 7: Tighter / Wider $\tau_0$ | Not selected | 2/4/0.31; $\tau_0$ = 0.20 / 0.28 | Perturbs dynamic rejection intercept |

*Note:* Remaining fixed ITA weights across all presets are $w_{\mathrm{sal}}=0.17$, $w_{\mathrm{edge}}=0.17$, and rejection slope $0.72$. Fixed random seeds are COLMAP 17, primary axis 58051, target normalization 793, and TJR 792/793/794.

---

## Supplementary Table 2. Complete 24-arm ($2^3$ factorial × 3 dates) short-budget loss ablation on BFS

Binary arm code `AZS` toggles silhouette opacity loss $A$ ($L_\alpha$), depth supervision $Z$ ($L_z$), and asymmetric scale regularization $S$ ($L_\sigma$) over a 600-step short budget from identical warm-start clouds. Full-budget OpenMVS and GeoReg-3DGS baselines on the same shared stations are shown for reference.

| Date (stations $N$) | Arm (`AZS`) | Strict passed / $N$ | Strict pass rate (%) | Stem-to-surface median (mm) | Stem-to-surface P95 (mm) | 1 mm petiole / stalk recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2025-06-12 ($N=86$) | OpenMVS ref. | 16/86 | 18.60 | 0.427 | 0.982 | 99.55 |
| 2025-06-12 ($N=86$) | GeoReg-3DGS full | 46/86 | 53.49 | 0.261 | 0.561 | 100.00 |
| 2025-06-12 ($N=86$) | `000` | **68/86** | **79.07** | 0.262 | 0.519 | 100.00 |
| 2025-06-12 ($N=86$) | `001` | **68/86** | **79.07** | **0.261** | **0.517** | 100.00 |
| 2025-06-12 ($N=86$) | `010` | 49/86 | 56.98 | 0.265 | 0.546 | 100.00 |
| 2025-06-12 ($N=86$) | `011` | 49/86 | 56.98 | 0.265 | 0.546 | 100.00 |
| 2025-06-12 ($N=86$) | `100` | 45/86 | 52.33 | 0.272 | 0.684 | 100.00 |
| 2025-06-12 ($N=86$) | `101` | 43/86 | 50.00 | 0.270 | 0.674 | 100.00 |
| 2025-06-12 ($N=86$) | `110` | 41/86 | 47.67 | **0.261** | 0.557 | 100.00 |
| 2025-06-12 ($N=86$) | `111` | 41/86 | 47.67 | **0.261** | 0.557 | 100.00 |
| 2025-06-24 ($N=91$) | OpenMVS ref. | 23/91 | 25.27 | 0.465 | 1.040 | 98.70 |
| 2025-06-24 ($N=91$) | GeoReg-3DGS full | 81/91 | 89.01 | 0.253 | 0.437 | 100.00 |
| 2025-06-24 ($N=91$) | `000` | 76/91 | 83.52 | 0.277 | 0.549 | 97.20 |
| 2025-06-24 ($N=91$) | `001` | 76/91 | 83.52 | 0.277 | 0.544 | 97.70 |
| 2025-06-24 ($N=91$) | `010` | **85/91** | **93.41** | 0.268 | 0.512 | **100.00** |
| 2025-06-24 ($N=91$) | `011` | 83/91 | 91.21 | 0.268 | 0.510 | **100.00** |
| 2025-06-24 ($N=91$) | `100` | 67/91 | 73.63 | **0.253** | 1.000 | 94.11 |
| 2025-06-24 ($N=91$) | `101` | 68/91 | 74.73 | **0.253** | 0.996 | 93.49 |
| 2025-06-24 ($N=91$) | `110` | 79/91 | 86.81 | 0.257 | **0.473** | **100.00** |
| 2025-06-24 ($N=91$) | `111` | 79/91 | 86.81 | 0.257 | **0.473** | **100.00** |
| 2025-07-21 ($N=258$) | OpenMVS ref. | 0/258 | 0.00 | 1.864 | 6.106 | 8.62 |
| 2025-07-21 ($N=258$) | GeoReg-3DGS full | 27/258 | 10.47 | 1.047 | 3.739 | 28.66 |
| 2025-07-21 ($N=258$) | `000` | 23/258 | 8.91 | 1.037 | 5.345 | 22.75 |
| 2025-07-21 ($N=258$) | `001` | 26/258 | 10.08 | 1.032 | 5.286 | 25.17 |
| 2025-07-21 ($N=258$) | `010` | 28/258 | 10.85 | **0.909** | **3.709** | 25.73 |
| 2025-07-21 ($N=258$) | `011` | 25/258 | 9.69 | 0.914 | 3.742 | 24.72 |
| 2025-07-21 ($N=258$) | `100` | 18/258 | 6.98 | 1.310 | 4.613 | 27.35 |
| 2025-07-21 ($N=258$) | `101` | 14/258 | 5.43 | 1.313 | 5.128 | 30.12 |
| 2025-07-21 ($N=258$) | `110` | 36/258 | 13.95 | 1.002 | 3.837 | 29.52 |
| 2025-07-21 ($N=258$) | `111` | **39/258** | **15.12** | 1.008 | 3.786 | **30.75** |

*Note:* Data extracted directly from `bfs_1450_shared_stations_by_day.csv`. Every $2^3$ arm (`000` through `111`) is reported transparently so main effects of $A$, $Z$, and $S$ can be verified directly. Bold marks the best value among the eight 600-step factorial arms per date.

---

## Supplementary Table 3. Complete TomatoWUR v3 formal repair evaluation ($N = 95$, 14 plants) and non-uniform axial growth slip summary

### Supplementary Table 3a. Complete TomatoWUR v3 formal repair evaluation

| Method | Measured / 95 (%) | Full MAE (mm) | Full RMSE (mm) | Full signed bias (mm) | Common $n$ vs. PCC | Paired $\Delta$MAE (PCC − method, mm) | Plant-clustered Bootstrap 95% CI (mm) | Plants improved / worsened |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `WUR_Edge_Chord` (single parent–child edge) | 95/95 (100.0%) | 43.953 | 49.699 | −43.904 | 82 | −41.618 | [−46.271, −36.748] | 14 / 0 |
| `Attachment_Chord_D` (endpoint chord) | 95/95 (100.0%) | **3.242** | 4.839 | −1.482 | 82 | +0.071 | [−0.328, +0.531] | 6 / 8 |
| `Published_Skeleton_Path` (repaired skeleton) | 95/95 (100.0%) | 3.247 | **4.824** | −1.401 | 82 | +0.068 | [−0.313, +0.511] | 6 / 8 |
| `PC_TreeQSM_Stem` (TreeQSM 2.4.1) | 95/95 (100.0%) | 3.371 | 5.076 | −0.228 | 82 | +0.215 | [−0.038, +0.492] | 5 / 9 |
| `PC_Independent_Spline` (no azimuth balance) | 76/95 (80.0%) | 3.792 | 5.130 | +0.774 | 76 | **−0.196** | **[−0.318, −0.068]** | **11 / 3** (49/76 seg.) |
| `PC_Azimuth_Balanced` | 82/95 (86.3%) | 3.562 | 4.944 | **+0.030** | 82 | 0.000 | [0.000, 0.000] | Identical 95/95 |
| **`PC_PCC_SingleDate` (single-date PCC)** | 82/95 (86.3%) | 3.562 | 4.944 | **+0.030** | 82 | — | — | Reference arm |
| Control: `PCC_line_fixed_scale` (straight init.) | 73/95 (76.8%) | 3.612 | 5.065 | −0.091 | 73 | +0.020 | [−0.032, +0.069] | Skeleton +9 segments |
| Control: `PCC_line_adaptive` (straight init.) | 71/95 (74.7%) | 3.553 | 5.046 | −0.278 | 71 | +0.012 | [−0.048, +0.066] | Skeleton +11 segments |

*Note:* Repaired skeletons across all 95 segments have median arc–chord excess 0.047 mm and maximum 0.888 mm (0/95 exceeding 1 mm). Excluding the 24 pilot internodes, `PC_PCC_SingleDate` maintains a consistent improvement over `PC_Independent_Spline` across the remaining 54 shared segments (MAE 3.128 vs. 3.374 mm, $\Delta = -0.246\text{ mm}$, 95% CI [−0.424, −0.073] mm, 12/14 plants improved). Among the 13 abstained segments, 11 failed gap gating due to one-sided circumferential voids (112/204 stations rejected for angular deficit, 3 for center instability) and 2 ultra-short segments left zero internal stations after transition zones.

### Supplementary Table 3b. Non-uniform axial growth simulation decoupling geometric fitting error from tissue material slip (108 cases per gradient, 432 runs total)

| Axial growth gradient (Fig. 1d code) | Full-length runs ($n=27$) material slip (mm) | Full-length total MAE (mm) | Partial-interval runs ($n=81$) geometric fit error (mm) | Partial-interval tissue material slip (mm) | Extrapolation verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Uniform growth (G0) | 0.000 | 0.00017 | 0.0245 | 0.000 | Safe only when uniform known |
| Linear axial gradient (G1) | 0.000 | 0.00017 | 0.0245 | 0.400 | Partial extrapolation prohibited |
| Basal-half fixed (G3) | 0.000 | 0.00017 | 0.0245 | 0.766 | Partial extrapolation prohibited |
| Basal-three-quarters fixed (G4) | 0.000 | 0.00017 | 0.0245 | 1.119 | Partial extrapolation prohibited |

---

## Supplementary Table 4. External cross-date leaf association generalization and skip-scan stress tests on Pheno4D (7 plants, 70 windows)

| External Pheno4D association method | Correct (/755) | Plant-equal Precision | Plant-equal Recall | Plant-equal F1 | Skip-scan pooled F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Nearest-neighbor gating | 267/755 | 0.362 | 0.361 | 0.362 | 0.247 |
| Hungarian nearest neighbor | 356/755 | 0.500 | 0.473 | 0.486 | 0.326 |
| GrowSplat-Reg* (rigid adaptation) | 361/755 | 0.504 | 0.474 | 0.488 | 0.271 |
| Order-preserving matching | 365/755 | 0.513 | 0.480 | 0.496 | 0.349 |
| Local shape matching | 437/755 | 0.605 | 0.570 | 0.587 | **0.431** |
| Historical trajectory matching | **451/755** | **0.623** | 0.587 | **0.604** | 0.418 |
| TrackPlant3D-Adapt* (non-rigid adaptation) | 450/755 | 0.612 | **0.597** | **0.604** | 0.386 |
| **ITA-Leaf (rooted partial-order MILP)** | 442/755 | 0.614 | 0.579 | 0.596 | 0.404 |

*Note:* Asterisks denote literature baselines adapted strictly at the association step over identical shuffled candidates at a 45 mm gate; primary metrics report seven-plant macro averages and skip-scan stress reports pooled micro-F1. On the 729-link clean subset, ITA-Leaf attains 0.607 plant-equal F1.

---

## Supplementary Table 5. Local junction refinement (TJR) localization ablations, exact per-seed records, and compute comparison on BFS

### Supplementary Table 5a. Three-seed exact records (5 decimals) and seed-792 component ablations

| Experimental group | Seed / Scope | Matched (/69) | All-date MAE (mm) | 37 active-point MAE (mm) | Downstream ITA-Full node / edge F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| GeoReg-Base (no refinement) | 792 (frozen) | 63 | 5.86071 | 2.95499 | 0.2083 / 0.0625 |
| Local image-only fine-tuning | 792 | 63 | 5.86071 | 2.95499 | 0.2083 / 0.0625 |
| TJR-Single | 792 / 793 / 794 | 62 / 62 / 63 | 6.34888 / 5.39312 / 5.94641 | 2.66098 / 2.69132 / 2.94485 | 0.2041/0.0000; 0.2449/0.0625; 0.2400/0.0625 |
| **TJR-Single (3-seed mean ± SD)** | 3 seeds | 62–63 | 5.896 ± 0.480 | **2.766 ± 0.156** | 0.2297 / 0.0417 |
| TJR-Temporal | 792 / 793 / 794 | 64 / 64 / 64 | 5.87260 / 5.74879 / 5.80934 | 2.97715 / 2.74626 / 2.85919 | 0.3529/0.1212; 0.2400/0.0625; 0.3529/0.1212 |
| **TJR-Temporal (3-seed mean ± SD)** | 3 seeds | **64** | **5.810 ± 0.062** | 2.861 ± 0.115 | **0.3153 / 0.1016** |
| TJR-Mirror control | 792 / 793 / 794 | 63 / 63 / 63 | 5.86214 / 5.93708 / 5.81870 | 2.95765 / 3.09741 / 2.87665 | 0.2692/0.0606; 0.3200/0.1212; 0.2800/0.1212 |
| Ablation: Without temporal prior ($-L_t$) | Seed 792 | 63 | 5.856 | 2.947 | 0.3137 / 0.1212 |
| Ablation: Without repulsion ($-L_{\mathrm{rep}}$) | Seed 792 | **64** | **5.708** | **2.670** | 0.3774 / **0.1765** |
| Ablation: Without depth support ($-L_v$) | Seed 792 | 63 | 5.875 | 2.981 | 0.2449 / 0.0625 |
| Ablation: Single-branch degradation | Seed 792 | 63 | 5.924 | 3.074 | **0.4074** / 0.1212 |
| Ablation: Restored 2D ridge term | Seed 792 | **64** | 5.796 | 2.835 | 0.2041 / 0.0625 |

### Supplementary Table 5b. Four-date 2,000-step equal-step serial continuation runtime and peak memory on BFS (2025)

| BFS Date | Local sphere time (s) | Whole-plant time (s) | Time saved | Local peak memory (MiB) | Whole-plant peak memory (MiB) | Memory reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 06-12 | **288.3** | 581.4 | 50.4% | **1,873.7** | 2,593.7 | 27.8% |
| 06-17 | **269.2** | 552.6 | 51.3% | **865.7** | 1,521.7 | 43.1% |
| 06-20 | **290.0** | 775.5 | 62.6% | **977.7** | 1,777.7 | 45.0% |
| 06-26 | **389.3** | 951.4 | 59.1% | **1,153.7** | 1,849.7 | 37.6% |
| **Serial total (range)** | **1,236.7 (20.6 min)** | 2,860.8 (47.7 min) | **56.8%** | **865.7–1,873.7** | 1,521.7–2,593.7 | **27.8%–45.0%** |

---

## Supplementary Table 6. Fixed-denominator six-stage sequential failure attribution ($N = 52$), BFS conditional diagnostics (Q0–Q5), learned front-end exploration (P3–P4), and module-combination summary

| Evaluation stream / Diagnostic arm (Fig. 7c code) | Evaluation pool ($N$) | L1–L2 | L3 blocked | L4 blocked | L5 blocked | L6 error | Pass all | Reading MAE (mm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Automated attribution: GeoReg-3DGS primary (Auto B2) | 52 metric-chord | 8 (2+6) | 44 (84.6%) | 0 | 0 | 0 | 0 | — |
| Automated attribution: OpenMVS reference (B1) | 52 metric-chord | 8 (2+6) | 42 (80.8%) | 1 | 0 | 0 | **1** | 0.556 |
| BFS conditional (Q0): Geometry-only baseline | 25 chord / 9 path | 0 / 0 | 25 / 9 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — |
| BFS conditional (Q1): Automatic nodes + ref. ID | 25 chord / 9 path | 0 / 0 | 23 / 8 | 0 / 0 | 0 / 0 | 0 / 1 | 2 / 0 | 0.661 / 4.691 |
| BFS conditional (Q2): Public stem–petiole + ITA | 25 chord / 9 path | 0 / 0 | 24 / 9 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0.047 / — |
| BFS conditional (Q3): Public junction semantics + ITA | 25 chord / 9 path | 0 / 0 | **3 / 0** | **17 / 6** | 0 / 2 | 0 / 1 | **5 / 0** | 0.112 / 5.316 |
| BFS conditional (Q4): Exact endpoints & ID + PCC | 25 chord / 9 path | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 5** | 0 / 1 | 25 / **3** | 0.000 / **1.697** |
| BFS conditional (Q5): Exact endpoints + local-axis re-est. | 9 path | 0 | 0 | 0 | **5** | 1 | **3** | **1.449** |
| Learned fusion front-end + monotonic order (P3, BFS) | 25 chord (L2DO) | 0 | 21 | 1 | 0 | 0 | **3** (1 false) | 0.892 |
| Pure learned front-end + monotonic order (P3, BFS) | 25 chord / 9 path (L2DO) | 0 / 0 | 23 / 9 | **0** / 0 | 0 / 0 | 0 / 0 | **2 / 0** (0 false) | **0.492** / — |
| Pure learned front-end + ITA (P3, BFS) | 25 chord (L2DO) | 0 | 23 | 2 | 0 | 0 | 0 | — |
| Frozen learned front-end transfer (P4, CH / CH+BBH) | 27 chord / 13 path | 8 / 8 | 19 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | — |

*Note:* All rows apply the 2.5 mm primary tolerance and log each pair once at its first failure stage; conditional diagnostics isolate barrier layers and are never pooled into automated coverage. Across the 8-configuration module matrix spanning 3 plants × 2 tolerances = 48 planned cells (Supplementary Fig. 2), 32 execute completely and 16 held-out TJR cells are blocked by entry gating; all 32 executed cells yield 0 full-length automatic arc-length coverage, while on BFS at 2.5 mm adding ITA and seed-792 TJR raises automated direct-edge F1 sequentially from 0 to 0.0625 and 0.1212 with 1 qualified metric-chord reading.

---

## Supplementary Algorithm 1. Rooted partial-order joint node–internode topological association (ITA)

```text
Input: Rooted stem graphs G1, G2; day gap d; trajectory history H; weights and margin threshold γ.
Output: Node matches MV, direct/composite edge matches ME, disambiguation margins {μ}, rejection reasons.
1. Estimate scale-free 2D rigid alignment on lower overlapping main stem; return ∅ if axial fit fails;
2. Check petiole azimuth concentration, select rigid/no-yaw/relative mode, and fit piecewise map f(h);
3. Prune cross-order and opposite-azimuth pairs; retain cij < τij and bef < 0 via Eqs. (3)–(4);
4. Construct rooted ancestral conflict set C, elementary-edge sets B(·), and interior weak-node exclusions int(·);
5. Solve Eq. (5) via SciPy milp to obtain optimal assignment (x*, y*) and objective J*;
6. Temporarily forbid each chosen node and edge to re-solve margin μ; admit only double-passing matches;
7. Query H for skip-date recovery only when flanking anchors and both margins satisfy admission gates;
8. return (MV, ME, {μ}) and rejection reasons.
```

---

## Supplementary Figures

![Supplementary Fig. 1](../../../正文图/图7/V2/Fig7_tjr_localization_cost_v2.png)

**Supplementary Fig. 1.** Local 15 mm spherical junction refinement (TJR) convergence visual, three-seed localization and component ablations, zero-elongation mismatch drift suppression, and four-date equal-step continuation runtime/memory comparison on development plant BFS.

![Supplementary Fig. 2](../../../正文图/图9/V2/Fig9_module_landscape_cost_v2.png)

**Supplementary Fig. 2.** System-level 48-cell module-combination execution landscape across all three plants and two tolerances, alongside per-stage and per-module compute profiling across 4,436 execution logs on an Apple M5 workstation (24 GiB unified memory).
