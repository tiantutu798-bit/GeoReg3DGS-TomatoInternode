# Supplementary Material

**Manuscript Title:** Geometry-Regularized 3D Gaussian Splatting and Topological Decoupling for Dynamic Tomato Internode Measurement and Measurability Diagnostics

**Target Journal:** *Computers and Electronics in Agriculture* (Elsevier)

**Authors:** Jiadong Tian<sup>a,1</sup>, Ruixi Wang<sup>a,1</sup>, Jian Fang<sup>a,1</sup>, Dandan Zhou<sup>a</sup>, Jiayu Mao<sup>a</sup>, Yane Duan<sup>a,*</sup>, Nengfu Xie<sup>b,*</sup>

**Affiliations:** <sup>a</sup> College of Intelligent Science and Engineering, Beijing University of Agriculture, Beijing 102206, China; <sup>b</sup> Agricultural Information Institute, Chinese Academy of Agricultural Sciences, Beijing 100081, China

**Equal Contribution:** <sup>1</sup> These authors contributed equally to this work.

**Corresponding Authors:** Yane Duan (E-mail: 20027712@bua.edu.cn); Nengfu Xie (E-mail: xienengfu@caas.cn)

---

## Contents

- **Table S1.** Summary of core physical thresholds across the full pipeline (Part A) and seven frozen candidate hyperparameter configurations for three-fold leave-one-plant-out (LOPO) validation (Part B).
- **Table S2.** Complete per-seed results across three random seeds (792, 793, 794) for Topology-guided Junction Refinement (E3) on development plant BFS, retained to five decimal places for exact verification.

---

**Table S1.** Summary of core physical thresholds across the full pipeline and seven candidate hyperparameter configurations for three-fold leave-one-plant-out (LOPO) validation.

| Part A: Core physical and geometric threshold ledger | Module | Frozen value | Dimensionality and cross-diameter scaling guidance |
| :--- | :--- | :---: | :--- |
| Green-plant seed NMS radius / minimum connected component | GeoStem-Mask | 35 px / 180 px | Pixel dimension; scales linearly with the long-side image resolution |
| Basal thin-stem corridor step / core radius | GeoStem-Mask | 2.0 mm / 2.9 mm | Millimeter constant; recommended to scale proportionally with primary-stem radius $r_0$ (approx. $1.0r_0$–$1.5r_0$) |
| Three-point target fit residual / independent $P_D$–$P_E$ tolerance | Metric scaling check | $\le 1.0\text{ mm}$ / $32 \pm 1\text{ mm}$ | Millimeter constant; bound to physical calibration-board dimensions |
| Primitive scale penalty lower/upper bounds $\sigma_g^- / \sigma_g^+$ | GeoReg-3DGS | 0.95 mm / 3.0 mm | Millimeter constant; scales with $r_0$ and point-cloud spacing for thicker stems |
| Fused stem-like width / reprojection depth difference / voxel size | GeoReg-3DGS | 0.16–7.0 mm / 1.75 mm / 0.85 mm | Millimeter constant; adjust the stem-like upper bound to the maximum target stem diameter |
| Primary-axis slicing step / dual-stem bifurcation radius & minimum vertical span | GeoStem-Graph | 1.5 mm / 0.75–4.5 mm / 22 mm | Millimeter constant; radius band and spacing recommended to scale dimensionlessly with $r_0$ |
| 3D radial shells / 2D exterior neck back-projection band / competitive merge distances | GeoStem-Graph | 8 shells × 0.85 mm / $[1.1r, 2.3r]$ / 3.3 & 5.0 mm | Mixed dimensions; $[1.1r, 2.3r]$ is already dimensionless; merge distances scale with $r_0$ |
| Local refinement sphere radius / repulsion margin $m$ / zero-gradient band | TJR | 15 mm / 4.5 mm / 1.5 mm | Millimeter constant; local sphere must cover stem segments on both sides and the proximal petiole |
| Cross-section shell band / 8-sector gating / half-sample shift limit | PCC | $[0.38r_0, 1.65r_0]$ / $K\ge 5, g\le 150^\circ$ / 0.50 mm | Shell band and angle are dimensionless; shift limit scales with $r_0$ |
| Endpoint-to-axis deviation abstention / mid-section coverage / maximum gap | PCC | $>2.5\text{ mm}$ / $\ge 70\%$ / $\le 1.8\text{ mm}$ | Millimeter constant; scales by the radius ratio relative to 2 mm for mature thicker stems |

| Part B: Seven frozen hyperparameter configurations for three-fold LOPO | Changed params | Candidate corners / segments / margin | Height $w_h$ / horizontal $w_p$ | Azimuth quadratic $w_a$ / excess $w_b$ | Rejection intercept $\tau_0$ | Selected role in three-fold validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Base (`bfs_frozen`) | 0 | 2 / 4 / 0.31 | 0.65 / 0.19 | 0.13 / 0.17 | 0.24 | Fold 1 (test CH), Fold 3 (test BFS) |
| Conservative (`conservative`) | 3 | 3 / 5 / 0.26 | 0.65 / 0.19 | 0.13 / 0.17 | 0.24 | Not selected |
| High-recall (`recall`) | 2 | 2 / 3 / 0.37 | 0.65 / 0.19 | 0.13 / 0.17 | 0.24 | Not selected |
| Position-weighted (`position`) | 4 | 2 / 4 / 0.31 | 0.72 / 0.22 | 0.11 / 0.14 | 0.24 | Not selected |
| Orientation-weighted (`orientation`) | 4 | 2 / 4 / 0.31 | 0.58 / 0.16 | 0.15 / 0.20 | 0.24 | Fold 2 (test BBH) |
| Tighter rejection (`reject_tighter`) | 1 | 2 / 4 / 0.31 | 0.65 / 0.19 | 0.13 / 0.17 | 0.20 | Not selected |
| Wider rejection (`reject_wider`) | 1 | 2 / 4 / 0.31 | 0.65 / 0.19 | 0.13 / 0.17 | 0.28 | Not selected |

*Note:* Values in Part B are taken directly from the frozen protocol file `configs/stage6_lopo_protocol_v1.json`; all remaining weights stay fixed at $w_{\mathrm{sal}}=0.17$, $w_{\mathrm{edge}}=0.17$, and rejection slope $0.72$. Fixed random seeds across folds are COLMAP 17, primary axis 58051, target normalization 793, and TJR 792/793/794.

**Table S2.** Complete per-seed results across three random seeds for Topology-guided Junction Refinement (E3) on development plant BFS.

| Experimental group | Random seed | Matched nodes (/69) | All-date MAE (mm) | 37 active-point MAE (mm) | Downstream ITA-Full node F1 | Downstream ITA-Full direct-edge F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GeoReg-Base (T0) | 792 | 63 | 5.86071 | 2.95499 | 0.2083 | 0.0625 |
| LocImg-Only (T1) | 792 | 63 | 5.86071 | 2.95499 | 0.2083 | 0.0625 |
| TJR-Single (T2) | 792 | 62 | 6.34888 | 2.66098 | 0.2041 | 0.0000 |
| TJR-Single (T2) | 793 | 62 | 5.39312 | 2.69132 | 0.2449 | 0.0625 |
| TJR-Single (T2) | 794 | 63 | 5.94641 | 2.94485 | 0.2400 | 0.0625 |
| TJR-Temporal (T3) | 792 | 64 | 5.87260 | 2.97715 | 0.3529 | 0.1212 |
| TJR-Temporal (T3) | 793 | 64 | 5.74879 | 2.74626 | 0.2400 | 0.0625 |
| TJR-Temporal (T3) | 794 | 64 | 5.80934 | 2.85919 | 0.3529 | 0.1212 |
| TJR-Mirror (T4) | 792 | 63 | 5.86214 | 2.95765 | 0.2692 | 0.0606 |
| TJR-Mirror (T4) | 793 | 63 | 5.93708 | 3.09741 | 0.3200 | 0.1212 |
| TJR-Mirror (T4) | 794 | 63 | 5.81870 | 2.87665 | 0.2800 | 0.1212 |

*Note:* Values in this table are extracted directly from the original frozen file `t_group_comparison.csv` (retained to five decimal places for verification). The exact three-seed mean of T4 is 5.87264 / 2.97724 mm, which independently lies close to the exact single-run value of T3 seed 792 (5.87260 / 2.97715 mm) when rounded to three decimal places.
