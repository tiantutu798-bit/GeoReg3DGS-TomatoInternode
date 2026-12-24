# GeoReg3DGS-TomatoInternode

**Decoupling bending from elongation in occluded tomato stems: geometry-regularized 3D Gaussian splatting and bottleneck diagnostics**

> **Target Journal**: *Agriculture Communications* (Elsevier / Beijing Academy of Agriculture and Forestry Sciences) — Research Data Policy **Option E** (Public Peer-Reviewable Deposit)  
> **Authors**: Jiadong Tian<sup>1</sup>, Ruixi Wang<sup>1</sup>, Jian Fang<sup>1</sup>, Dandan Zhou, Jiayu Mao, Yane Duan<sup>*</sup>, Nengfu Xie<sup>*</sup>  
> **Corresponding Contacts**: `20027712@bua.edu.cn` (Y. Duan); `xienengfu@caas.cn` (N. Xie)

---

## 1. Core Code Modules (`src/`)

To ensure clarity and direct auditability during peer review, the source tree is organized into **four core algorithmic modules** corresponding directly to the framework in the manuscript:

| Core Module | Directory & Key Files | Manuscript Role & Equations |
| :--- | :--- | :--- |
| **1. Front-end Thin-Stem Reconstruction** | `src/01_georeg_3dgs_frontend/`<br>• `georeg_3dgs_train_and_fusion.py`<br>• `geostem_graph_axis_and_axils.py` | Depth- and asymmetric-scale-regularized 3D Gaussian splatting (GeoReg-3DGS, Eq. 2), 24-sector azimuth-decoupled surface fusion, and rooted stem-graph parsing (GeoStem-Graph). |
| **2. Rooted Partial-Order Association (ITA)** | `src/02_ita_rooted_association/`<br>• `ita_rooted_partial_order_milp.py`<br>• `ita_common_and_alignment.py` | Scale-free 2D rigid lower-stem alignment, piecewise-linear height mapping, SciPy MILP solver (Eqs. 3–5), and forbidden re-solve disambiguation margins (Supplementary Algorithm 1). |
| **3. Local Refinement (TJR) & Centerline Decoupling (PCC)** | `src/03_tjr_and_pcc_decoupling/`<br>• `tjr_local_sphere_losses.py`<br>• `pcc_paired_centerline_decoupling.py` | Optional 15 mm local spherical junction refinement (Eqs. 6–8) and common-visible-interval Paired Centerline Comparison with eight-sector balanced fitting, three-state gating, and exact arc–chord decomposition (Eqs. 9–12). |
| **4. Six-Stage Attribution & External Audit** | `src/04_attribution_and_tomatowur_audit/`<br>• `six_stage_failure_attribution.py`<br>• `tomatowur_95internodes_repair_eval.py` | Fixed-denominator L1–L6 sequential failure attribution, tolerance/scale sweeps, and formal repair & plant-clustered Bootstrap validation on external static TomatoWUR v3 (14 plants, 95 main-stem internodes). |

---

## 2. Repository Structure & Manuscript Traceability

```text
├── src/                                  # 4 core algorithmic modules (8 clean, path-sanitized Python files)
│   ├── 01_georeg_3dgs_frontend/
│   ├── 02_ita_rooted_association/
│   ├── 03_tjr_and_pcc_decoupling/
│   └── 04_attribution_and_tomatowur_audit/
├── reference_ledger/                     # 127-pair cross-date adjudication ledger & leak-free azimuthal splits (>8°)
├── configs/                              # Frozen experimental protocols, 3-fold LOPO splits & 7 presets
├── summary_tables/
│   ├── main_tables/                      # Authoritative frozen CSVs for Table 1, Figs. 2–3, 5–7 & Supplementary Tables 1–2, 4–6
│   ├── deepened_ablations/               # 1,450 fixed stations, 24-arm loss ablation, fair 2^3 PCC & 432 non-uniform growth runs
│   └── tomatowur_v3_95internodes/        # Repaired external static TomatoWUR v3 (14 plants, 95 internodes) for Table 2, Fig. 4 & Supplementary Table 3
├── supplementary/
│   └── Supplementary_Material_AGRCOM_EN.md  # Full Supplementary Tables 1–6 & Supplementary Algorithm 1
├── DATA_AVAILABILITY_CHECKLIST.md        # Option E peer-review data availability checklist
├── CITATION.cff                          # Machine-readable citation metadata
└── LICENSE                               # MIT License (code) / CC BY 4.0 (derived tables & ledgers)
```

### Exact Manuscript-to-Artifact Traceability

| Manuscript Item | Authoritative Frozen Artifact(s) |
| :--- | :--- |
| **Fig. 2 & Supplementary Table 1** (Datasets, azimuthal isolation, 34-to-27 pairing, four-tier screening) | `reference_ledger/eligible_pairs_detailed_v3_4.csv`, `reference_ledger/azimuthal_view_isolation_splits.csv`, `reference_ledger/calibration_input_42_dates.csv` |
| **Table 1, Fig. 3 & Supplementary Table 2** (GeoReg-3DGS vs. OpenMVS/2DGS/Raw-3DGS, 1,450 fixed stations, 24-arm ablation, sparse recalibration) | `summary_tables/main_tables/reference_surface_error_fold*.csv`, `summary_tables/main_tables/appearance_depth_thin_stem.csv`, `summary_tables/main_tables/sparse_view_by_arm.csv`, `summary_tables/deepened_ablations/bfs_1450_shared_stations_by_day.csv`, `summary_tables/deepened_ablations/loss_factorial_summary.json` |
| **Table 2, Figs. 4–5 & Supplementary Table 3** (Repaired TomatoWUR 95 internodes, analytic helix, fair $2^3$ ablation, non-uniform slip G0–G4, BFS given-endpoint progression) | `summary_tables/tomatowur_v3_95internodes/summary.csv`, `summary_tables/tomatowur_v3_95internodes/paired.csv`, `summary_tables/deepened_ablations/pcc_fair_factorial_*.csv`, `summary_tables/deepened_ablations/nonuniform_growth_*.csv`, `summary_tables/deepened_ablations/given_endpoint_22_by_branch.csv` |
| **Fig. 6 & Supplementary Table 4** (Pheno4D cross-date association, dropout/skip stress, 9 wrong-identity controls) | `summary_tables/main_tables/table5_e5_external_validation.csv`, `summary_tables/main_tables/pheno4d_stress_tests.csv`, `summary_tables/main_tables/ita_wrong_identity_controls.csv` |
| **Supplementary Table 5 & Supplementary Fig. 1** (TJR 3-seed localization, zero-elongation drift, 4-date runtime/memory) | `summary_tables/main_tables/tjr_per_seed_comparison.csv`, `summary_tables/main_tables/tjr_equal_step_resource_runs.csv`, `summary_tables/main_tables/tjr_zero_elongation_shift_trials.csv` |
| **Fig. 7, Supplementary Table 6 & Supplementary Fig. 2** (Fixed-denominator L1–L6 attribution, tolerance/scale sweeps, BFS conditional ladder, 48-cell matrix & workstation compute) | `summary_tables/main_tables/failure_attribution_waterfall.csv`, `summary_tables/main_tables/tolerance_sensitivity.csv`, `summary_tables/main_tables/scale_perturbation_sensitivity.csv`, `summary_tables/deepened_ablations/bfs_Q0_Q5_conditional_ladder.csv`, `summary_tables/main_tables/module_combinations_48cells.csv`, `summary_tables/main_tables/e9_stage_summary.csv` |

---

## 3. Third-Party Public Datasets (Not Redistributed)

Raw RGB images, raw point clouds, and original public organ labels belong to their respective authors and are cited rather than redistributed:

| Dataset | Scope Used | Official Data Paper & DOI |
| :--- | :--- | :--- |
| **TomatoPGT v1.0** | 3 plants (`CH`, `BBH`, `BFS`), 42 dates, 2,813 RGB images, 40 structure graphs | Nethala et al. (2026), *Data Brief* 66, 112642 — https://doi.org/10.1016/j.dib.2026.112642 |
| **TomatoWUR v3** | 14 mature tomato plants, 95 repaired static main-stem internodes, 210 views | van Marrewijk et al. (2025), *Data Brief* 61, 111852 — https://doi.org/10.1016/j.dib.2025.111852 |
| **Pheno4D** | 7 tomato plants (`T01–T07`), 77 dates, 70 windows, 755 leaf links (729 clean) | Schunck et al. (2021), *PLoS One* 16(8), e0256340 — https://doi.org/10.1371/journal.pone.0256340 |

---

## 4. Environment & Usage

- **Tested Software Stack**: Python 3.12, PyTorch (Metal/MPS or CUDA), `gsplat`, SciPy (`scipy.optimize.milp`), NumPy, scikit-learn, OpenCV, Pillow, COLMAP 4.2.1, OpenMVS 2.4.0, SAM 2, TreeQSM 2.4.1 (`octave-cli`).
- **Path Configuration**: Set `TOMATO_WORKSPACE_ROOT` to your local dataset directory containing the downloaded third-party archives before executing scripts under `src/`.

## 5. License

- Source code (`src/`): **MIT License**
- Derived reference ledgers, frozen configurations, and summary tables (`reference_ledger/`, `configs/`, `summary_tables/`, `supplementary/`): **CC BY 4.0**
