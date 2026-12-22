# Geometry-Regularized 3D Gaussian Splatting and Topological Decoupling for Dynamic Tomato Internode Measurement and Measurability Diagnostics

> **Official Code, Frozen Protocols, Cross-Date Reference Ledgers, Summary Tables, and Figure Scripts**  
> Prepared for submission to ***Computers and Electronics in Agriculture*** (Elsevier) — Research Data Policy **Option C**

**Authors:** Jiadong Tian<sup>a,1</sup>, Ruixi Wang<sup>a,1</sup>, Jian Fang<sup>a,1</sup>, Dandan Zhou<sup>a</sup>, Jiayu Mao<sup>a</sup>, Yane Duan<sup>a,*</sup>, Nengfu Xie<sup>b,*</sup>  
<sup>a</sup> College of Intelligent Science and Engineering, Beijing University of Agriculture, Beijing 102206, China  
<sup>b</sup> Agricultural Information Institute, Chinese Academy of Agricultural Sciences, Beijing 100081, China  
<sup>1</sup> These authors contributed equally to this work.  
<sup>*</sup> Corresponding authors: Yane Duan (`20027712@bua.edu.cn`), Nengfu Xie (`xienengfu@caas.cn`)

---

## 1. Framework Overview

This repository hosts all reproducible code, frozen experimental protocols, derived cross-date reference ledgers, authoritative summary CSV tables, and publication figure-generation scripts supporting our study on dynamic tomato (*Solanum lycopersicum* L.) main-stem internode elongation measurement and dense-canopy measurability diagnostics:

1. **Front-end metric thin-stem recovery (`src/frontend/`)**:
   - `GeoStem-Mask`: Three-stage geometry-guided thin-stem foreground segmentation.
   - `GeoReg-3DGS`: Depth- and scale-regularized 3D Gaussian splatting with 24-sector azimuth-decoupled thin-stem surface fusion.
   - `GeoStem-Graph`: Curvature-constrained main-stem axis parsing, dual-trunk bifurcation detection, and dual-domain axil back-projection.
2. **Three-stage causally decoupled back-end (`src/backend/`)**:
   - **Stage 1 — `ITA`**: Rooted partial-order mixed-integer linear program (MILP) jointly inferring persistent node identity and directly adjacent internode edges with forbidden re-solve disambiguation margins.
   - **Stage 2 — `TJR`**: 15 mm local spherical Gaussian refinement with bidirectional stem–petiole convergence, competing-axil repulsion, multi-view depth support, and a 1.5 mm zero-gradient temporal tolerance band.
   - **Stage 3 — `PCC`**: Common-visible-interval paired cubic B-spline centerline fitting with eight-sector circumferential coverage gating, half-sample center stability checks, and exact arc–chord decomposition ($\Delta S = \Delta D + \Delta Q$).
3. **Fixed-denominator six-stage failure attribution & deepened ablations (`src/evaluation/`, `src/deepened_diagnostics/`)**:
   - Fixed-denominator `L1–L6` sequential first-failure attribution eliminating survivor bias.
   - 1,450 shared fixed internal cross-sections, 24-arm $2^3$ internal loss factorial ablation, fair $2^3$ PCC factorial ablation, 108-case non-uniform axial growth simulation, conditional recoverability ladder (`Q0–Q5`), and frozen cross-plant transfer of a lightweight learned front-end.

---

## 2. Public Third-Party Datasets (Not Redistributed)

All raw multi-view RGB images, third-party point clouds, and original public organ annotations remain the property of their respective authors and are **not redistributed** in this repository. Please obtain them directly from the official publications:

| Dataset | Role in Study | Subset Used | Official Data Paper & DOI |
| :--- | :--- | :--- | :--- |
| **TomatoPGT v1.0** | Primary multi-date reconstruction, cross-date tracking, and six-stage attribution | 3 plants (`CH`, `BBH`, `BFS`), 42 dates, 2,813 RGB images, 40 structure graphs | Nethala et al. (2026), *Data in Brief* 66, 112642 — [10.1016/j.dib.2026.112642](https://doi.org/10.1016/j.dib.2026.112642) |
| **TomatoWUR v3** | External static high-curvature main-stem benchmark and length-definition comparison | 13 plants, 47 zero-order main-stem internodes | van Marrewijk et al. (2025b), *Data in Brief* 61, 111852 — [10.1016/j.dib.2025.111852](https://doi.org/10.1016/j.dib.2025.111852) |
| **Pheno4D** | External given-leaf-instance cross-date organ association and dropout/skip stress tests | 7 tomato plants (`T01–T07`), 77 dates, 70 windows, 755 leaf links (729 clean) | Schunck et al. (2021), *PLOS ONE* 16(8), e0256340 — [10.1371/journal.pone.0256340](https://doi.org/10.1371/journal.pone.0256340) |

---

## 3. Repository Layout & Manuscript Traceability

```text
├── configs/                         # Frozen protocols, 3-fold LOPO splits, 7 hyperparameter presets, random seeds
├── reference_ledger/                # Derived cross-date adjudication ledger & leak-free azimuthal view splits
├── src/
│   ├── frontend/                    # GeoStem-Mask, GeoReg-3DGS, GeoStem-Graph, pose & metric scaling
│   ├── backend/                     # ITA (SciPy MILP), TJR (15 mm local sphere), PCC (paired cubic B-spline)
│   ├── evaluation/                  # E1–E9 protocols, external validation, L1–L6 attribution & compute ledger
│   └── deepened_diagnostics/        # 1,450 fixed sections, 2^3 ablations, 108 non-uniform growth, Q0–Q5, ExtraTrees transfer
├── summary_tables/
│   ├── main_tables/                 # Authoritative frozen CSVs reproducing Tables 1–7 and Figs. 2–9
│   └── deepened_ablations/          # Authoritative frozen CSVs/JSONs for deepened mechanistic ablations & Q0–Q5
├── figures/                         # Publication figure scripts (Figs. 1–9 + Graphical Abstract)
├── supplementary/                   # Reference tables of physical thresholds, LOPO presets, and 5-decimal per-seed records
├── CITATION.cff                     # Machine-readable citation metadata
├── DATA_AVAILABILITY_CHECKLIST.md   # FAIR & Elsevier Option C compliance ledger
└── LICENSE                          # MIT (code) / CC BY 4.0 (derived ledgers & summary tables)
```

### Direct Traceability to Manuscript Tables & Figures

| Manuscript Item | Authoritative Frozen Artifact(s) in This Repository |
| :--- | :--- |
| **Table 1 & Fig. 2** (Datasets, view isolation, four-tier eligibility) | `reference_ledger/eligible_pairs_detailed_v3_4.csv`, `reference_ledger/azimuthal_view_isolation_splits.csv`, `reference_ledger/calibration_input_42_dates.csv`, `summary_tables/main_tables/table1_data_screening_and_coverage.csv` |
| **Table 2 & Fig. 3** (GeoReg-3DGS geometry, 1,450 fixed stations, $2^3$ loss ablation, sparse recalibration) | `summary_tables/main_tables/reference_surface_error_fold*.csv`, `summary_tables/main_tables/appearance_depth_thin_stem.csv`, `summary_tables/main_tables/sparse_view_by_arm.csv`, `summary_tables/deepened_ablations/bfs_1450_shared_stations_by_day.csv`, `summary_tables/deepened_ablations/bfs_loss_factorial_detector_response.csv` |
| **Table 3 & Figs. 4–5** (TomatoWUR bending, analytic helix, fair $2^3$ ablation, 108 non-uniform growth, given-endpoint BFS) | `summary_tables/main_tables/tomatowur_47_internodes.csv`, `summary_tables/deepened_ablations/pcc_fair_factorial_*.csv`, `summary_tables/deepened_ablations/nonuniform_growth_*.csv`, `summary_tables/deepened_ablations/given_endpoint_22_by_branch.csv` |
| **Table 4 & Fig. 6** (Pheno4D association, skip-date stress, wrong-identity controls, BFS candidates) | `summary_tables/main_tables/table5_e5_external_validation.csv`, `summary_tables/main_tables/pheno4d_stress_tests.csv`, `summary_tables/main_tables/ita_wrong_identity_controls.csv`, `summary_tables/main_tables/table3_e2_cross_date_association.csv` |
| **Table 5 & Fig. 7** (TJR 3-seed localization, zero-elongation shift propagation, 4-date runtime/memory) | `summary_tables/main_tables/tjr_per_seed_comparison.csv`, `summary_tables/main_tables/tjr_equal_step_resource_runs.csv`, `summary_tables/main_tables/tjr_zero_elongation_shift_trials.csv`, `supplementary/Supplementary_Tables_S1_S2.md` |
| **Table 6 & Fig. 8** (Six-stage `L1–L6` attribution, tolerance/scale robustness, `Q0–Q5` ladder, learned transfer) | `summary_tables/main_tables/failure_attribution_waterfall.csv`, `summary_tables/main_tables/tolerance_sensitivity.csv`, `summary_tables/main_tables/scale_perturbation_sensitivity.csv`, `summary_tables/deepened_ablations/bfs_Q0_Q5_conditional_ladder.csv`, `summary_tables/deepened_ablations/bfs_learned_frontend_leave2dates_summary.json`, `summary_tables/deepened_ablations/heldout_frozen_transfer_summary.json` |
| **Table 7 & Fig. 9** (48-cell module matrix & 4,436-run single-workstation compute breakdown) | `summary_tables/main_tables/module_combinations_48cells.csv`, `summary_tables/main_tables/e9_stage_summary.csv`, `summary_tables/main_tables/e9_all_4436_runs.csv` |

---

## 4. Environment & Reproducibility Notes

- **Tested Environment**: Python 3.12, PyTorch, SciPy (`scipy.optimize.milp`), NumPy, scikit-learn, OpenCV, Pillow, Matplotlib 3.10+, COLMAP 4.2.1, OpenMVS 2.4.0, SAM 2 (`sam2`), TreeQSM 2.4.1 (`octave-cli`), `lpips`.
- **Self-Contained Module Resolution**: All 196 local Python modules across `src/frontend/`, `src/backend/`, `src/evaluation/`, and `src/deepened_diagnostics/` are included with zero missing local dependencies. Add the four source directories to `PYTHONPATH` before running any module:
  ```bash
  export PYTHONPATH="src/frontend:src/backend:src/evaluation:src/deepened_diagnostics:${PYTHONPATH:-}"
  ```
- **Path & Runtime Configuration**: All workstation-specific absolute paths have been removed and parameterized via environment variables (gracefully falling back to `sys.executable` or repository-relative paths): `TOMATO_EXP_ROOT` (workspace root), `TOOLS_ROOT`, `SAM2_ROOT` / `SAM2_PYTHON`, `MPSPLAT_ROOT` / `MPSPLAT_PYTHON`, `GEOMETRY_PYTHON`, `PLOT_PYTHON`, and `TREEQSM_INSTALL_DIR`. See `configs/paths.example.json` for dataset layout conventions.
- **Fixed Random Seeds**: COLMAP `17`, primary axis `58051`, target normalization `793`, TJR `792 / 793 / 794`, ExtraTrees learned front-end `792`.

---

## 5. Acknowledgments & Funding

This work was supported by the project "Agricultural Meteorological Data Collection and Processing" (Grant No. 202401054) and the project "Data Compliance and Security Protection Capability Research" (Grant No. (2024)00033). We thank the TomatoPGT, TomatoWUR, and Pheno4D teams for publicly releasing the multi-view tomato datasets used in this study, and the open-source community for maintaining COLMAP, OpenMVS, SAM 2, gsplat, TreeQSM, and SciPy.

---

## 6. License & Citation

- **Source code & plotting scripts**: MIT License (see [LICENSE](LICENSE)).
- **Derived cross-date reference ledgers, frozen configurations, and summary tables**: CC BY 4.0.
- **Third-party raw datasets**: Governed by the original licenses of TomatoPGT, TomatoWUR v3, and Pheno4D.

```bibtex
@article{Tian2026GeoReg3DGSTomatoInternode,
  title   = {Geometry-Regularized 3D Gaussian Splatting and Topological Decoupling for Dynamic Tomato Internode Measurement and Measurability Diagnostics},
  author  = {Tian, Jiadong and Wang, Ruixi and Fang, Jian and Zhou, Dandan and Mao, Jiayu and Duan, Yane and Xie, Nengfu},
  journal = {Computers and Electronics in Agriculture},
  year    = {2026},
  note    = {Manuscript submitted; code and reproducibility ledger available at https://github.com/tiantutu798-bit/GeoReg3DGS-TomatoInternode}
}
```
