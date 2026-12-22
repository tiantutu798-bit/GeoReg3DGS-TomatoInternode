# FAIR & Elsevier Research Data Option C Release Checklist

> **Manuscript**: *Geometry-Regularized 3D Gaussian Splatting and Topological Decoupling for Dynamic Tomato Internode Measurement and Measurability Diagnostics*  
> **Target Journal**: *Computers and Electronics in Agriculture* (Elsevier) — Research Data Policy **Option C**  
> **Official Repository**: https://github.com/tiantutu798-bit/GeoReg3DGS-TomatoInternode

## 1. Dataset & Artifact Access-Route Matrix

| Artifact Category | Repository Location | Access Route | Public Upload? | License / Action |
| :--- | :--- | :--- | :---: | :--- |
| **Raw TomatoPGT imagery, point clouds & structure graphs** | External third-party archive (42 dates, 2,813 RGB images) | Reused public source | No (not redistributed) | Cite Nethala et al. (2026), DOI `10.1016/j.dib.2026.112642` |
| **Raw TomatoWUR v3 point clouds, skeletons & ruler table** | External third-party archive (13 plants, 47 zero-order internodes) | Reused public source | No (not redistributed) | Cite van Marrewijk et al. (2025b), DOI `10.1016/j.dib.2025.111852` |
| **Raw Pheno4D laser point clouds & leaf labels** | External third-party archive (7 plants, 77 dates) | Reused public source | No (not redistributed) | Cite Schunck et al. (2021), DOI `10.1371/journal.pone.0256340` |
| **Cross-date reference adjudication & four-tier eligibility ledger** | `reference_ledger/` & `configs/06_semiautomatic_reference_v2.json` | Public GitHub repository | Yes (derived) | CC BY 4.0; absolute local paths sanitized |
| **Leak-free azimuthal view splits & 3-fold LOPO presets** | `reference_ledger/azimuthal_view_isolation_splits.csv`, `configs/split_folds_3fold_lopo.csv`, `configs/stage6_lopo_protocol_v1.json` | Public GitHub repository | Yes | CC BY 4.0 |
| **Core pipeline & diagnostic scripts (GeoStem-Mask, GeoReg-3DGS, GeoStem-Graph, ITA, TJR, PCC, E1–E9, deepened ablations)** | `src/frontend/`, `src/backend/`, `src/evaluation/`, `src/deepened_diagnostics/` | Public GitHub repository | Yes | MIT License; local workspace paths sanitized to `<TOMATO_EXP_ROOT>` / `TOMATO_EXP_ROOT` |
| **Authoritative frozen summary CSV tables (Tables 1–7 & Figs. 1–9)** | `summary_tables/main_tables/` & `summary_tables/deepened_ablations/` | Public GitHub repository | Yes | CC BY 4.0 |
| **Extended physical thresholds & per-seed records (Supplementary Tables S1–S2)** | `supplementary/Supplementary_Tables_S1_S2.md` | Public GitHub repository | Yes | CC BY 4.0 |
| **Publication figure & Graphical Abstract scripts** | `figures/` (`fig_common_v2.py`, `generate_fig1_v2.py`–`generate_fig9_v2.py`, `generate_graphical_abstract.py`) | Public GitHub repository | Yes | MIT License |
