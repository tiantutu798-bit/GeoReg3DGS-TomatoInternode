# Elsevier Research Data Option E Self-Audit Checklist (*Agriculture Communications*)

> **Manuscript**: *Decoupling bending from elongation in occluded tomato stems: geometry-regularized 3D Gaussian splatting and bottleneck diagnostics*  
> **Target Journal**: *Agriculture Communications* (Elsevier / BAAFS) — Research Data Policy **Option E** (Mandatory Deposit + Peer-Review Verification)  
> **Public Repository**: https://github.com/tiantutu798-bit/GeoReg3DGS-TomatoInternode

## Option E Mandatory Pre-Submission Actions

1. **Repository Visibility**: Verify that `https://github.com/tiantutu798-bit/GeoReg3DGS-TomatoInternode` is **Public** prior to submission so editors and peer reviewers can directly inspect all ledgers, core code modules, and summary CSVs without login barriers.
2. **Submission System Link**: Enter the repository URL explicitly in the *Research Data* step of the Editorial Manager portal (`https://submit.elsevier.com/AGRCOM`).
3. **Optional Permanent DOI**: Consider archiving a frozen release tag on **Zenodo** (linked to GitHub) to obtain a citable persistent DOI prior to acceptance.
4. **Submitting Author ORCID**: Ensure the submitting author links a verified **ORCID iD** in Editorial Manager (mandatory journal rule).
5. **Official Competing Interest Form**: Official Declaration of Interests Word file exported via Elsevier's Declarations Tool (`https://declarations.elsevier.com/`) is placed in `01_Required_Submission`.
6. **APC Waiver Deadline**: Submit on or before **2026-12-31** to receive the full USD 1,600 APC waiver funded by the Beijing Academy of Agriculture and Forestry Sciences.

## Artifact & Dataset Access-Route Matrix

| Artifact Category | Repository Location | Access Route | Public Upload? | License / Citation |
| :--- | :--- | :--- | :---: | :--- |
| **Raw TomatoPGT imagery, point clouds & structure graphs** | External third-party archive (42 dates, 2,813 RGB images) | Reused public source | No (cited, not redistributed) | Cite Nethala et al. (2026) `[dataset]`, DOI `10.1016/j.dib.2026.112642` |
| **Raw TomatoWUR v3 point clouds, skeletons & ruler table** | External third-party archive (14 plants, 95 main-stem internodes) | Reused public source | No (cited, not redistributed) | Cite van Marrewijk et al. (2025) `[dataset]`, DOI `10.1016/j.dib.2025.111852` |
| **Raw Pheno4D laser point clouds & leaf labels** | External third-party archive (7 plants, 77 dates, 755 leaf links) | Reused public source | No (cited, not redistributed) | Cite Schunck et al. (2021) `[dataset]`, DOI `10.1371/journal.pone.0256340` |
| **Cross-date reference adjudication & four-tier eligibility ledger** | `reference_ledger/` & `configs/06_semiautomatic_reference_v2.json` | Public GitHub repository | Yes (peer-reviewable) | CC BY 4.0; local absolute paths sanitized |
| **Leak-free azimuthal view splits & 3-fold LOPO presets** | `reference_ledger/azimuthal_view_isolation_splits.csv`, `configs/stage6_lopo_protocol_v1.json`, `configs/stage6_lopo_protocol_v3.json` | Public GitHub repository | Yes (peer-reviewable) | CC BY 4.0 |
| **Core Module 1: GeoReg-3DGS front-end & GeoStem-Graph** | `src/01_georeg_3dgs_frontend/` | Public GitHub repository | Yes (peer-reviewable) | MIT License; workspace paths parameterized |
| **Core Module 2: Rooted stem-graph partial-order association (ITA)** | `src/02_ita_rooted_association/` | Public GitHub repository | Yes (peer-reviewable) | MIT License; workspace paths parameterized |
| **Core Module 3: Local spherical junction refinement (TJR) & PCC decoupling** | `src/03_tjr_and_pcc_decoupling/` | Public GitHub repository | Yes (peer-reviewable) | MIT License; workspace paths parameterized |
| **Core Module 4: Six-stage failure attribution & TomatoWUR 95-internode audit** | `src/04_attribution_and_tomatowur_audit/` & `summary_tables/tomatowur_v3_95internodes/` | Public GitHub repository | Yes (peer-reviewable) | MIT (code) / CC BY 4.0 (tables) |
| **Authoritative frozen summary CSVs & Supplementary Material (Tables 1–2, Supplementary Tables 1–6)** | `summary_tables/main_tables/`, `summary_tables/deepened_ablations/`, `summary_tables/tomatowur_v3_95internodes/`, `supplementary/Supplementary_Material_AGRCOM_EN.md` | Public GitHub repository | Yes (peer-reviewable) | CC BY 4.0 |
