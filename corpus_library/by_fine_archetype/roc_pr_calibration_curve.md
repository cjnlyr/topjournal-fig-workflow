# Fine Archetype: `roc_pr_calibration_curve` (80 Verified Figures)

- **Recommended Template**: [`plot_roc_pr_calibration`](../by_template/plot_roc_pr_calibration.md) (`templates.extended_templates`, match=`exact`)
- **Summary**: Three-panel clinical/ML benchmark: ROC + Precision-Recall + Calibration reliability curve.
- **Fine Centroids ★**: `7` | **Seed / SigLIP-Proto**: `54` / `26`
```bash
python -m corpus_library.fetch_library --fine-archetype roc_pr_calibration_curve --limit 25 --out corpus_library/downloaded
```

| Discipline | Count |
| :--- | :---: |
| [`ai_cs`](../by_discipline/ai_cs.md) | 35 |
| [`life_medicine`](../by_discipline/life_medicine.md) | 11 |
| [`multidisciplinary`](../by_discipline/multidisciplinary.md) | 9 |
| [`earth_climate`](../by_discipline/earth_climate.md) | 8 |
| [`chemistry_materials`](../by_discipline/chemistry_materials.md) | 8 |
| [`physics_astronomy`](../by_discipline/physics_astronomy.md) | 4 |
| [`econ_social`](../by_discipline/econ_social.md) | 3 |
| [`engineering_agriculture`](../by_discipline/engineering_agriculture.md) | 2 |

| ★ | Figure ID | Discipline | Source | Conf | Journal (Year) | Size (AR) |
| :---: | :--- | :--- | :--- | :---: | :--- | :---: |
| ★ | [`npj_digital_medicine_10_1038_s41746_026_03449_w_fig_2_aadf25`](https://doi.org/10.1038/s41746-026-03449-w) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×1338 (0.90) |
| ★ | [`nature_methods_10_1038_s41592_026_03137_3_fig_2_99f15d`](https://doi.org/10.1038/s41592-026-03137-3) | `life_medicine` | `seed_caption_siglip` | 0.99 | Nature Methods (2026) | 1200×626 (1.92) |
| ★ | [`nature_10_1038_s41586_024_07441_w_fig_2_4e830c`](https://doi.org/10.1038/s41586-024-07441-w) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature (2024) | 1200×1174 (1.02) |
| ★ | [`communications_earth_10_1038_s43247_026_03980_4_fig_5_5d9288`](https://doi.org/10.1038/s43247-026-03980-4) | `earth_climate` | `seed_caption_siglip` | 0.97 | Communications Earth & Environment (2026) | 1200×876 (1.37) |
| ★ | [`communications_mater_10_1038_s43246_024_00731_w_fig_3_48bff3`](https://doi.org/10.1038/s43246-024-00731-w) | `chemistry_materials` | `siglip_prototype` | 0.88 | Communications Materials (2025) | 1200×753 (1.59) |
| ★ | [`npj_quantum_informat_10_1038_s41534_023_00681_0_fig_3_0eeafc`](https://doi.org/10.1038/s41534-023-00681-0) | `physics_astronomy` | `siglip_prototype` | 0.76 | npj Quantum Information (2023) | 1200×380 (3.16) |
| ★ | [`arxiv_econ_stat_cc_b_10_48550_arxiv_2411_10908_figure_6_6e0e70`](https://doi.org/10.48550/arxiv.2411.10908) | `econ_social` | `siglip_prototype` | 0.72 | arXiv (Econ/Stat CC-BY) (2024) | 1600×1202 (1.33) |
|  | [`nature_computational_10_1038_s43588_026_01017_6_fig_3_fa26ce`](https://doi.org/10.1038/s43588-026-01017-6) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Computational Science (2026) | 1200×877 (1.37) |
|  | [`nature_machine_intel_10_1038_s42256_023_00763_w_fig_2_dc9d85`](https://doi.org/10.1038/s42256-023-00763-w) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Machine Intelligence (2024) | 1200×1467 (0.82) |
|  | [`nature_machine_intel_10_1038_s42256_024_00807_9_fig_2_3a208f`](https://doi.org/10.1038/s42256-024-00807-9) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Machine Intelligence (2024) | 1200×1140 (1.05) |
|  | [`nature_machine_intel_10_1038_s42256_024_00883_x_fig_1_6c9bc2`](https://doi.org/10.1038/s42256-024-00883-x) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Machine Intelligence (2024) | 1147×1600 (0.72) |
|  | [`nature_machine_intel_10_1038_s42256_024_00883_x_fig_2_37f198`](https://doi.org/10.1038/s42256-024-00883-x) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Machine Intelligence (2024) | 1200×1500 (0.80) |
|  | [`nature_machine_intel_10_1038_s42256_026_01180_5_fig_2_8e5b82`](https://doi.org/10.1038/s42256-026-01180-5) | `ai_cs` | `seed_caption_siglip` | 0.99 | Nature Machine Intelligence (2026) | 1200×1405 (0.85) |
|  | [`npj_digital_medicine_10_1038_s41746_022_00614_9_fig_2_11cc12`](https://doi.org/10.1038/s41746-022-00614-9) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2022) | 1200×680 (1.76) |
|  | [`npj_digital_medicine_10_1038_s41746_022_00689_4_fig_2_79dd97`](https://doi.org/10.1038/s41746-022-00689-4) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2022) | 1200×642 (1.87) |
|  | [`npj_digital_medicine_10_1038_s41746_023_00819_6_fig_2_4fbfc6`](https://doi.org/10.1038/s41746-023-00819-6) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2023) | 1200×387 (3.10) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03074_7_fig_3_86b914`](https://doi.org/10.1038/s41746-026-03074-7) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×794 (1.51) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03204_1_fig_1_c8e7b2`](https://doi.org/10.1038/s41746-026-03204-1) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×394 (3.05) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03204_1_fig_7_0aa6f0`](https://doi.org/10.1038/s41746-026-03204-1) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×394 (3.05) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03329_3_fig_3_b3d390`](https://doi.org/10.1038/s41746-026-03329-3) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×529 (2.27) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03405_8_fig_2_388eac`](https://doi.org/10.1038/s41746-026-03405-8) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×882 (1.36) |
|  | [`communications_chemi_10_1038_s42004_026_02071_x_fig_2_099245`](https://doi.org/10.1038/s42004-026-02071-x) | `chemistry_materials` | `seed_caption_siglip` | 0.99 | Communications Chemistry (2026) | 1200×628 (1.91) |
|  | [`communications_chemi_10_1038_s42004_026_02092_6_fig_2_22609f`](https://doi.org/10.1038/s42004-026-02092-6) | `chemistry_materials` | `seed_caption_siglip` | 0.99 | Communications Chemistry (2026) | 1200×993 (1.21) |
|  | [`communications_chemi_10_1038_s42004_026_02106_3_fig_5_93eb3f`](https://doi.org/10.1038/s42004-026-02106-3) | `chemistry_materials` | `seed_caption_siglip` | 0.99 | Communications Chemistry (2026) | 1200×1452 (0.83) |
|  | [`communications_mater_10_1038_s43246_023_00373_4_fig_3_9dea41`](https://doi.org/10.1038/s43246-023-00373-4) | `chemistry_materials` | `seed_caption_siglip` | 0.99 | Communications Materials (2023) | 1200×386 (3.11) |
|  | [`communications_earth_10_1038_s43247_025_03086_3_fig_2_1cd28d`](https://doi.org/10.1038/s43247-025-03086-3) | `earth_climate` | `seed_caption_siglip` | 0.99 | Communications Earth & Environment (2026) | 1200×422 (2.84) |
|  | [`npj_climate_and_atmo_10_1038_s41612_026_01683_3_fig_3_3efa60`](https://doi.org/10.1038/s41612-026-01683-3) | `earth_climate` | `seed_caption_siglip` | 0.99 | npj Climate and Atmospheric Science (2026) | 1090×1600 (0.68) |
|  | [`nature_biotechnology_10_1038_s41587_023_01773_0_fig_2_7fe447`](https://doi.org/10.1038/s41587-023-01773-0) | `life_medicine` | `seed_caption_siglip` | 0.99 | Nature Biotechnology (2024) | 1200×532 (2.26) |
|  | [`nature_methods_10_1038_s41592_022_01666_1_fig_2_b130c0`](https://doi.org/10.1038/s41592-022-01666-1) | `life_medicine` | `seed_caption_siglip` | 0.99 | Nature Methods (2022) | 1200×1018 (1.18) |
|  | [`nature_methods_10_1038_s41592_026_03137_3_fig_3_f608ef`](https://doi.org/10.1038/s41592-026-03137-3) | `life_medicine` | `seed_caption_siglip` | 0.99 | Nature Methods (2026) | 1200×878 (1.37) |
|  | [`nature_methods_10_1038_s41592_026_03177_9_fig_2_a31c2f`](https://doi.org/10.1038/s41592-026-03177-9) | `life_medicine` | `seed_caption_siglip` | 0.99 | Nature Methods (2026) | 1200×660 (1.82) |
|  | [`plos_biology_10_1371_journal_pbio_3001636_fig_1_1b90e8`](https://doi.org/10.1371/journal.pbio.3001636) | `life_medicine` | `seed_caption_siglip` | 0.99 | PLOS Biology (2022) | 1600×983 (1.63) |
|  | [`nature_10_1038_s41586_023_06555_x_fig_3_3028a5`](https://doi.org/10.1038/s41586-023-06555-x) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature (2023) | 1200×1300 (0.92) |
|  | [`nature_10_1038_s41586_024_07441_w_fig_3_dc77e4`](https://doi.org/10.1038/s41586-024-07441-w) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature (2024) | 1200×839 (1.43) |
|  | [`nature_10_1038_s41586_025_10014_0_fig_3_9b65c9`](https://doi.org/10.1038/s41586-025-10014-0) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature (2026) | 1200×980 (1.22) |
|  | [`nature_communication_10_1038_s41467_022_28865_w_fig_2_ee6ec8`](https://doi.org/10.1038/s41467-022-28865-w) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature Communications (2022) | 1200×1162 (1.03) |
|  | [`nature_communication_10_1038_s41467_022_31686_6_fig_1_0cf4f4`](https://doi.org/10.1038/s41467-022-31686-6) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature Communications (2022) | 1200×707 (1.70) |
|  | [`nature_communication_10_1038_s41467_026_79653_9_fig_4_1880d6`](https://doi.org/10.1038/s41467-026-79653-9) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature Communications (2026) | 1063×1600 (0.66) |
|  | [`nature_communication_10_1038_s41467_026_80508_6_fig_1_6ac488`](https://doi.org/10.1038/s41467-026-80508-6) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature Communications (2026) | 1200×618 (1.94) |
|  | [`nature_communication_10_1038_s41467_026_78323_0_fig_6_8b9948`](https://doi.org/10.1038/s41467-026-78323-0) | `physics_astronomy` | `seed_caption_siglip` | 0.99 | Nature Communications (2026) | 1200×403 (2.98) |
|  | [`nature_10_1038_s41586_023_06555_x_fig_2_401e9e`](https://doi.org/10.1038/s41586-023-06555-x) | `multidisciplinary` | `seed_caption_siglip` | 0.99 | Nature (2023) | 1200×1363 (0.88) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03474_9_fig_3_2a2027`](https://doi.org/10.1038/s41746-026-03474-9) | `ai_cs` | `seed_caption_siglip` | 0.99 | npj Digital Medicine (2026) | 1200×1149 (1.04) |
|  | [`nature_computational_10_1038_s43588_023_00465_8_fig_3_31e85e`](https://doi.org/10.1038/s43588-023-00465-8) | `ai_cs` | `seed_caption_siglip` | 0.97 | Nature Computational Science (2023) | 1200×758 (1.58) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03329_3_fig_2_91e83e`](https://doi.org/10.1038/s41746-026-03329-3) | `ai_cs` | `seed_caption_siglip` | 0.97 | npj Digital Medicine (2026) | 1200×556 (2.16) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03474_9_fig_2_be254c`](https://doi.org/10.1038/s41746-026-03474-9) | `ai_cs` | `seed_caption_siglip` | 0.96 | npj Digital Medicine (2026) | 1200×578 (2.08) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03405_8_fig_3_fb1b02`](https://doi.org/10.1038/s41746-026-03405-8) | `ai_cs` | `seed_caption_siglip` | 0.94 | npj Digital Medicine (2026) | 1200×641 (1.87) |
|  | [`communications_earth_10_1038_s43247_026_03980_4_fig_4_db03d9`](https://doi.org/10.1038/s43247-026-03980-4) | `earth_climate` | `seed_caption_siglip` | 0.94 | Communications Earth & Environment (2026) | 1200×703 (1.71) |
|  | [`communications_engin_10_1038_s44172_026_00613_8_fig_5_37986d`](https://doi.org/10.1038/s44172-026-00613-8) | `engineering_agriculture` | `seed_caption_siglip` | 0.94 | Communications Engineering (2026) | 1000×757 (1.32) |
|  | [`communications_engin_10_1038_s44172_025_00467_6_fig_3_e800b6`](https://doi.org/10.1038/s44172-025-00467-6) | `engineering_agriculture` | `seed_caption_siglip` | 0.93 | Communications Engineering (2025) | 1200×377 (3.18) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03329_3_fig_1_a6252e`](https://doi.org/10.1038/s41746-026-03329-3) | `ai_cs` | `seed_caption_siglip` | 0.93 | npj Digital Medicine (2026) | 1200×556 (2.16) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03114_2_fig_4_ac3386`](https://doi.org/10.1038/s41746-026-03114-2) | `ai_cs` | `seed_caption_siglip` | 0.92 | npj Digital Medicine (2026) | 1200×903 (1.33) |
|  | [`nature_computational_10_1038_s43588_024_00597_5_fig_1_d7a297`](https://doi.org/10.1038/s43588-024-00597-5) | `ai_cs` | `seed_caption_siglip` | 0.91 | Nature Computational Science (2024) | 1200×627 (1.91) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03140_0_fig_3_9a49a7`](https://doi.org/10.1038/s41746-026-03140-0) | `ai_cs` | `seed_caption_siglip` | 0.88 | npj Digital Medicine (2026) | 1200×572 (2.10) |
|  | [`arxiv_econ_stat_cc_b_10_48550_arxiv_2404_09847_figure_30_f664e4`](https://doi.org/10.48550/arxiv.2404.09847) | `econ_social` | `seed_caption_siglip` | 0.88 | arXiv (Econ/Stat CC-BY) (2024) | 1600×902 (1.77) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03504_6_fig_1_868b76`](https://doi.org/10.1038/s41746-026-03504-6) | `ai_cs` | `seed_caption_siglip` | 0.87 | npj Digital Medicine (2026) | 1000×774 (1.29) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03504_6_fig_3_db2215`](https://doi.org/10.1038/s41746-026-03504-6) | `ai_cs` | `seed_caption_siglip` | 0.87 | npj Digital Medicine (2026) | 1000×738 (1.35) |
|  | [`communications_physi_10_1038_s42005_025_02076_3_fig_3_8c41b6`](https://doi.org/10.1038/s42005-025-02076-3) | `physics_astronomy` | `seed_caption_siglip` | 0.85 | Communications Physics (2025) | 750×537 (1.40) |
|  | [`nature_methods_10_1038_s41592_026_03301_9_fig_3_807d93`](https://doi.org/10.1038/s41592-026-03301-9) | `life_medicine` | `siglip_prototype` | 0.89 | Nature Methods (2026) | 1200×638 (1.88) |
|  | [`nature_biotechnology_10_1038_s41587_021_01156_3_fig_2_892f9e`](https://doi.org/10.1038/s41587-021-01156-3) | `life_medicine` | `siglip_prototype` | 0.88 | Nature Biotechnology (2022) | 1200×570 (2.10) |
|  | [`nature_machine_intel_10_1038_s42256_023_00626_4_fig_3_16b813`](https://doi.org/10.1038/s42256-023-00626-4) | `ai_cs` | `siglip_prototype` | 0.87 | Nature Machine Intelligence (2023) | 1161×1600 (0.73) |
|  | [`plos_computational_b_10_1371_journal_pcbi_1009730_fig_2_5d171e`](https://doi.org/10.1371/journal.pcbi.1009730) | `life_medicine` | `siglip_prototype` | 0.87 | PLOS Computational Biology (2022) | 1600×1521 (1.05) |
|  | [`nature_computational_10_1038_s43588_021_00183_z_fig_3_11a7e2`](https://doi.org/10.1038/s43588-021-00183-z) | `ai_cs` | `siglip_prototype` | 0.86 | Nature Computational Science (2022) | 1200×643 (1.87) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03290_1_fig_1_82b5d5`](https://doi.org/10.1038/s41746-026-03290-1) | `ai_cs` | `siglip_prototype` | 0.85 | npj Digital Medicine (2026) | 1200×1401 (0.86) |
|  | [`nature_machine_intel_10_1038_s42256_023_00626_4_fig_1_4000f7`](https://doi.org/10.1038/s42256-023-00626-4) | `ai_cs` | `siglip_prototype` | 0.83 | Nature Machine Intelligence (2023) | 1200×1543 (0.78) |
|  | [`communications_chemi_10_1038_s42004_024_01179_2_fig_3_ef2ef1`](https://doi.org/10.1038/s42004-024-01179-2) | `chemistry_materials` | `siglip_prototype` | 0.82 | Communications Chemistry (2024) | 1200×775 (1.55) |
|  | [`nature_methods_10_1038_s41592_026_03301_9_fig_2_09d7d9`](https://doi.org/10.1038/s41592-026-03301-9) | `life_medicine` | `siglip_prototype` | 0.82 | Nature Methods (2026) | 1200×611 (1.96) |
|  | [`nature_geoscience_10_1038_s41561_024_01480_8_fig_1_810a2a`](https://doi.org/10.1038/s41561-024-01480-8) | `earth_climate` | `siglip_prototype` | 0.82 | Nature Geoscience (2024) | 1051×1600 (0.66) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03198_w_fig_1_a45e81`](https://doi.org/10.1038/s41746-026-03198-w) | `ai_cs` | `siglip_prototype` | 0.81 | npj Digital Medicine (2026) | 1200×1171 (1.02) |
|  | [`npj_computational_ma_10_1038_s41524_024_01227_4_fig_2_25f74f`](https://doi.org/10.1038/s41524-024-01227-4) | `chemistry_materials` | `siglip_prototype` | 0.81 | npj Computational Materials (2024) | 1200×720 (1.67) |
|  | [`nature_biotechnology_10_1038_s41587_022_01565_y_fig_2_53b604`](https://doi.org/10.1038/s41587-022-01565-y) | `life_medicine` | `siglip_prototype` | 0.81 | Nature Biotechnology (2023) | 1200×315 (3.81) |
|  | [`communications_earth_10_1038_s43247_025_02083_w_fig_2_3ffe43`](https://doi.org/10.1038/s43247-025-02083-w) | `earth_climate` | `siglip_prototype` | 0.80 | Communications Earth & Environment (2025) | 1200×886 (1.35) |
|  | [`npj_digital_medicine_10_1038_s41746_023_00958_w_fig_2_e82e84`](https://doi.org/10.1038/s41746-023-00958-w) | `ai_cs` | `siglip_prototype` | 0.78 | npj Digital Medicine (2023) | 1200×387 (3.10) |
|  | [`hydrology_and_earth__10_5194_hess_28_4187_2024_figure_3_aee97e`](https://doi.org/10.5194/hess-28-4187-2024) | `earth_climate` | `siglip_prototype` | 0.78 | Hydrology and Earth System Sciences (2024) | 1600×593 (2.70) |
|  | [`npj_digital_medicine_10_1038_s41746_026_03070_x_fig_5_0266d0`](https://doi.org/10.1038/s41746-026-03070-x) | `ai_cs` | `siglip_prototype` | 0.77 | npj Digital Medicine (2026) | 1200×772 (1.55) |
|  | [`npj_digital_medicine_10_1038_s41746_024_01185_7_fig_2_a0a683`](https://doi.org/10.1038/s41746-024-01185-7) | `ai_cs` | `siglip_prototype` | 0.77 | npj Digital Medicine (2024) | 1195×1600 (0.75) |
|  | [`npj_quantum_informat_10_1038_s41534_022_00644_x_fig_2_5149b4`](https://doi.org/10.1038/s41534-022-00644-x) | `physics_astronomy` | `siglip_prototype` | 0.76 | npj Quantum Information (2022) | 951×1131 (0.84) |
|  | [`npj_computational_ma_10_1038_s41524_026_02344_y_fig_1_b75794`](https://doi.org/10.1038/s41524-026-02344-y) | `chemistry_materials` | `siglip_prototype` | 0.74 | npj Computational Materials (2026) | 1000×479 (2.09) |
|  | [`npj_digital_medicine_10_1038_s41746_022_00742_2_fig_2_1c6f3c`](https://doi.org/10.1038/s41746-022-00742-2) | `ai_cs` | `siglip_prototype` | 0.73 | npj Digital Medicine (2022) | 1200×382 (3.14) |
|  | [`humanities_and_socia_10_1057_s41599_024_02807_x_fig_3_9d9302`](https://doi.org/10.1057/s41599-024-02807-x) | `econ_social` | `siglip_prototype` | 0.69 | Humanities and Social Sciences Communications (2024) | 950×799 (1.19) |
|  | [`geoscientific_model__10_5194_gmd_15_3161_2022_figure_2_9fa160`](https://doi.org/10.5194/gmd-15-3161-2022) | `earth_climate` | `siglip_prototype` | 0.66 | Geoscientific Model Development (2022) | 1600×510 (3.14) |
