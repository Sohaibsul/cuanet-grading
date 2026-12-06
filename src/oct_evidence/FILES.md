# Files in `src/oct_evidence/`

| File | What it does (from its header) |
|---|---|
| `fill_grade_table.py` | Fill the DDR grading table (1 Dec 2026): same fits as v9 oct_fusion.py with the red FundusThick features (P3-E5), extra metrics only: macro-F1 (5 grades) and 95% bootstrap CIs (2000, seed 0) of accuracy and QWK for M1, M2, M2+OCT on the official and leakage-free test. Sanity: official M1 / M2 must reproduce the published table (acc 87.2 / 86.5, QWK 0.891 / 0.893, macro-F1 72.3 / 73.2). |
| `ft_channel.py` | Phase 31, OCT transfer: run the OCT-supervised FundusThick network (odf_ebrx: Ebrahimi U-Net + heteroscedastic + line-pooled biomarker heads, 5 fold models, no tokens) on DDR colour images made IR-like (central 2/3 of the field = 30 of 45 degrees, green channel, intensity matched to OLIVES IR). Writes per-image features. usage: ft_ddr.py ckpt_dir olives_u8_dir out.csv img_dir [img_dir ...] |
| `ft_ddr.py` | Phase 31, OCT transfer: run the OCT-supervised FundusThick network (odf_ebrx: Ebrahimi U-Net + heteroscedastic + line-pooled biomarker heads, 5 fold models, no tokens) on DDR colour images made IR-like (central 2/3 of the field = 30 of 45 degrees, green channel, intensity matched to OLIVES IR). Writes per-image features. usage: ft_ddr.py ckpt_dir olives_u8_dir out.csv img_dir [img_dir ...] |
| `oct_fusion.py` | A31 item 1: does OCT-derived learning help grading? M1 vs M1+OCT, M2 vs M2+OCT (8 FundusThick features), fit on DDR validation, test once. |
| `oct_vs_crop.py` | Does OCT-derived learning add beyond plain crop statistics? M2+crop vs M2+crop+OCT, paired bootstrap, leakage-free test. |
| `run_p3e5.sh` | !/bin/bash |
| `val_nll.py` | P3-E5 adoption check: 5-fold CV log-loss on DDR VALIDATION for M2, M2+OCT(green), M2+OCT(red) (lambda chosen inside, as cv_lambda). |
