# Files in `src/analysis/`

| File | What it does (from its header) |
|---|---|
| `calib_c.py` | Stage C calibration (Thesis-I comment): top-label ECE (15 equal-width bins) with 95% bootstrap CI, class-wise ECE, Brier, reliability diagram + confidence histogram for M1, M2, M2+OCT. Leakage-free DDR test; fitted on DDR validation exactly as oct_fusion.py. |
| `calib_lesions.py` | Per-lesion DDR comparison (control vs PBR) under our step AP and the M2MRF metric, raw and with a power calibration p^a fitted per lesion on DDR validation (a maximises the validation M2MRF AUPR); test read once; paired image bootstrap (1000) vs control. |
| `graph_cmp.py` | Phase 31: controlled comparison of Stage C heads (same features, fitted on DDR validation, leakage-free test once): M1 image only, M2 logistic (headline), MLP on concatenated features, graph attention over lesion-group nodes; plus deletion-test case list. |
| `reviewer_c.py` | Reviewer analyses for Paper 2 Stage C (05 Nov 2026). Reuses stagec_extra.py fitting (fusion_v6 recipe). Read-only on the project. C1 PBR vs baseline evidence (single models b3s0 / pbrs0, same 28 features) with the headline image branch, leakage-free test. C4 M1 with a grade-1 logit offset tuned on validation to M2's validation mild sensitivity; mild / referable PR and ROC. C5 referable images pred |
| `seeds_c.py` | Grading across three image-branch seeds (same evidence v8ens6, same fitting): M1 image only vs M2 image + evidence, LF and official test. |
| `te2_calibration.py` | T-E2 (protocol_log 2026-12-06): calibration of the final grading models on the DDR leakage-free test (saved probabilities, no refit). |
