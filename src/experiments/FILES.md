# Files in `src/experiments/`

| File | What it does (from its header) |
|---|---|
| `ext_idrid_c.py` | Stage C Amendment 18 (2026-10-27): external test of the v11 system on the IDRiD Disease-Grading TEST set (103 images, ICDR grades 0-4). IDRiD grading images are used for TESTING ONLY: nothing is trained, tuned or calibrated on them. * image branch = cnnv10_ens2 (mean of cnnv9_ddronly768 and cnnv10_ddronly768_s1, hflip TTA), same retina crop (800) and size (768) * lesion evidence = the v8ens6 Stage |
| `icdr_rule.py` | Stage C Amendment 27 (2026-10-29, before any test result): interpretable ICDR rule grade from the Stage B lesion evidence, and agreement-based referral. Rule (no training; PDR is not visible as a lesion, so grade 4 is left to the image model): 0 no lesion; 1 MA only; 2 MA plus HE, EX or SE; 3 HE in >= q quadrants with >= 20 components (4-2-1 rule, haemorrhage part). Presence thresholds (component  |
| `p3e0b_colour.py` | (no header) |
| `p3e0b_testfix.py` | Fix: train/test share names IDRiD_001-103; the first run scored TRAIN images under test names. Test-only, own folder. |
| `p3e0c_prep.py` | (no header) |
| `p3e0c_select.py` | P3-E0c selection: M1 QWK on all 413 IDRiD TRAIN images (train 104-413 from first run + 001-103 from trfix). |
| `p3e0c_trfix.py` | Fix: train/test file names collide (IDRiD_001..103 in both); this computes the 103 missing TRAIN images. |
| `p3e4b_label_shift.py` | P3-E4b: unsupervised label-shift (EM prior) correction for the external IDRiD grading test. Rebuilds M1/M2 exactly as v7 ext_idrid_c.py (fusion fitted on DDR validation, applied unchanged) from the saved IDRiD image-branch probabilities and evidence. |
| `p3e6_messidor2.py` | P3-E6 (protocol_log 2026-11-30): Messidor-2 external zero-shot DR grading, system as v7 ext_idrid_c.py (nothing fitted on Messidor-2). |
| `p3e7_m2oct_external.py` | P3-E7 (protocol_log 2026-12-01): M2+OCT on Messidor-2 and IDRiD grading, fitted once on DDR validation, applied unchanged. |
| `p3e8_final_tables.py` | P3-E8 (protocol_log 2026-12-05): Paper 3 final tables. M1 / M2 / M2+OCT exactly as P3-E7 (fitted once on DDR validation), applied to DDR test (leakage-free + official), Messidor-2 and IDRiD. Full coverage + selective grading (20 % least confident referred, cut per set and model), paired image bootstrap 2000 seed 0 (selection redone inside every resample). |
| `p3e8b_preds.py` | P3-E8b: per-image fused probabilities (descriptive). Copy of the P3-E8 fit; P3-E8 (protocol_log 2026-12-05): Paper 3 final tables. M1 / M2 / M2+OCT exactly as P3-E7 (fitted once on DDR validation), applied to DDR test (leakage-free + official), Messidor-2 and IDRiD. Full coverage + selective grading (20 % least confident referred, cut per set and model), paired image bootstrap 2000 seed 0 (selecti |
| `p3e_eval_test.py` | P3-E4b: unsupervised label-shift (EM prior) correction for the external IDRiD grading test. Rebuilds M1/M2 exactly as v7 ext_idrid_c.py (fusion fitted on DDR validation, applied unchanged) from the saved IDRiD image-branch probabilities and evidence. |
