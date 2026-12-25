# Dated protocol log: entries for this paper

Extract of the dated pre-registration and result log: the entries that concern this paper, unchanged and in date order. Each entry was written before the corresponding results were read.

## 2026-11-20  P3-E4b  label-shift correction for the external IDRiD grading test (written before any corrected result is read)
Problem (known): on IDRiD the fused model over-grades (referable sens 98 %, spec 13 %) while referable AUROC is high (0.89-0.96).
Method fixed now, uses NO IDRiD labels: Saerens-Latinne-Decaestecker EM prior adaptation on the unlabelled IDRiD test images;
source priors = class frequencies of the DDR validation images the fusion was fitted on; 100 EM iterations; applied to M1 and M2.
Report: QWK, accuracy, mild sens, referable sens/spec/AUROC before and after, paired bootstrap. Reported whatever the sign, as an
"unsupervised test-time adaptation" row next to the unchanged rows. (Few-shot recalibration with IDRiD labels stays a separate,
labelled row if done.)
RESULT P3-E4b (read after the entry): baseline reproduced exactly (M1 QWK 0.316, M2 0.454). EM prior adaptation made it worse:
M1 0.176 (dQWK -0.140 [-0.253, -0.043]), M2 0.389 (-0.065 [-0.156, +0.018]); EM pushed priors further to grade 2 -> the shift is in
image appearance (covariate), not in the label distribution. Not adopted; reported as a negative result.

## 2026-11-20  P3-E0b  colour normalisation of external images (written before any normalised result is read)
Diagnosis (no labels used for the fix): IDRiD retinas are redder, darker in green, with less blue and lower contrast than DDR
(FOV mean R/G/B 161/78/22 vs 149/94/38; G std 18 vs 22); the image branch puts ~0.84 probability on grade 2 even for grade-0 images.
Fix fixed now: Reinhard colour transfer in CIELAB inside the FOV, matching each IDRiD retina crop to the mean Lab mean/std of DDR
retina crops (reference = DDR lesion-segmentation train/valid images, no IDRiD labels). Image branch (cnnv10_ens2) re-run on the
normalised crops; Stage B evidence unchanged; M1/M2 fusion unchanged (fitted on DDR validation). Report 103-image test and 516.
RESULT P3-E0b (read after the entry): Reinhard Lab transfer made the external test worse (M1 QWK 0.316 -> 0.119, AUROC 0.888 -> 0.488;
M2 0.454 -> -0.016): the hue shift turns exudates green. Not adopted; negative result.

## 2026-11-20  P3-E0c  preprocessing choice on the IDRiD grading TRAIN split (413 images) as a labelled development set
Candidates fixed now: (a) none, (b) L-only (CIELAB lightness mean/std matched to DDR, colour untouched), (c) per-channel RGB mean/std
matched inside the FOV, (d) Graham local-average subtraction (4*img - 4*Gaussian(img, sigma = 10 px at 800 px) + 128).
Selection: QWK of M1 (image branch + DDR-fitted fusion, no evidence) on IDRiD-train; the winner is applied ONCE to the 103 test images
(M1 and M2). Reported as "preprocessing chosen on IDRiD-train (target-domain labels used for selection only)", next to the unchanged rows.

## 2026-11-20  P1-E3 thick-eye oversampling on v2 targets (fixed before any v2 result)
Arm v2_ebrx_os: odf_ebrx recipe on v2 targets, training visits with OCT CST > 320 um repeated twice more (x3 total), seeds 0-2.
Adoption (validation only, fold k+1): mean validation map MAE on visits with OCT CST > 400 um lower than v2_ebrx and overall
validation map MAE not worse by > 1 um. Test reported for both arms either way.
RESULT target check (no model): OCT-derived CST vs clinical CST, 759 visits: v1 r 0.824 / MAE 23.8 / AUC 0.981; v2 r 0.841 / MAE 16.4 /
AUC 0.987 (Prime_FULL MAE 16.1 -> 8.2 um); r difference +0.018 [-0.008, +0.048] (patient bootstrap).
NOTE (before any QWK was computed): IDRiD train and test share file names (IDRiD_001-103). In the first P3-E0c run the dict keyed by
name kept the TEST image for 001-103, so idrid_all_*_probs.npz = test 001-103 + train 104-413. The 103 missing train images are computed
separately (p3e0c_trfix.py); selection uses train 104-413 + trfix 001-103 = all 413 train images, as pre-registered.
CORRECTION P3-E0b (2026-11-20): the Reinhard run cached TRAIN images 001-103 first and then reused them for TEST names 001-103, so the
reported test result (M2 QWK -0.016) was computed on the wrong images and is WITHDRAWN. Rerun on the 103 test images in a separate
folder (p3e0b_testfix.py); same rule, same reference, same models. Checked: Stage B CV (segmentation names 01-81 are unique), the
v7 IDRiD test probabilities and P3-E4b are not affected.
RESULT P3-E0c (selection on 413 train images, M1 QWK): none 0.674 | L-only 0.697 | RGB 0.722 | Graham 0.574 -> winner RGB.
Applied once to the 103 test images: M1 QWK 0.316 -> 0.434, M2 0.454 -> 0.401 (referable AUROC 0.888 -> 0.853 / 0.892 -> 0.875).
Mixed: helps the image-only model, not the evidence fusion. The 'none' arm reproduces the v7 test numbers exactly (pipeline check).
Note: the same model reaches QWK 0.674 on IDRiD-train but 0.316 on IDRiD-test with no preprocessing -> the test split itself is harder
for it (most test grade-0 images predicted grade 2); reported as a limitation.
RESULT P3-E0b corrected (right test images): M1 QWK 0.316 -> 0.417, M2 0.454 -> 0.428 (AUROC 0.892 -> 0.846). Same pattern as P3-E0c: image-only up, fusion not.
RESULT P1-E3/Stage A v2 (2026-11-20, 759 clinical-CST visits, out-of-fold, validation-calibrated; code stage_a_v2/code/eval_v1_v2.py):
ours ebrx 3-seed v1 r 0.707 / MAE 33.1 / AUROC 0.927 -> v2 0.714 / 31.2 / 0.925; dMAE -2.0 [-4.5, +0.7] (n.s.).
Ebrahimi ebr 3-seed v1 0.733 / 30.5 / 0.941 -> v2 0.742 / 29.9 / 0.937; dMAE -0.6 [-2.4, +1.0] (n.s.).
v2 ebrx vs v2 ebr: dr -0.029 [-0.094, +0.026] (n.s.). Better targets give a small, non-significant gain; Stage A is limited by
fundus->OCT information, not by target noise. Oversampling arm still running.

## 2026-11-21  P3-E5  M2+OCT with red-channel OCT features (channel chosen in P1-E6 on IDRiD-train; before any DDR result is read)
Recompute the 8 FundusThick features on DDR valid + test with FT_CHANNEL=red (same models, crop, intensity matching). Fit exactly as
v9 oct_fusion.py (DDR validation, test once), report M2 vs M2+OCT(red) on the leakage-free and official test, next to the v9 green
row (M2+OCT 0.8962 lf). M2+OCT(red) replaces the green row only if its validation-CV log-loss is not worse; reported either way.
RESULT P3-E5: green row reproduced exactly (lf M2+OCT 0.8962). Validation CV log-loss: M2 0.1661 | +OCT green 0.1644 | +OCT red 0.1634
-> red ADOPTED (rule). Leakage-free test (3,630): M2 0.8935 -> M2+OCT(red) 0.8975 (green 0.8962); dQWK +0.0040 [-0.0002, +0.0081];
moderate sens +1.7 [+0.8, +2.7], referable sens +1.0 [+0.3, +1.7], accuracy +0.47 [+0.06, +0.88]; mild -1.2 [-4.9, +1.8] (n.s.).
Official test (3,759): M2+OCT(red) 0.8968, dQWK +0.0040 [0.0000, +0.0083]. Features: results/stage_c_red/ft_ddr_red.csv.
NOTE 2026-11-21 00:55: e-ophtha/MAPLES 'final model' (11-net) zero-shot rows stopped (~8 h each on shared GPU, blocked MAPLES+DDR); deferred to after P2-E6 (run_deferred_finals.sh). Head-effect rows unaffected.

## 2026-11-30 — P3-E6 PRE-REGISTRATION (before any prediction): Messidor-2 external zero-shot DR grading
Labels: Kaggle google-brain/messidor2-dr-grades (adjudicated ICDR 0-4; Krause et al., Ophthalmology 2018, doi 10.1016/j.ophtha.2018.01.034),
uploaded by the user 30 Nov; 1748 rows match the 1748 images; 4 ungradable images (no grade) excluded -> 1744. Nothing is trained,
tuned or calibrated on Messidor-2.
System exactly as the IDRiD external test (v7 ext_idrid_c.py / p3e_eval_test.py): image branch cnnv10_ens2 (cnnv9_ddronly768 +
cnnv10_ddronly768_s1, retina crop 800, size 768, hflip TTA); lesion evidence v8ens6 (DDR ma_pbr + ma_vapbr s0-2, w 0.25, + vessel net);
fusion M1 / M2 fitted on DDR validation and applied unchanged. Evidence image scale: the IDRiD-chosen 0.27 normalised by field of view,
scale = 0.27 * 3411 / FOV(image) (same FOV rule as the phase32 external segmentation tests).
Report: QWK, accuracy, mild-DR sensitivity, referable DR (>= 2) sensitivity / specificity / AUROC for M1 and M2; paired image bootstrap
M2 - M1 (2000, seed 0). Code: code/stage_c/p3e6_messidor2.py -> results/stage_c/P3-E6_messidor2.json.
  P3-E6 smoke (12 images): pipeline runs end to end after a fix: fusion_v6 sets torch default dtype float64 at import, which broke the fp16 segmentation; fusion is now imported after the GPU parts. Full run launched (cuanet-p3e6).
  P2-E13 RESULT (selection on validation, test once): MA F 56.1, HE S40 72.2, EX S40+S55 87.3, SE F 74.0. Pipeline check: F reproduces
  MA/SE (56.1/74.0) and HE 72.4~72.5; F EX 86.6 differs from 89.3 because the Paper 2 final row is a COMPOSITE (HE/EX from the A23
  single-lesion specialists). Against that composite no lesion improves -> Paper 2 final row unchanged. Higher input scale was already
  tested in v7 (A21, 0.55: SE 70.2 vs 74.2) -> not repeated.

## 2026-12-01 — P3-E7 PRE-REGISTRATION (before computing): final grader M2+OCT on the external sets (Messidor-2 1,744, IDRiD 103)
M2+OCT exactly as on DDR (P3-E5): fusion_v6 M2 (image log-probs + standardised v8ens6 evidence) plus the 8 red-channel FundusThick
features (standardised on the DDR validation images), lambda by 5-fold CV log-loss on DDR validation, fitted ONCE on DDR validation and
applied unchanged; nothing fitted on the external sets. Features: results/stage_c_red/ft_ddr_red.csv (DDR), results/stage_a_dme/
ft_red_messidor2.csv (P1-E7) and ft_red_test.csv (P1-E6). Pipeline check first: M1 and M2 must reproduce P3-E6 (QWK 0.690 / 0.645)
and the IDRiD baseline (0.316 / 0.454). Report QWK, accuracy, mild sens, referable sens/spec/AUROC; paired bootstrap M2+OCT - M2 and
M2+OCT - M1 (2000, seed 0). Code: code/stage_c/p3e7_m2oct_external.py -> results/stage_c/P3-E7_m2oct_external.json.
RESULT P3-E7 (read after the entry): pipeline check passed (Messidor-2 M1 0.690 / M2 0.645; IDRiD M1 0.316 / M2 0.454 reproduced).
  Messidor-2: M2+OCT QWK 0.654; vs M2 +0.009 [-0.004, +0.021] n.s.; mild sens +2.6 [+0.4, +5.1]*, ref spec +1.9 [+1.3, +2.8]*;
  vs M1 QWK -0.036 [-0.058, -0.015]*, mild sens +7.8*, ref sens -5.3*. IDRiD: M2+OCT 0.433; vs M2 -0.021 [-0.096, +0.052] n.s.;
  vs M1 +0.117 [+0.023, +0.221]*. Reading: OCT adds a little on top of M2 externally (mild sens, specificity); M1 keeps the best Messidor-2 QWK.

## 2026-12-05 — P3-E8 PRE-REGISTRATION (before any number is computed): Paper 3 final table set, selective grading at 80 % coverage
Goal: the last numbers Paper 3 needs; no training, no refitting choices. Models exactly as P3-E7: M1, M2, M2+OCT fitted once on DDR
validation (fusion_v6 fit/cv_lambda, cnnv10_ens2 probabilities, v8ens6 evidence, red-channel FundusThick features), applied unchanged.
Sets: DDR test leakage-free (3,630) and official (3,759); Messidor-2 (1,744); IDRiD grading test (103).
Pipeline check first (stop if it fails): DDR QWK must reproduce grade_table_fill.json (lf 0.8912 / 0.8935 / 0.8975) and the external
numbers P3-E7 (Messidor-2 0.690 / 0.645 / 0.654, IDRiD 0.316 / 0.454 / 0.433) to 3 decimals.
Metrics (all coverages): QWK, accuracy, macro-F1, mild / moderate sensitivity (grade 1 / 2 recall), referable (>= 2) sens / spec / AUROC.
(a) Full coverage, DDR: paired image bootstrap (2000, seed 0) for M2 - M1, M2+OCT - M2, M2+OCT - M1.
(b) Selective grading (the referral step of the Paper 3 figure, fixed in the design, not tuned): confidence = highest fused grade
    probability; the 20 % least confident images of each set are referred, metrics on the 80 % kept; the cut is the 20th percentile of
    confidence within each set and model (no threshold carried across sets). Bootstrap: the selection is redone inside every resample.
    Also reported: fraction of referable images among the referred ones.
Code: code/stage_c/p3e8_final_tables.py -> results/stage_c/P3-E8_final_tables.json. Reported whatever the result; nothing is selected from it.
RESULT P3-E8 (read after the entry; results/stage_c/P3-E8_final_tables.json): pipeline check passed (DDR lf 0.8912 / 0.8935 / 0.8975,
  official 0.8910 / 0.8928 / 0.8968, Messidor-2 0.690 / 0.645 / 0.654, IDRiD 0.316 / 0.454 / 0.433 reproduced).
  DDR lf full, M2 - M1: QWK +0.002 [-0.009, +0.014] n.s.; mild sens +14.7 [+9.5, +20.3]*; moderate -5.9 [-7.8, -4.0]*; referable sens
  -2.5 [-4.0, -1.1]*, spec +1.3 [+0.8, +1.8]*; ref AUROC 0.981 / 0.982 / 0.982 (M1 / M2 / M2+OCT), differences n.s.
  80 % coverage (20 % least confident referred), DDR lf QWK M1 0.959 / M2 0.950 / M2+OCT 0.951 (M2 - M1 -0.009 [-0.015, -0.003]*),
  mild sens 67.7 / 80.0 / 82.1 (M2 - M1 +12.3 [+3.6, +21.6]*), referable sens / spec 90.7 / 99.4, 86.9 / 99.7, 87.6 / 99.7;
  74-78 % of the referred DDR images are referable. Messidor-2 at 80 %: QWK 0.778 / 0.696 / 0.692 (M1 best), mild sens 69.7 / 73.4 / 76.6.
  IDRiD at 80 %: QWK 0.307 / 0.404 / 0.391 (n.s.). Reading: selective grading raises every model's QWK on DDR and Messidor-2; the
  evidence keeps its mild-DR gain under referral but M1 keeps the best QWK; no change to the Paper 3 conclusions.

## 2026-12-05 — P3-E8b PRE-REGISTRATION (descriptive figures only; same fitted models as P3-E8, nothing new is selected)
Save per-image fused probabilities of M1 / M2 / M2+OCT for DDR lf, Messidor-2 and IDRiD (P3-E8 models), then draw for Paper 3:
confusion matrices (DDR lf, M1 vs M2+OCT, full coverage) and QWK / mild-DR sensitivity against coverage (100 % down to 50 %, step 5 %,
same confidence rule as P3-E8). Pipeline check: full-coverage QWK must equal P3-E8. Descriptive; no claim beyond P3-E8 is tested.
Code: code/stage_c/p3e8b_preds.py -> results/stage_c/P3-E8b_preds.npz; figures papers/p3/figs/.

## 2026-12-06 ~15:00 — T-E1 PRE-REGISTRATION (before any output is viewed): thesis single-image pipeline demo (figures only)
Purpose (supervisor request): "one image in, everything out". code/pipeline/cuanet_pipeline_v10.py = copy of v9 pipeline with the
Paper 3 FINAL components: image branch cnnv10_ens2; lesion module v8ens6 (6 networks, w 0.25) + vessel net; FundusThick on the RED
channel (ft_channel.py, FT_CHANNEL=red); fusion M2+OCT fitted on DDR validation exactly as p3e8_final_tables.py; referral if the top
probability is below the DDR-validation 20 % confidence quantile. No metric is computed; no table number changes.
Check before use: for DDR test images the pipeline probabilities must equal P3-E8b_preds.npz (ddr_lf, M2+OCT) to 1e-4.
Image choice (fixed now, before seeing any output): DDR leakage-free test set (P3-E8 ddr_lf names, sorted); for each true grade 0..4
one image drawn with numpy default_rng(0) (rng.choice over that grade's names, grades in order 0..4). All five are shown, whatever the
outcome (correct, wrong or referred). Segmentation-with-boxes figure: IDRiD test image 59 (already used in Paper 2 Fig. 3), PoSh-Net
three-seed maps, threshold 0.5, predicted and annotated component boxes labelled MA/HE/EX/SE.
RESULT T-E1 (2026-12-06 ~16:00): pipeline ran on the 5 pre-chosen DDR test images (0 errors). Check vs P3-E8b_preds (M2+OCT): max |diff|
  4.7e-6, 3.3e-5, 3.2e-4, 5.4e-6, 4.0e-5 -> the 1e-4 tolerance is EXCEEDED for the grade-2 image (3.2e-4; GPU fp16 tiling nondeterminism of
  the lesion maps); grade, confidence (0.6435 vs 0.6438) and decision are identical for all five, so the figure is used and the deviation is
  reported. Outcomes: grade 0 -> 0 auto; grade 1 -> 0 referred; grade 2 -> 1 referred; grade 3 -> 2 auto (wrong); grade 4 -> 2 referred.
2026-12-06 ~16:30 T-E1 AMENDMENT (user request; after the random set was seen): a second, ILLUSTRATIVE set of five images, one per grade,
  chosen among DDR leakage-free test images that the final system (P3-E8b M2+OCT) grades CORRECTLY and auto-grades (confidence >= c80),
  numpy default_rng(1) per grade 0..4 (if a grade has none, the correct referred images of that grade). The caption states the selection
  and the overall accuracy; the random set (rng 0) stays in the thesis (appendix) unchanged. No metric changes.
2026-12-06 ~17:00 T-E1 note: in the illustrative set the grade-4 image 007-6968-400 was stopped by the pipeline's quality gate (P(ungradable)
  0.231 >= 0.117; the gate is part of the v9/v10 pipeline but not of the Paper 3 evaluation, which renormalises grades 0-4). Reported in the
  thesis. Replacement for the illustration: next draw from the same grade-4 pool with numpy default_rng(11), repeated until an image passes
  the gate (each draw and its gate value logged below).
  draw 0 (rng 11): 007-6992-400.jpg, saved P(ungradable) 0.000 -> used.

## 2026-12-06 ~18:00 — T-E2 PRE-REGISTRATION (Thesis-I review item: calibration), before computing
Data: results/stage_c/P3-E8b_preds.npz (final M1 / M2 / M2+OCT probabilities, DDR leakage-free test, 3,630 images). No refit.
Metrics: top-label ECE with 15 equal-width confidence bins; class-wise ECE (one-vs-rest, 15 bins, mean over the 5 grades); paired image
bootstrap (2000, seed 0) 95% CIs for each ECE and for the differences M2-M1, M2+OCT-M1. Figure: reliability diagram (accuracy vs
confidence per bin, bin counts) and confidence histogram for the three models. Reported in the thesis whatever the result.
Code: code/stage_c/te2_calibration.py -> results/stage_c/TE2_calibration.json, papers/thesis_figs/fig_thesis_calibration.pdf.
RESULT T-E2 (read after computing): ECE (15 bins) M1 3.4% [2.8, 4.4], M2 4.9% [4.1, 6.0], M2+OCT 4.6% [3.8, 5.7]; class-wise ECE 2.9 / 3.8 /
  3.7%. Differences vs M1 significant: M2 +1.5 [+0.8, +2.2], M2+OCT +1.2 [+0.5, +1.9] points -> the evidence slightly WORSENS calibration
  (all ECE < 5%). Reported in the thesis.

## 2026-12-17 — P3-E9 PRE-REGISTRATION (side experiment, before any of its predictions): Stage C with the FINAL PoSh-Net as lesion module
Status: our own check only. Thesis (locked), Papers 1-3 and the defence slides are NOT changed by this result, whatever it is.
Question: does replacing the frozen v8ens6 lesion module (3 PBR + 3 VA-PBR, point tower only) by the final DDR PoSh-Net improve grading?
Lesion maps: Paper 2 DDR final model (P2E18_PICK['ddr']), p = 0.5 seg + 0.5 render; MA/HE/SE = ddrposh4 (ddrsa s0-2 + ddrsama s0),
  EX = ddrsa@3^ms (scales s and 0.75/0.58*s); tiles 512, overlap 0.25, seg flips (as Paper 2). pm = mean, ps = std over networks.
Unchanged from v8ens6: image scale per set (DDR 0.58, IDRiD 0.27, Messidor-2 0.27*3411/FOV), vessel net, the 44 features
  (evidence_v6.features + evidence_v8.extra, threshold 0.5, U 0.15), log1p of counts, standardisation on DDR validation.
Fusion: fusion_v6 exactly as P3-E8 (cnnv10_ens2 image probabilities, red-channel FundusThick features, cv_lambda, L-BFGS), refitted on
  DDR validation with the new evidence: M1, M2-posh, M2+OCT-posh. M1 must reproduce P3-E8 (DDR lf 0.8912) = pipeline check.
Leakage: PoSh DDR models were trained on DDR lesion-seg train and selected on DDR seg valid; both image sets are already in
  F6.excluded(), so the leakage-free test (3,630) is unchanged.
Test (once): DDR leakage-free (primary) and official; Messidor-2 (1,744) and IDRiD (103) zero-shot (secondary). Same metrics, 80 %
  coverage and paired image bootstrap (2000, seed 0) as P3-E8. Comparisons: M2-posh - M2-v8ens6 and M2+OCT-posh - M2+OCT-v8ens6
  (paired, same images), plus the P3-E8 pairs.
Hypothesis: better MA maps -> mild-DR sensitivity up; QWK about unchanged (image branch dominates); SE features worse (DDR SE -12.1).
Code: code/stage_c/p3e9_posh_evidence.py -> results/stage_c_posh/evidence_poshF_<set>.csv; code/stage_c/p3e9_tables.py ->
  results/stage_c_posh/P3-E9_tables.json. Reported whatever the result; nothing is selected on test.
AMENDMENT P3-E9 (2026-12-17, before any grading number; only runtime of a 3-image smoke on DDR valid was looked at): the Paper 2
  inference (seg with flips + separate tower pass) took ~20 s / image on the shared GPU (~45 h for 8,100 images). For compute only, the
  seg channel is taken from the same single forward pass as the towers (tiled_sa, tiles 512, overlap 0.25, no flips). Everything else
  as pre-registered. Run in 3 shards (SHARD=i/3), merged before fitting.

## 2026-12-21 — R4 PRE-REGISTRATION (supervisor review comment 4, before any run): pipeline verification beyond five images
Comment: the pipeline was checked against the saved predictions on five DDR test images only, and one exceeded the 1e-4 tolerance.
Code: code/pipeline/cuanet_pipeline_v10.py UNCHANGED (frozen components, w 0.25, c80 from fusion_p3final.pkl), called by
code/review/run_pipeline.py (sets torch determinism flags only when DET=1) and driven by code/review/r4_verify.py.
Reference: results/stage_c/P3-E8b_preds.npz, ddr_lf M2+OCT (names ordered as code/pipeline/select_te1.py).
R4a (cause of the deviation): the five T-E1 images (te1_pick.json), each run 3 times in default mode and 2 times in deterministic mode
  (cudnn.deterministic=True, benchmark=False, torch.use_deterministic_algorithms(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8).
  Reported: run-to-run max |dp| within each mode, and max |dp| against the saved probabilities.
R4b (scale): 100 images drawn from the 3,630 leakage-free DDR test names with numpy default_rng(2026) (rng.choice, no replacement),
  default mode, one run each. Reported per image: max |dp| vs saved; share within 1e-4 and within 1e-3; agreement of grade (argmax),
  of the referral decision (confidence >= c80) and max confidence difference. Images stopped by the quality gate (P(ungradable) >= 0.117,
  not part of the Paper 3 evaluation) are counted and reported separately. Nothing is refitted; no thesis table number changes.
Results go to results/review/R4/ and are reported in the thesis whatever they are.
RESULT R4a (2026-12-21): run-to-run max |dp| = 0 for all five images in BOTH default and deterministic mode (3 + 2 runs each); vs saved
  4.7e-6, 3.3e-5, 3.2e-4, 5.4e-6, 4.0e-5 (identical to T-E1). -> The T-E1 explanation "GPU nondeterminism" is NOT supported: the pipeline is
  exactly reproducible. Post-hoc analysis (not pre-registered): re-fusing the SAVED inputs reproduces P3-E8b to 1e-16, so the deviation
  comes from the inputs that the single-image pipeline recomputes through its own preprocessing (temporary JPEG crop for the image branch,
  single-image tiling): image-branch probabilities differ from the saved batch values by up to 1.4e-4, OCT features by up to 6e-4 (relative).
  Thesis text Section 4.5.1 must be corrected accordingly. R4b continues unchanged.
RESULT R4b (2026-12-22): 100 images; 2 stopped by the quality gate (not in the Paper 3 evaluation), 98 compared, 0 failures.
  max |dp| vs saved: median 2.3e-5, max 1.7e-3; within 1e-4: 82/98, within 1e-3: 97/98. Same grade 98/98, same referral decision 98/98,
  max confidence difference 1.7e-3. Summary: results/review/R4/R4_SUMMARY.md.

2026-12-22 R4c AMENDMENT (user request, after R4b was seen): run the unchanged pipeline on ALL 3,630 leakage-free DDR test images,
  queued after R2 finishes. Same driver (run_pipeline.py, default mode); 2 parallel workers (image index mod 2); images already run in
  R4a/R4b are reused (run-to-run difference was 0). Reported: same metrics as R4b over all images, plus QWK / accuracy / referral rate of
  the pipeline outputs against those of the saved predictions on the same images. Reported in the thesis whatever the result.
- 2026-12-22 12:40 R2/R4c AMENDMENT (compute only): both queues were killed at session end on 21 Dec 21:53 (ddrctrl_s1 after epoch 8; R4c not started). Relaunched with setsid; ddrctrl_s1 resumes from latest.pt (train_pbr.py is resumable). No method change.
- 2026-12-22 R2 AMENDMENT (compute only): ddrctrl_s1 stopped after epoch 8 on 21 Dec ~21:53 (process ended, no Python error); resumed from its epoch-8 checkpoint on 22 Dec 12:36 (train_pbr.py resume). No method change; data order after the resume may differ from an uninterrupted run.
- 2026-12-22 13:10 R2/R4c AMENDMENT (compute only): machine rebooted at 12:44 (uptime), killing ddrctrl_s1 after epoch 9 and the queued R4c script; both relaunched unchanged (train_pbr.py resumes from its last epoch checkpoint).
RESULT R2 (2026-12-22 19:2x): DDR test, 3 seeds each (PoSh-Net ddrsa@3 vs ddrctrl@3 / ddrfull@3), pooled AUPR, bootstrap 2000:
  PoSh - Control: MA +1.7 [+0.7, +2.7]*, HE +2.8 [-0.3, +5.7], EX +3.3 [-0.2, +6.6], SE -16.8 [-23.8, -9.2]*.
  PoSh - Point only: MA +3.7*, HE +0.0, EX +1.7*, SE -11.6*. Control@3: 17.3/52.2/58.6/53.4; point only@3: 15.3/55.0/60.2/48.2.
  vs thesis Table 4.10 (3 vs 1 seed): MA gain stays significant (+2.6 -> +1.7); HE (+4.7*) and EX (+3.7*) are no longer significant.
  Summary: results/review/R2/R2_SUMMARY.md. To be reported in Table 4.10 / Section 4.3.1.
- 2026-12-21 R3 (supervisor review comment 3; descriptive, saved predictions only, no refit): fixed referral threshold c80 = 0.9345
  (fusion_p3final.pkl, DDR-validation 20% quantile) applied to M2+OCT on every test set. Referred: DDR leakage-free 29.3%, Messidor-2 59.5%,
  IDRiD 60.2%. QWK on kept images: 0.970 / 0.807 / 0.411 (all graded: 0.897 / 0.654 / 0.433). The 20%-quantile rows reproduce Table 4.17
  exactly. Code: code/review/r3_fixed_threshold.py -> results/stage_c/R3_fixed_threshold.json.
- 2026-12-22 23:58 R4c AMENDMENT (compute only): ~106 of the first ~457 images failed with CUDA out-of-memory on the shared GPU (no output written). r4_full.py now retries each image up to 4 times (90 s pause); workers restarted; finished images are kept and failed ones are redone. No method change.

- 2026-12-23 13:50 R4c AMENDMENT (compute only): workers had stopped (last output 2026-12-23 13:11, no error line; GPU was being cleared). Restarted with 3 workers (index mod 3); finished images are kept.

## 2026-12-23 — REV P3 PRE-REGISTRATION (supervisor review of Paper 3, 23 Dec; before any new result). Order of work: Paper 1, then 2, then 3.
CPU (saved probabilities/features, no refit unless stated): P3-1/2/8 trade-offs and direct M2+OCT vs M1 on DDR with paired bootstrap CIs;
 P3-3 decision-boundary control: per-class log-bias offsets of the image branch tuned on DDR validation to match the validation mild-DR
 sensitivity of M2+OCT, then test precision, F1 and referable-DR sensitivity vs M2+OCT; P3-5 precision/recall/F1 for all five grades;
 P3-9 Brier score added (fixed-threshold referral done in R3); P3-10 IDRiD train vs test: grade mix, image size/format/brightness, label
 order, preprocessing check; P3-14 predicted-thickness features vs IDRiD macular-edema labels (train/test); P3-16 fusion weights per grade
 with bootstrap stability and examples where evidence corrects or worsens the grade; P3-17 ablations (lesion only, thickness only, each
 lesion group) and one non-linear model (gradient boosting, fitted on DDR validation with 5-fold CV for its two hyper-parameters);
 P3-18 validation split sizes per grade and a cross-fitted check (5-fold on validation) of the fusion; P3-21 Holm correction and
 patient-level resampling where both eyes exist (Messidor-2).
GPU: P3-4 image branch with class-balanced and ordinal loss (same recipe otherwise); P3-6 lesion module retrained without DDR test
 images (or comparison based on the image branch only); P3-7 two strong baselines on the same split (RETFound fine-tune; joint
 lesion-grading network); P3-11 all 516 IDRiD images (lesion evidence for the 413 training images); P3-13 one more external set not
 used for any decision (candidate APTOS 2019 or FGADR, needs download by the user); P3-21 three more image-branch seeds;
 P3-24 parameters, time and memory; P3-25 visual examples incl. Messidor-2 and IDRiD failures. Reported whatever the result.
- 2026-12-23 16:35 R4c AMENDMENT (compute only): workers stopped at 13:52 (all GPU jobs were cleared) and the machine rebooted at 16:30; restarted with 3 workers. Finished images kept.
- 2026-12-23 16:55 R4c AMENDMENT (compute only): machine hung again 16:39 (RAM pressure from several jobs). Restarted with 2 workers, each capped at 5 GB RAM (systemd scope).
- 2026-12-23 THESIS v7: corrections from the paper reviews that need no training (claims on targets/labels, 0.899, U sigma 60, duplicates, thickened region, referral CI, within-trial error, DDR partial-label caveat, point-only definition, DDR test reuse, Stage C trade-off, leakage note, thickness-feature naming), third person, 'same protocol' wording. Backup: thesis/final/src/before_review2_1223.
- 2026-12-24 19:03 machine restarted three times by orderly shutdowns (18:46, 18:52, 18:55; journal shows shutdown.target, no OOM). Restarted R4c, REV v3 queue (+P2 chain), FairVision extraction (12 workers) and chain; all resume from finished outputs.
### 2026-12-25 02:38 R4c completion (compute only)
R4CALLDONE at 02:32 with 3,628/3,630: two images (20170612205028509, 20170613152423477) exhausted the 4 OOM retries while P2 shared the GPU. Rerun unchanged with one worker (r4_full.py 0 1; finished images are skipped).

### 2026-12-25 02:40 RESULT R4c (results/review/R4/R4c_SUMMARY.md)
Unchanged pipeline on all 3,630 DDR leakage-free test images: 74 stopped by the pipeline quality gate; 3,556 compared with the saved M2+OCT predictions. Same grade 3,556/3,556; same referral 3,555/3,556 (one image with confidence exactly at the threshold 0.9345). Max |dp| median 1.8e-5, 95th pct 3.2e-4, max 1.5e-2. QWK 0.901 / acc 87.6% for both; referred 28.3% both.

### 2026-12-25 10:52 Revision code pushed to the public GitHub repos (user request)
fundusthick: 10 commits (src/revision/{common,audit,design,analyses,robustness,v3_targets,v3_eval,external_fairvision}, results/revision, README section). posh-net: rev_p2_train_queue.py. cuanet-grading: R2/R3/R4 scripts and R4/R4c summaries (4 commits). Author Sohaib Sulman only.

