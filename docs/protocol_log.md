# Protocol log (each entry written BEFORE the test result is read)

## 2026-11-20  P2-E1  M2MRF-metric rescoring (no training)
Hypothesis: the PBR-head MA gain holds under the M2MRF 11-threshold AUPR used by published tables.
Data: saved IDRiD-test predictions in v9 stage_b/results (scale 0.40, 3 seeds; control w=0 vs PBR w=0.5; also abl_s3 vs abl_s5).
Report: both metrics, paired image bootstrap (2000, seed 0). No adoption decision (evaluation only); result reported whatever it is.
RESULT (read after entry): ours +2.8 [+0.7,+4.7]; M2MRF +1.1 [-1.5,+3.1] (n.s.). abl: ours +3.4 [+1.3,+5.6]; M2MRF +0.9 [-1.6,+3.2].
Note: rendered-disc probabilities sit mostly below 0.1, which the 11 thresholds (step 0.1) cannot resolve. Report both metrics in thesis.

## PLANNED (rules fixed now)
P2-E4  IDRiD 5-fold CV (81 imgs, official 27 test spread over folds), control vs PBR-Net, 3 seeds, scale 0.40, final recipe.
       Report per-fold + mean±sd MA AUPR/Dice/IoU (both metrics); head effect CI by pooled image bootstrap. No adoption; evaluation.
P3-E0  Sanity: ResNet-50 and ConvNeXt-T with the exact Stage C preprocessing on DDR; test on DDR + IDRiD grading (103/516).
       Duplicate check DDR train vs test: pHash Hamming <= 6 or embedding cosine > 0.97; report counts; re-test without duplicates.
P1-E1  Duke DME (Chiu 2015): score the existing rule-based ILM/BM extractor against both graders (boundary MAE um);
       train 2D U-Net layer+fluid net, leave-one-patient-out. Adopt network targets only if boundary MAE < rule-based.
P1-E2  En-face thickened-region (>300 um) and IRF masks on OLIVES as extra Stage A heads; same folds as the paper;
       report Dice/AUPR with patient-cluster bootstrap. Existing thickness/biomarker heads unchanged.

## 2026-11-20  P2-E4 fixed details (before any CV run)
Folds: derived/idrid_cv/folds.json (random seed 0; 17/16/16/16/16; validation 10 per fold, seed 100+k). Recipe = v7 IDRiD-only
(ADE20K init, 30 ep x 20 repeats, lr 6e-5 (head x10), batch 4, scale 0.40, epoch chosen on fold validation MA AUPR).
Primary comparison: 3-seed ensembles, PBR at w = 0.5 (value fixed by the paper's validation) vs control at w = 0; all w also saved.
Metrics: pooled MA AUPR (ours + M2MRF), Dice, IoU; per fold and mean +- sd; head effect CI by image bootstrap over all 81 images.

## 2026-11-20  P1-E1 step 3  rule-based ILM/BM on Duke DME (evaluation only)
Rule-based extractor unchanged; only Duke's 255-valued export padding set to 0 before it (format, not tuning).
RESULT: ILM MAE 8.9 / 8.1 um (grader 1 / 2), BM 9.8 / 10.4 um; inter-grader 4.9 / 4.9 um; 110 B-scans, 10 subjects, CI by subject bootstrap.

## 2026-11-20  P1-E1 network (before training)
Plain U-Net, 9 region classes + fluid, grader-1 labels, 5-fold by subject (folds fixed seed 0), 150 epochs, seeds 0/1/2.
Report ILM/BM MAE and pooled fluid Dice vs both graders, inter-grader ceiling (fluid Dice 0.689; boundaries 4.9 um).
Adoption for OLIVES targets: network ILM and BM MAE vs grader 1 both below rule-based (8.9 / 9.8 um), mean of 3 seeds.

## 2026-11-20  P1-E2a  en-face thickened-region segmentation from the existing Stage A model (no retraining)
Prediction: per grid cell p = P(thickness > 300 um) = 1 - Phi((300 - mu) / sigma) from the saved out-of-fold odf_ebrx test maps
(5 folds, every OLIVES visit tested once). Target: OCT-derived thickness map (thick_fixed) > 300 um, cells with valid OCT only.
Metrics: pooled AUPR, Dice at p >= 0.5, per-visit Dice on visits with any thickened cell; patient-cluster bootstrap 2000.
Baseline: mu-only mask (mu > 300). Threshold 300 um fixed in advance (plan); no tuning on test.

## 2026-11-20  P2-E5  zero-shot external MA / lesion tests (before any external result is read)
Data: e-ophtha-MA (381 images; 148 with MA masks, 233 healthy) and MAPLES-DR (198 Messidor-1 images; MA/HE/EX + CWS as SE).
Models (unchanged, IDRiD-trained only): (a) final IDRiD model a24_c3 (8 models at 0.40 + 3 at 0.55, MA averaged over scales, w 0.5);
(b) head effect: idronly04_ctrl s0-2 (w 0) vs idronly04_pbr s0-2 (w 0.5).
Scale rule (physical size, fixed now): per image scale = 0.40 (0.55) x 3411 / FOV diameter of that image (IDRiD median FOV 3411 px).
Report pooled AUPR (ours + M2MRF), Dice, lesion-level recall/precision and FROC; paired bootstrap for (b). No model selection on these sets.

## 2026-11-20  PLANNED  P2-E5b  in-domain training on the external MA sets (after the zero-shot results are recorded)
MAPLES-DR: official split (138 train / 60 test); 10 train images held out for epoch/w selection; test read once.
e-ophtha-MA: no official split -> 5-fold CV by image, folds fixed (seed 0) before training; healthy images kept in every fold.
Recipe = IDRiD PBR-Net recipe (ADE20K init, scale by FOV rule), control (w 0) vs PBR (w 0.5), 3 seeds. Zero-shot rows stay separate.

## 2026-11-20  P1-E1 network, seed 0 result + POST-HOC read-out change
Pre-specified read-out (first pixel class>=1 / ==8): ILM 92.8 um, BM 116.8 um, fluid Dice 0.363 (vs g1) -> read-out broken by isolated noise pixels.
POST HOC (decided after seeing seed-0 test numbers; reported as such): longest contiguous retina run per column, fluid kept inside it.
Seed 0 re-scored: ILM 14.1 / 14.0 um, BM 12.0 / 12.6 um (g1/g2); fluid Dice 0.526 / 0.542 (inter-grader 0.689).
Adoption rule (network boundaries < rule-based 8.9/9.8 um) NOT met -> OLIVES thickness targets stay rule-based (Stage A unchanged).
The network is used only for the fluid masks (the rule-based method has no fluid output). Seeds 1-2 scored with the same post-hoc read-out.

## 2026-11-20  PLANNED (rules fixed before any run)  P2-E6 DDR recipe + P2-E4b IDRiD lesion specialists in CV
P2-E6 DDR (segmentation table only; Stage C grading keeps the old evidence models, so no thesis grading number changes):
  arms, 3 seeds each, scale 0.58, ADE20K init (no DDR/baseline init), 30 epochs x 3 repeats, lr 6e-5 (head x10), batch 4:
  (a) ddrfull: PBR-Net, all four lesions, pbr_w 0.5;  (b) ddrma: MA specialist (loss on MA channel only) + PBR head, pbr_w 0.5.
  Epoch chosen on DDR validation MA AUPR (as before). Adoption: 3-seed mean validation MA AUPR above the current DDR PBR models
  (ma_pbr s0-2). Test (225) read once per adopted arm; w = 0.25 (fixed by the paper's DDR validation) primary, other w saved.
  Next steps (IDRiD-teacher label completion, incompleteness loss) only after (a)/(b), each with its own entry.
P2-E4b IDRiD CV lesion specialists: per fold, HE and SE specialists (loss on that channel only), 3 seeds, scale 0.40, same recipe,
  epoch chosen on fold validation AUPR of that lesion. Pre-specified CV final model per fold: MA and EX from the PBR-Net 3-seed
  ensemble (w 0.5), HE from the HE-specialist ensemble, SE from the SE-specialist ensemble. Reported next to the plain ensembles.

## 2026-11-20  P1-E1 reference: Chiu 2015 automatic outputs (shipped in the Duke .mat files), same metrics as ours (vs grader 1)
ILM / BM MAE (um): ours rule-based 8.7 / 9.0; Chiu DME KR+GTDP 5.7 / 5.1; grader 2 4.9 / 4.9.
Total thickness |diff| (um): ours 15.8; Chiu 5.6; grader 2 6.8.  Fluid Dice pooled: Chiu 0.627, our U-Net s0 0.526, grader 2 0.689.
Rule-based ILM bias -1.4 px (too high), BM error doubles under fluid (14.6 vs 7.4 um). LOSO integer offset: ILM 7.6, BM 8.1 um.
Note: the Chiu paper reports per-layer thickness differences only (overall 5.22 +- 5.81 um; inter-manual 4.30 +- 2.38 um).

## 2026-11-20  Priority change (no result read)
P2-E5b in-domain MAPLES/e-ophtha training DEFERRED (does not fix a weakness). P2-E6 DDR retraining and P2-E4b IDRiD specialists
now start as soon as the Duke U-Net and the MAPLES re-evaluation finish, in parallel with the IDRiD CV (rules unchanged).

## 2026-11-20  P1-E1b graph-search (GTDP-style) refinement of the rule-based ILM/BM (no training), Duke DME vs grader 1
code/gtdp_boundaries.py: min-cost path in a +-band around the rule estimate, directional vertical gradient cost, moves <= 2 px/col.
band 6: ILM 5.8, BM 5.6, thickness 8.6 um.  band 10: ILM 5.3, BM 5.3, thickness 7.8 um.  (rule-based 8.7 / 9.0 / 15.8;
Chiu 2015 5.7 / 5.1 / 5.6; inter-grader 4.9 / 4.9 / 6.8). The band was compared on Duke itself -> Duke is a development set for
this choice; both bands reported. Next: apply band 10 to OLIVES only if the user approves the Stage A rebuild.

## 2026-11-20  STAGE A v2 PRE-REGISTRATION (written before any OLIVES result of the new targets is read)
Decision fixed now: Stage A v2 = Stage A v1 with ONE change, the OCT boundaries (rule-based + graph-search refinement, band 10,
validated on Duke: ILM 5.3 / BM 5.3 um vs 8.7 / 9.0). Same model (odf_ebrx), recipe, seeds, 15-network ensemble and patient folds.
v2 is the reported Stage A whatever its OLIVES numbers are; v1 stays as the ablation row ("rule-based targets"). No mixing:
all v2 files live in phase32/stage_a_v2; v1 files in v7/v9 are read-only. Stage C M2+OCT is recomputed from v2 in its own folder
and reported next to the v1-based M2+OCT. Target check (no model): OCT-derived CST vs clinical CST (759 visits), v1 r 0.824 / MAE 23.8.

## 2026-11-20  STAGE A v2 SCOPE (fixed before any v2 model result; reason: the IR foundation-token caches of the v1 ensemble
members were deleted and OCTCube/RETFound-Green token encoders cannot be rebuilt within the deadline)
Like-for-like target ablation on the two token-free models, 3 seeds each, 5 patient folds, identical recipe:
  odf_ebrx (our U-Net + heteroscedastic NLL+SSIM + biomarker head; the model behind the Stage C OCT-transfer features) and
  odf_ebr (Ebrahimi baseline, MSE+SSIM). Arms: v1 targets (rule-based) vs v2 targets (graph-search). Seed 0 v1 runs reused from v7;
  seeds 1-2 for v1 retrained here (stage_a_v2/v1_seeds). Primary: out-of-fold clinical CST r, MAE, ci-DME AUROC of the 3-seed means,
  paired patient bootstrap. Reported whatever the sign. The v1 ens15 headline stays unchanged and is not mixed with v2.
Stage C: OCT-transfer features recomputed from v2 odf_ebrx fold models; M2+OCT(v2) fitted exactly like M2+OCT(v1) and reported beside it.
2026-11-20 16:40  Stage A v2 run 1 aborted before any result was read: 1,759 visits (TREX DME arms) had no OCT on disk (partial
extraction); targets covered 18% vs 42%. Fixed by extracting TREX DME from Datasets/OLIVES.tar; maps/targets/training restarted from scratch.

## 2026-11-20  Leakage check (no results involved)
Stage A OLIVES: 87 patients, 0 in more than one fold; validation fold k+1 is also patient-level; v2 targets keep the v1 folds.
MAPLES official split: no train/test overlap. e-ophtha in-domain folds were split by image and 104 of 143 folders crossed folds ->
regrouped by folder (no folder crosses folds); this run had not started (deferred), so no result was affected.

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

## 2026-11-21  P1-E1c  better Duke boundaries without training (written before any P1-E1c result is read)
Problem: P1-E1b chose band 10 on Duke itself (Duke = development set). Fix + improvement: leave-one-subject-out (LOSO) selection.
Candidates per boundary (ILM, BM separately): Gaussian sigma {(1,2),(2,3),(3,4)}, band {6,10}, second pass (none / +-3 px band, sigma (1,1.5)),
sub-pixel parabolic peak (off/on), median smoothing of the path (off / 5 columns); plus a constant offset = median signed error.
For each held-out subject: choose the config and offset on the other 9 subjects (mean of subject-mean abs error), apply once to the
held-out subject. Report LOSO ILM / BM / thickness error vs grader 1 (and grader 2), next to Chiu 2015 (5.7/5.1/5.6) and inter-grader
(4.9/4.9/6.8). The LOSO number is the headline; the old band-10 number stays as the development result.
RESULT P1-E1c (LOSO, 10 subjects, vs grader 1): ILM 4.77 um | BM 5.01 um | thickness 7.28 um (vs grader 2: 4.79 / 5.70 / 7.89).
Chosen in all 10 folds: band 10, sub-pixel peak on, 5-column median; sigma (3,4) ILM (9/10), (2,3) BM (10/10); no second pass;
offsets ILM about -0.4 px, BM about +0.05 px. vs Chiu 2015 5.7 / 5.1 / 5.6 and inter-grader 4.9 / 4.9 / 6.8: ILM and BM at or below
inter-grader level; thickness still above Chiu. OLIVES targets are NOT rebuilt with this (no time to retrain Stage A; v2 targets stay).

## 2026-11-21  P1-E4  Stage A v3 = OLIVES targets rebuilt with the P1-E1c LOSO boundaries (written before any v3 result)
Same recipe as v2 (odf_ebrx and Ebrahimi ebr, seeds 0-2, same patient folds), only the boundary extractor changes (gtdp_boundaries.refine_v3).
Separate folder stage_a_v3; v1/v2 results untouched. Comparison: v3 vs v2 3-seed out-of-fold clinical CST r / MAE / ci-DME AUROC,
paired patient bootstrap; target check (OCT CST vs clinical CST) first. Adopt v3 for later stages only if CST MAE is lower and the
AUROC is not lower by more than 0.01; otherwise v2 stays. Queued after the v2 oversampling arm.

## 2026-11-21  P1-E5  ours (ebrx) vs Ebrahimi (ebr) on v2 - POST HOC analysis (v2 test results already seen)
3-seed: ebrx r 0.714 / MAE 31.2 / AUROC 0.925; ebr 0.742 / 29.9 / 0.937; 6-net ebr+ebrx 0.740 / 29.8 / 0.935.
Only ebrx gives an uncertainty: SD-error rho 0.293; MAE on the 80% most certain visits 22.0 um (ebr has no SD).
Hybrid (6-net mean, ebrx SD for referral): MAE 29.8 all, 23.2 @90%, 21.2 @80%, 20.6 @70%.
PRE-REGISTERED for v3 (before any v3 result): final FundusThick = 6-net ebr+ebrx mean with the ebrx SD; report all visits and 80% most certain.

## 2026-11-21  P1-E6  does the OCT-supervised Stage A see DME on COLOUR fundus? IDRiD grading DME labels (before any result is read)
Model unchanged: v7 odf_ebrx 5 fold models via ft_ddr.py (DDR->IR-like: central 30 deg, one channel, intensity matched to OLIVES IR).
Only the input channel varies: green (current), red, gray (luminance). Label: IDRiD "Risk of macular edema" (0/1/2); DME = grade >= 1.
Primary score = ft_cst (predicted central thickness). Channel chosen by AUROC(ft_cst, DME) on the 413 TRAIN images; the chosen
channel is scored ONCE on the 103 TEST images (AUROC with bootstrap CI; also grade-2 AUROC). Secondary: logistic regression on the
8 ft features, fitted on train, scored on test. Train and test written to separate files (names collide in IDRiD).
RESULT P1-E6: train AUROC(ft_cst, DME>=1) green 0.510 | red 0.575 | gray 0.504 -> red. TEST once (red, n=103): ft_cst AUROC 0.656
[0.546, 0.759], grade-2 0.650; logistic on 8 ft features (fit on train) 0.753 [0.655, 0.838].
Reading: the current green-channel transfer carries almost no DME signal on colour fundus (0.51); red, the channel closest to
near-infrared, carries a weak but above-chance signal. Caveat: IDRiD DME grade is defined by hard exudates near the fovea, not by
measured thickness. Implication: Stage C OCT features should be recomputed with the red channel (choice made on IDRiD-train).

## 2026-11-21  P3-E5  M2+OCT with red-channel OCT features (channel chosen in P1-E6 on IDRiD-train; before any DDR result is read)
Recompute the 8 FundusThick features on DDR valid + test with FT_CHANNEL=red (same models, crop, intensity matching). Fit exactly as
v9 oct_fusion.py (DDR validation, test once), report M2 vs M2+OCT(red) on the leakage-free and official test, next to the v9 green
row (M2+OCT 0.8962 lf). M2+OCT(red) replaces the green row only if its validation-CV log-loss is not worse; reported either way.
RESULT P3-E5: green row reproduced exactly (lf M2+OCT 0.8962). Validation CV log-loss: M2 0.1661 | +OCT green 0.1644 | +OCT red 0.1634
-> red ADOPTED (rule). Leakage-free test (3,630): M2 0.8935 -> M2+OCT(red) 0.8975 (green 0.8962); dQWK +0.0040 [-0.0002, +0.0081];
moderate sens +1.7 [+0.8, +2.7], referable sens +1.0 [+0.3, +1.7], accuracy +0.47 [+0.06, +0.88]; mild -1.2 [-4.9, +1.8] (n.s.).
Official test (3,759): M2+OCT(red) 0.8968, dQWK +0.0040 [0.0000, +0.0083]. Features: results/stage_c_red/ft_ddr_red.csv.
NOTE 2026-11-21 00:55: e-ophtha/MAPLES 'final model' (11-net) zero-shot rows stopped (~8 h each on shared GPU, blocked MAPLES+DDR); deferred to after P2-E6 (run_deferred_finals.sh). Head-effect rows unaffected.

## 2026-11-23  RESULTS P1-E3 (oversampling) and P1-E4 / P1-E5 (Stage A v3); code stage_a_v3/code/eval_v3.py, output stage_a_v3/results/eval_v3.txt
Note: the machine was off from about 2026-11-21 09:00 to 2026-11-23 08:56. Stage A v2-OS and v3 had finished before; CV / DDR resumed from DONE files.
P1-E3 (validation only, 3 seeds): overall val map MAE 32.97 -> 33.10, thick visits (OCT CST > 400, n 96) 99.95 -> 100.22 -> NOT adopted.
  Test, reported anyway: v2_ebrx_os r 0.726 / MAE 30.4 / AUROC 0.927 vs v2_ebrx 0.714 / 31.2 / 0.925; dMAE -0.8 [-4.0, +1.5] (n.s.).
P1-E4 target check (OCT CST vs clinical CST, 759): v2 r 0.841 / MAE 16.4 / AUROC 0.987; v3 0.835 / 16.6 / 0.986 (about equal).
P1-E4 3-seed clinical CST (759 visits): ebrx v2 0.714 / 31.2 / 0.925 -> v3 0.736 / 30.5 / 0.932 (dMAE -0.7 [-4.9, +2.1]);
  ebr v2 0.742 / 29.9 / 0.937 -> v3 0.742 / 29.8 / 0.934 (dMAE -0.1 [-1.3, +1.1]). Both meet the rule (MAE lower, AUROC drop <= 0.01) -> v3 ADOPTED. All gains n.s.
P1-E5 final (6-net ebr+ebrx mean, ebrx SD): v2 r 0.740 / MAE 29.8 / AUROC 0.935 / MAE@80% 21.2; v3 r 0.746 / MAE 29.5 / AUROC 0.938 / sens 80 / spec 92 / MAE@80% 21.6.
  v3 - v2 final: dMAE -0.3 [-2.0, +1.0], dAUROC +0.003 [-0.008, +0.015] (n.s.). v3 ebrx vs v3 ebr: dr -0.006 [-0.039, +0.021] (gap closed, n.s.).
FundusThick for the thesis = v3 final (6-net mean + ebrx SD).
RESULT P1-E1 network, 3 seeds (post-hoc read-out, p1e1_rescore_unet.py; mean of seeds 0-2): ILM 15.3 / 15.3 um, BM 13.5 / 14.1 um (g1/g2),
  fluid Dice 0.526 / 0.542 (seeds 0.526, 0.493, 0.559 vs g1). Chiu 2015 fluid Dice 0.627, inter-grader 0.689. Boundaries stay graph-search (P1-E1c).
2026-11-23 Paper 1 v2: Duke fluid U-Net moved to thesis only (not in paper); boundaries + en-face segmentation kept.
2026-11-23 Paper 1: figures qualitative, burden, calibration/decision removed from paper (numbers stay in text/tables); kept for thesis.

## 2026-11-23: Paper 1 revised after internal review (writing only, no new training)
- Reframed as benchmark + biomarker + calibrated referral; token fusion = ablation; colour transfer = exploratory. Four contributions, consistent.
- Conformal check (ens15_oof.csv, read-only): residuals out-of-fold; Mondrian marginal 92.6% driven by fold 0 (77.5%; other folds 91.9-99.4%); patient-bootstrap CI 87.9-96.8%; global U conformal 94.1%; bins 534/138/87.
- Cost: 4.84 M (base) / 5.03-5.12 M (token) params, 76 M for 15 nets, DeepRT 32.4 M; CPU 42 / 46 ms per image (4 threads, i7-14700, during training).
- Target stats: mean 326, SD 66 um (normalisation constants 280/60 not tuned).
- Backup: papers/p1/main_before_review.tex. Output: papers/out/Paper1_FundusThick_v3_*.

## 2026-11-23 (later): Paper 1 second internal review (calculation + writing only)
- Referral baselines (ens15_oof.csv, read-only): at matched burden 24%, refer by U sens 88.8 / kept MAE 21.6; by predicted CST 89.9 / 20.0; by closeness to 300 89.9 / 29.0. corr(U, pred CST) 0.80. -> referral by U is a negative result; removed from title/abstract claims.
- Model identity: Table 3 "single" = odf_ebrtok_multi (r 0.730, AUROC 0.911); Fig 4 aligned-token row = odf_ebrtok (0.720 / 0.904); Table 9 FundusThick = odf_ebrx 3-seed.
- Prediction range: max 654 um, 99th pct 489 um (no saturation at 420; reviewer claim not adopted).
- Added Arcadu 2019 (IOVS 60(4):852-857, doi 10.1167/iovs.18-25634, verified on Crossref). Fixed bib encoding.

## 2026-11-23 (later): Paper 1 third internal review (writing + bib only)
- Variant names: FundusThick-Base (odf_ebrx), -OCT (odf_ebrtok), -Multi (odf_ebrtok_multi, adopted single; Table 3/4 single rows verified: r 0.730, CST RMSE 47.9, MAE>400 116.8).
- Holm within Table 3 families: r (5 tests) Ebrahimi single adj p 0.08; AUROC (6 tests) adj p 0.057.
- Map metrics n=3,016: 22 visits with <500 valid target cells excluded (eval_metrics_p1.py rule).
- Bib: full author lists from Crossref/arXiv (no "others"); RETFound = main authors + consortium as group author; Sun pages 585-595.
- Target-version table moved to Appendix A.

## 2026-11-24 — queue interruptions (no change to protocol)
- 06:30: all six IDRiD CV fold-4 runs failed at start with CUDA OOM (shared GPU full). Restarted 08:37 (user approved); same commands.
- 16:39: desktop session logout stopped every queue (CV 28/30 at cv_f4_ctrl_s2 ep 11; specialists 14/30 at cvspec_f2_he_s2 ep 17). Restarted ~17:05 (user approved) as systemd --user units cuanet-cv / cuanet-spec / cuanet-finals; runs resume from latest.pt.
- Specialists resumed via run_p2e6_spec_resume.sh: identical train/eval commands; skips the finished DDR block and existing cvspec wgrid evals; appends to p2e6.log (backup: logs/p2e6_before_restart_2026-11-24.log).

## 2026-11-24  P2-E6 DDR retraining — outcome (rule from 2026-11-20 applied)
Validation MA AUPR, 3-seed mean (best epoch): ma_pbr (current) 0.381; ddrfull 0.321; ddrma 0.318 -> adoption rule NOT met for either arm.
Old DDR PBR models stay in Paper 2 / Stage C; nothing in the paper changes.
Note: run_p2e6_spec.sh evaluated the DDR test for both arms automatically (not gated by the rule): ddrfull w0.25 MA 14.1, mAP 43.8;
ddrma w0.5 MA 15.7 (MA only). These numbers are kept as a negative result (supplement/thesis only) and are not used for any choice.

## 2026-11-24 ~23:00  PLANNED (rules fixed before any run)  P2-E7a  PBR on all four lesions (user-approved scope exception)
Question: does the PBR head also help HE / EX / SE, or only MA? Evaluation only; no change to Paper 2 unless reported as a new row.
Model: PBR-Net + three extra PBR towers (HE, EX, SE), each identical to the MA tower (input: shared HR feature + that lesion's seg
logit; heat / offset / radius); the MA tower is unchanged. Targets: every connected component of a lesion = one blob (centre,
equal-area radius) from the native-resolution annotation. Loss: seg loss + pbr_w (0.5) x the PBR loss of each lesion (MA term
identical to PBR-Net). Recipe identical to P2-E4 (ADE20K init, scale 0.40, 30 ep x 20 repeats, lr 6e-5 head x10, batch 4).
Runs: IDRiD CV folds 0-4, seed 0 only (time); fold validation (10 imgs) for epoch choice = mean over the 4 lesions of the best-w AUPR.
Comparison (paired, same fold test images, same new eval script for all arms): cv_f{k}_ctrl_s0 (w 0) and cv_f{k}_pbr_s0
(MA w 0.5) vs pbrall_f{k}_s0 (all lesions w 0.5; w = 0.5 fixed now as for MA, other w saved). Metric: pooled AUPR per lesion
at native resolution over all 81 images; CI by image bootstrap. Answer "PBR helps lesion X" only if its 95% CI is above 0.
Runs in parallel with the HE/SE specialists on the shared GPU (user-approved).
2026-11-24 23:5x  P2-E7a launched as systemd --user unit cuanet-p2e7a (run_p2e7a.sh); smoke test OK (6.1 GB, eval pipeline checked on 1 image, smoke files deleted).

## 2026-11-24 23:30  P2-E7a AMENDMENT (user decision, after reading fold-0 VALIDATION only; no test image read)
Fold-0 validation (epoch 22) of the all-lesion arm: seg AUPR of EX/SE/HE and MA all below ctrl/pbr at the same epoch (EX 0.69 vs 0.88).
The all-lesion design confounds "PBR on lesion X" with a 4x larger auxiliary loss on the shared features. Change (user): one PBR
lesion per model, exactly like PBR-Net for MA. pbrall stops after fold 0 (kept and test-evaluated as a record, reported as such).
P2-E7b arms (each = PBR-Net recipe with the single PBR tower on lesion X instead of MA; pbr_w 0.5; ADE20K init; same recipe):
  pbrhe, pbrex, pbrse; IDRiD CV folds 0-4, seed 0; run order fold-major (f0 he/ex/se, f1 ..., so partial results are complete folds).
  Epoch selection: fold-validation best-w AUPR of lesion X (as PBR-Net selects on MA).
  Comparison (paired, fold test images, one eval script): lesion X AUPR of pbrX_f{k}_s0 at w 0.5 (fixed now; other w saved) vs
  cv_f{k}_ctrl_s0 seg; pooled over all 81 images; image-bootstrap 95% CI. "PBR helps X" only if CI > 0. MA and the other lesions reported too.
P2-E7b fairness fix (same session, before any P2-E7b run): ctrl / pbr were selected on MA, pbrX on lesion X -> selection asymmetry.
PRIMARY comparison therefore uses the FINAL-epoch weights (latest.pt, epoch 30) of every arm (ctrl, pbr, pbrhe, pbrex, pbrse): same
recipe, seed, folds, epochs and test images; no model selection at all. best.pt results are secondary.
2026-11-24 23:4x  P2-E7a stopped at fold 0 epoch ~24 on user request and its checkpoints deleted (not useful); fold-0 validation lines kept in runs/pbrall_f0_s0.log. No test image was read. Not reported in papers.
2026-11-24 23:22  P2-E7b launched (unit cuanet-p2e7b, run_p2e7b.sh); smoke test OK (4.3 GB; eval checked on 1 image; smoke files deleted).

## 2026-11-25 ~00:10  PLANNED (rules fixed before any run)  P2-E7c  single-lesion PBR on DDR (user request)
Arms: ddrpbrhe / ddrpbrex / ddrpbrse, seed 0; recipe = ddrfull (P2-E6): ADE20K init, scale 0.58, 30 ep x 3 repeats, lr 6e-5 (head x10),
batch 4, pbr_w 0.5; the single PBR tower on lesion X (train_pbr_sel.py). Epoch selection not used for the primary result.
Comparison: final-epoch weights (latest.pt) of ddrpbrX_s0 vs ddrfull_s0 (same recipe, PBR tower on MA, so its HE/EX/SE are plain
seg), DDR test 225 images read once per arm, lesion X AUPR at w 0.5 (fixed now; other w saved), native resolution, eval_pbrsel.py
--dataset ddr; image-bootstrap 95% CI; "PBR helps X on DDR" only if CI > 0. Starts after the HE/SE specialists finish and only when
>= 6 GB GPU memory is free (shared GPU).
2026-11-25 00:4x  P2-E7c queued (unit cuanet-p2e7c, waits for P2E4BDONE and >= 6 GB free). Code checked on CPU (DDR train 2 steps; DDR eval 1 image); smoke files deleted.
PLAN NOTE (user, not yet pre-registered): Experiment B (large-lesion head) to be run on IDRiD CV AND DDR, and scored on ALL four lesions
incl. MA (symmetric to PBR being tested on large lesions). Rules to be fixed in their own entry before any B run.

## 2026-11-25 07:55 — P2-E7b decision: no amendment, queue runs to completion
- Fold 0 test (latest.pt, w0.5 vs ctrl seg): HE 0.505 vs 0.503; EX 0.699 vs 0.796; pbrSE SE seg channel collapsed from epoch 2 (val/test SE seg AUPR ~0.001, prevalence level; MA also 0.332). Fold 1 pbrSE shows the same pattern at epoch 2.
- User decision: no fix / no re-run; all 15 P2-E7b runs complete as pre-registered. pbrSE collapse is reported as a training-instability outcome of the PBR tower on SE, not hidden or dropped.
- Thesis framing (user): PBR (small-lesion head) does not improve large lesions; Experiment B large-lesion head is expected to help HE/EX/SE and will be tested on MA too. Hypothesis to test, not an assumed result: no single head is best for all four lesions -> lesion-size-aware design.

## 2026-11-25 — P2-E8 (Experiment B) PRE-REGISTRATION: large-lesion head (SAC-SDR), queued before any result
- User request (25 Nov): add the new large-lesion head to the queue, per lesion like PBR, on IDRiD and DDR, and validate on the external sets.
- Head (code/stage_b/lg_model.py): Scale-Attentive Context tower with Signed-Distance Rendering on ONE lesion. Decoder 1/4 feature (768 ch) -> 1x1 to 128 + DETACHED lesion logit -> ASPP (1x1, 3x3 d6/d12/d18, image pooling; DeepLabv3, arXiv:1706.05587) -> per-pixel softmax attention over the 5 branches (Attention to Scale, CVPR 2016) -> upsample + HR feature -> truncated signed distance map (T = 32 input px, tanh) -> render = sigmoid(-32 sdm) (SDM regression + Heaviside, Xue et al. AAAI 2020). Tower loss = L1(SDM) + soft Dice(render), weight lg_w 0.5. Inference p = (1-w) seg + w render on that lesion only. Logit detached as a design choice after the P2-E7b pbrSE collapse (PBR towers unchanged).
- Training (train_lg.py): identical to P2-E7b (PBRCropsM crops/aug, ADE20K init, 30 ep, repeat 20 IDRiD / 3 DDR, lr 6e-5, lg_* x10, batch 4, seed 0).
- Runs: IDRiD CV 5 folds x lg{ma,he,ex,se} = 20; DDR ddrlg{ma,he,ex,se} = 4 + NEW DDR control ddrctrl_s0 (train_pbr.py, pbr_w 0, same recipe as ddrfull) so DDR has a no-tower baseline like IDRiD ctrl.
- Eval (eval_lg.py), PRIMARY = latest.pt (epoch 30) for every arm, native-resolution scoring, w grid saved:
  * IDRiD fold test (pooled over 5 folds): lesion X of lgX at w 0.5 vs ctrl seg (w 0); image-bootstrap paired 95% CI. Also vs pbr arms (pbr MA, pbrX).
  * DDR test (225): lgX at w 0.5 vs ddrctrl seg; also vs ddrfull / ddrpbrX.
  * External zero-shot (never used for training/selection), each arm = mean of its 5 IDRiD-CV fold models: e-ophtha MA (381; ctrl, pbr, lgma), e-ophtha EX (82; ctrl, pbrex, lgex), MAPLES-DR (198; all 9 arms, 4 lesions). Image scaled by FOV to IDRiD s04 size.
- Hypothesis (to test, not assumed): lgHE/lgEX/lgSE beat ctrl on their lesion; lgMA does not beat ctrl/PBR on MA -> no single head best for all lesions. Any outcome reported, including lgMA helping or lg towers not helping.
- Secondary only: best.pt, w != 0.5, seg-only (w 0) of tower models.
- Queue: cuanet-p2e8a (after P2E7BDONE): IDRiD folds 0-2. cuanet-p2e8b (after P2E7CDONE): ddrctrl, DDR lg x4, DDR eval, IDRiD folds 3-4, then external evals after P2E8ADONE. Each training waits for >= 6 GB free GPU.
- Smoke tests (CPU, 25 Nov): train_lg 2 steps + validation OK; eval_lg on 1 IDRiD image OK; external loaders: e-ophtha MA 381 (148 annotated), e-ophtha EX 82 (47 annotated), MAPLES 198 (4 lesions).

## 2026-11-25 — P1-E1d (written before running): OCT retina-region segmentation metrics on Duke DME
- User request: report the Stage A OCT boundary extraction also as a segmentation result (thesis = multimodal DR segmentation).
- No training, no new selection: the P1-E1c LOSO boundaries (config + offset chosen per held-out subject on grader 1) define the retina region [ILM, BM) per A-scan. Dice / IoU vs grader 1, vs grader 2, and grader 1 vs grader 2 as reference; columns where both graders drew both boundaries; per-subject pooled, mean over 10 subjects, subject-bootstrap 95% CI. Code: code/p1e1d_region_dice.py -> results/P1-E1d_region_dice.json.
- Caveat fixed in advance: a full-retina region Dice is dominated by the retina interior and will be close to 1; the boundary / thickness errors (P1-E1c) stay the headline, Dice is supplementary. OCT fluid segmentation not done (future work).
RESULT P1-E1d (110 B-scans, 10 subjects, 58,164 columns): retina-region Dice / IoU [subject-bootstrap 95% CI]
  extractor vs grader 1: 0.9860 [0.9838, 0.9876] / 0.9724 | vs grader 2: 0.9850 [0.9826, 0.9869] / 0.9705 | grader 1 vs grader 2: 0.9859 [0.9850, 0.9868] / 0.9722.
  Extractor-to-grader agreement equals inter-grader agreement (as for the boundary errors). Supplementary to P1-E1c, as pre-stated.

RESULT P2-E4 head-effect CI (pre-registered: pooled over all 81 test images, image bootstrap; computed 2026-11-25 by code/stage_b/summarize_all.py):
  MA AUPR 3-seed ensembles, ctrl w0 0.518 -> PBR w0.5 0.528, diff +1.0 [-0.2, +2.3] (2000 resamples, seed 0). Per-fold: PBR higher in 5/5 folds
  (fold-mean 0.518 -> 0.538). The pooled CI includes 0: report as a consistent but small gain, not as significant.
2026-11-25 ops: health.log crash scan excluded health.log itself (it re-reported an old ALERT forever); @reboot autostart rewritten to start
  every unfinished queue (spec resume script, finals, p2e7b, p2e7c, p2e8a, p2e8b, summary) as systemd user units; cuanet-summary unit
  re-runs summarize_all.py every 30 min until P2E8BDONE.
2026-11-25 P2-E8 novelty note (no change to code logic or runs): per-pixel softmax attention over parallel branches of different
  receptive field already exists (Selective Kernel Networks, Li, Wang, Hu, Yang, CVPR 2019, pp. 510-519; verified). It is cited, not
  claimed. Claimed contribution of SAC-SDR: a size-aware rendering pair (PBR blobs for small lesions, truncated signed-distance regions
  for large lesions, both blended as p = (1-w) seg + w render) and the head x lesion-size evaluation on IDRiD CV, DDR and external sets.
  A quick search found no fundus HE/EX/SE work with SDM rendering, but this is not an exhaustive review; re-check before submission.

## 2026-11-25 ~15:30 — P2-E8 AMENDMENT (before any P2-E8 run started; no P2-E8 result exists)
Code review + learnability tests of the SAC-SDR tower (scratchpad towertest.py: 4 training crops of fold-0 TRAIN, 256 px, frozen and
full model, GPU capped at ~1.5 GB) found two defects in the pre-registered tower:
 1) SDM bias init 1.0 with KAPPA 32: the render starts saturated at ~0, the Dice gradient vanishes; render AP on the training crops
    stayed 0.09 after 300 steps (HE). Fix: bias init 0.0, KAPPA 16.
 2) Loss L1 + Dice only: on SE the tower stalled in a plateau in 2 of 3 seeds (render AP 0.05). Fix: tower loss = L1(SDM) + pixel BCE
    on the render logits (-KAPPA * sdm) + soft Dice. With the fix every seed learned (tower-only: SE 0.997/0.998/0.997, HE 0.994/0.995,
    MA 0.991/0.986; full model 150 steps: SE 0.967/0.988, MA 0.975, EX 0.941).
These tests use TRAIN crops only (memorisation / learnability), no validation or test images. Everything else in P2-E8 unchanged
(weights lg_w 0.5, w = 0.5, latest.pt primary, arms, data, queue).
2026-11-25 21:20 ops: ddrpbrhe_s0 crashed at its first step with CUDA OOM (finals evals started at the same moment; the free-memory
  check is racy). No result affected. The waiting queues p2e7c / p2e8a / p2e8b (no training running) were stopped, given a retry
  wrapper (up to 4 attempts, resume from latest.pt, 10 min apart, waits for >= 6 GB free) + expandable_segments, and restarted.
  Backups: logs/run_p2e7c.sh.bak etc.

## 2026-11-26 — P2-E9 (written before computing): DDR MA on the MA-annotated test images only (calculation, no training)
Question: how much of the low DDR MA AUPR comes from incomplete MA labels? Existing per-image histograms, nothing re-run.
Arms (DDR test, 225): v7 ma_control_ens3 (control), v7 ma_pbr_ens3_w0.25 (PBR, the paper's DDR head-effect pair), phase32 ddrfull
w0 / w0.25. Subset = test images with >= 1 annotated MA pixel. Report pooled MA AUPR on all 225 and on the subset, the PBR - control
difference with image-bootstrap 95% CI (2000, seed 0) on both, and the share of confident false-positive pixels (p >= 0.5) that lie
in images with no annotated MA. Secondary analysis: the official 225-image numbers stay the headline; the subset is explanatory only.
Code: code/stage_b/p2e9_ddr_ma_subset.py -> results/P2-E9_ddr_ma_subset.json.
RESULT P2-E9 (DDR test; subset = 124 of 225 images with annotated MA):
  MA AUPR all 225 -> subset: control 0.180 -> 0.324 | PBR w0.25 0.190 -> 0.346 | ddrfull w0.25 0.141 -> 0.252.
  PBR - control: all +1.0 [-0.2, +2.5] (n.s.); subset +2.2 [+1.1, +3.3] (significant).
  Confident false-positive pixels (p >= 0.5) in images with NO annotated MA: control 56 %, PBR 59 % of all confident FPs.
  Reading: incomplete MA labels roughly halve the DDR MA AUPR and hide the PBR gain; on the annotated images the head effect matches IDRiD CV (+2.2).
  FINDING (not pre-registered, reported as observed): ddrfull's MA SEGMENTATION channel collapsed (w0 MA AUPR 0.002 all / 0.007 subset);
  its MA score comes from the PBR render only. Same pattern as the P2-E7b pbrSE collapse (PBR tower fed the non-detached lesion logit).
  The v7 DDR PBR ensemble (used in Paper 2) is not affected (its MA seg is learned). Check ddrpbr{he,ex,se} for the same in P2-E7c.
P2-E9 addendum (same method, all lesions, v7 control ens3, DDR test): images with annotated lesion / AUPR all -> annotated-only /
  share of confident FPs in unannotated images: MA 124 / 0.180 -> 0.324 / 56 % | HE 194 / 0.544 -> 0.550 / 1 % | EX 171 / 0.587 -> 0.598 / 8 %
  | SE 42 / 0.526 -> 0.645 / 56 %. HE and EX labels look complete; MA and SE show the incomplete-label pattern. Indirect evidence only:
  an unannotated image may also truly lack the lesion (model FP); no relabelling was done.

## 2026-11-26 — P2-E10 PRE-REGISTRATION (before any run): DDR MA / SE with incomplete labels (user request: A + B)
Motivation: P2-E9 (MA and SE look incompletely annotated on DDR; HE and EX do not).
Arms (DDR, seed 0, identical to ddrctrl_s0: SegFormerPBR without PBR loss, ADE20K, 30 ep x repeat 3, lr 6e-5, batch 4, same crops):
  ddrpl    (A): partial-label loss - for MA and SE, a TRAIN image whose whole native annotation of that lesion is empty is left out of
                that channel's CE / Dice / Focal-Tversky terms; HE / EX unchanged. Masked loss == original loss when nothing is masked
                (unit test, 2026-11-26) and gives zero gradient on masked channels.
  ddridr   (B): same as ddrctrl but initialised from the IDRiD-trained control cv_f0_ctrl_s0/latest.pt (no DDR data in it).
  ddrplidr (A+B).
Leakage checks done before any run: IDRiD (81 segmentation images) vs DDR train / valid / test (383 / 149 / 225): no pair with
dHash Hamming <= 6 or 32x32 cosine > 0.97 (min Hamming 20-23, max cosine 0.92-0.95). Flags use DDR TRAIN annotations only.
DDR validation / test never used for training; PRIMARY = latest.pt (epoch 30), no epoch selection.
Evaluation (eval_lg.py, DDR test 225, seg only w0, native resolution; p2e10_summary.py): per lesion, arm vs ddrctrl, image bootstrap
95% CI, on ALL 225 images and on the lesion-ANNOTATED subset.
Decision rules fixed now: for MA and SE the primary contrast is the ANNOTATED-subset difference (P2-E9: labels of unannotated images
are unreliable); the all-225 difference is always reported next to it. An arm "improves" a lesion only if the annotated-subset CI is
above 0. HE / EX are safety checks: an all-225 CI entirely below 0 is reported as harm. Paper headline numbers stay unchanged; P2-E10
is a thesis / supplement analysis. Any outcome is reported.
Queue: run_p2e10.sh (cuanet-p2e10), starts after ddrctrl_s0 DONE; each run waits for >= 6 GB free with OOM retry; results/p2e10.
  Smoke test (CPU, 2 steps, A+B): OK. TRAIN images counted per channel MA/HE/EX/SE = 314/383/383/111 of 383 (so A drops MA loss on 69 and SE loss on 272 train images); IDRiD init loaded with 0 missing / 0 unexpected tensors.

## 2026-11-26 — P1-E1e (written before computing): total-thickness error of the Duke boundaries (thesis analysis only)
Gap: total thickness |diff| vs grader 1: ours LOSO 7.28 um, Chiu 2015 shipped outputs 5.6, grader 2 6.8. No training; Paper 1 and
the Stage A targets stay unchanged whatever the result (the OLIVES targets are built from the P1-E1c boundaries).
(1) Diagnostic of the P1-E1c LOSO boundaries: signed thickness error (bias), MAE in columns with / without grader-1 fluid.
(2) Thickness-aware LOSO selection: for each held-out subject, choose the (ILM config, BM config) pair and one thickness offset that
    minimise the mean thickness |error| vs grader 1 on the other 9 subjects (24 x 24 configs, offset = median signed residual);
    report held-out thickness error vs grader 1 AND grader 2 (grader 2 never used for selection) and the resulting ILM / BM errors.
Code: code/p1e1e_thickness.py -> results/P1-E1e_thickness.json.
RESULT P1-E1e: (1) P1-E1c boundaries, thickness |error| vs grader 1 7.23 um (columns with all configs finite; 7.28 in P1-E1c), bias +0.17 um
  (no systematic offset); fluid columns 7.72 vs no-fluid 6.96 um; vs grader 2 7.85 (bias +0.04). (2) Thickness-aware LOSO selection:
  7.17 um vs g1 (-0.06), 7.81 vs g2 (-0.04); ILM / BM unchanged (4.75 / 5.00). -> NOT a selection or bias problem. sqrt(4.77^2 + 5.01^2)
  = 6.92 um ~ observed 7.2: ILM and BM errors are nearly independent, so they add in quadrature; Chiu's two boundaries err together
  (larger boundary errors, smaller thickness error). A fix would need joint ILM-BM estimation (coupled graph search) = future work.
  Paper 1 and Stage A unchanged.

## 2026-11-26 — P2-E11 PRE-REGISTRATION (before any run): size-aware final model (user design)
User: one general head for the three large lesions + PBR for MA, in one model; DDR MA must improve.
Model (code/stage_b/sa_model.py, SegFormerSA): B3 + PBR tower on MA (layers/init as SegFormerPBR) + ONE SAC-SDR tower with 3-channel
SDM output for HE/EX/SE (layers as P2-E8 lg tower; input = decoder feature + the 3 large-lesion logits). Both towers read DETACHED
logits (collapse findings P2-E6 ddrfull MA, P2-E7b pbrSE, P2-E7c pbrEX/pbrSE; P2-E8 detached towers did not collapse).
Loss = seg + 0.5 * PBR(MA) + 0.5 * sum_{HE,EX,SE} (L1 + BCE + Dice). Recipe identical to P2-E7b/E8 (PBRCropsM, ADE20K, 30 ep, lr 6e-5,
towers x10, batch 4, seed 0). Inference: MA = 0.5 seg + 0.5 PBR render (native); HE/EX/SE = 0.5 seg + 0.5 SDR render.
Runs: IDRiD CV sa_f0..f4 (repeat 20); external e-ophtha MA (ctrl, pbr, sa), e-ophtha EX (ctrl, sa), MAPLES (ctrl, pbr, sa) with the
5-fold mean; DDR ddrsa_s0 (repeat 3). DDR options rule (p2e11_ddr_options.py, unit-tested): among P2-E10 arms ddrpl / ddridr /
ddrplidr, the one whose MA annotated-subset CI lower bound > 0 with the largest difference sets --partial / --init; none -> plain.
PRIMARY (latest.pt): per lesion, sa at w0.5 vs ctrl seg (IDRiD CV pooled 81 images; DDR vs ddrctrl, MA/SE also on annotated subset;
external vs ctrl), image bootstrap 95% CI. Secondary: sa vs pbr (MA) and vs single-lesion lg towers (HE/EX/SE, P2-E8).
Learnability checks (train crops only, GPU capped): HE/EX render AP 0.95 (2 seeds); SE-rich crops SE render 0.66-0.70 (3 seeds);
MA PBR heat AP 0.48; no stalled tower. Queue: run_p2e11.sh (cuanet-p2e11) after P2E8ADONE; DDR part after P2E10DONE; results/sa.
  Smoke test (CPU, 2 steps + 1 IDRiD test image through eval_lg arm 'sa'): OK; 4-lesion histograms written.

## 2026-11-26 — P2-E12 PRE-REGISTRATION (before any run): size-aware model on the IDRiD official split (literature comparison)
User: close the IDRiD gap to the literature (HE -2.6, EX -0.9, SE -12.3 vs best published). Literature compares on the 27 official
test images, so the P2-E11 model (sa_model, unchanged) is trained on the official split exactly as Paper 2 (v7 cache idrid_only04:
44 train / 10 valid; native idrid_only_native), seeds 0-2, latest.pt. Test ONCE: 3-seed mean on IDRiD_55-81 (cached copies in the CV
fold test dirs) with eval_lg --dataset idridoff, next to the Paper 2 PBR-Net 3-seed ensemble (v7 idronly04_pbr_s0-2 best.pt, rows
53.2/71.4/85.4/74.2 in Paper 2) re-scored by the same script. Report per-lesion AUPR at w0.5 (MA PBR render, HE/EX/SE SDR render),
the paired image-bootstrap CI saoff - pbroff, and the published best values. No choice is made on the test images; any outcome reported.
The Paper 2 'final (pre-specified)' 11-network row is not re-run. Queue: run_p2e12.sh (cuanet-p2e12) after P2-E11 fold 4; results/off.
P2-E12 leakage checks (before any run): training cache = IDRiD_01-54 only (44 train + 10 valid, list verified); test = IDRiD_55-81;
no train/valid vs test pair with dHash Hamming <= 6 (min 11). Disclosed in advance: the size-aware DESIGN was fixed by the user before
the P2-E8 CV results; CV fold tests include IDRiD_55-81, so CV results are not used to choose anything for P2-E12 (recipe, w = 0.5,
latest.pt and loss weights are the pre-registered P2-E11 values).
  Smoke test (CPU, 1 official test image, arm pbroff through eval_lg --dataset idridoff): OK.
2026-11-26 19:50 P2-E10 BUG + FIX: ddrpl_s0 diverged to NaN at epoch 3 (log: runs/ddrpl_s0_NaN_discarded.log). Cause: in masked_loss a
  channel masked for the whole batch gives Tversky index exactly 1 and the gradient of (1 - ti)**0.75 at 0 is infinite -> NaN. The
  unit test had checked the loss value only, not the gradient. Fix: clamp (1 - ti) >= 1e-6 (unchanged loss for unmasked channels; v = 1
  still equals the original loss exactly). New unit test: finite loss AND gradients for whole-batch-masked MA, MA+SE, mixed masks and
  extreme logits. ddrpl_s0 discarded (no result read from it) and re-run with the fix; ddridr_s0 (no masking) unaffected, resumes;
  ddrplidr not started before the fix. Order now: ddridr, ddrpl, ddrplidr.
  Also discarded: ddrplidr_s0 (started 19:52 with the pre-fix code after ddridr finished, NaN at epoch 3; log ddrplidr_s0_NaN_discarded.log); it re-runs from scratch with the fix. ddridr_s0 completed normally (no masking, loss finite).
2026-11-26 20:06 observation (validation only, no action): ddrlgse_s0 SE render AUPR at w1 = 0.0009 through epoch 10 (tower stays 'all outside' on DDR SE, which is annotated in 111/383 train images); seg SE fine (0.616). ddrpl_s0 re-run is finite after the fix (epoch 3 loss 0.512). Reported as observed; no change to the pre-registered runs.

## 2026-11-30 RESULTS (read after all listed runs finished; latest.pt; image bootstrap 95% CI; AUPR %)
IDRiD CV pooled 81, vs ctrl seg (MA/HE/EX/SE ctrl 49.6/67.0/83.3/62.0), tower lesion at w0.5:
  P2-E7b PBR per lesion: MA +2.2 [+1.3,+3.2] | HE -4.3 [-6.2,-2.5] | EX -7.9 [-9.9,-5.6] | SE -18.7 [-25.8,-10.4]
  P2-E8 SAC-SDR per lesion: MA -0.5 [-1.2,+0.3] | HE -0.2 [-1.2,+1.2] | EX +0.6 [-0.1,+1.2] | SE 0.0 [-6.5,+6.0]
  P2-E11 size-aware SA: MA +3.5 [+2.8,+4.3] | HE -0.7 [-1.8,+0.5] | EX +0.1 [-0.5,+0.7] | SE -0.2 [-6.0,+6.3]
DDR test 225 vs ddrctrl (16.4/50.3/58.1/50.5): SAC-SDR MA -0.3 [-1.2,+0.7] | HE +2.3 [-2.3,+6.3] | EX +2.0 [-0.7,+4.8] | SE +1.9 [-2.7,+6.3];
  PBR per lesion (ddrfull MA, ddrpbr*): MA -1.7 [-3.5,0.0] | HE -4.3 | EX -35.6 | SE -20.6.
P2-E10 (MA annotated subset n=124 vs ddrctrl 30.1): ddrpl +1.4 [+0.4,+2.3] (rule met -> DDR size-aware run uses --partial); ddridr -0.4; ddrplidr -0.6.
  All-225 MA: ddrpl +1.0 [0.0,+1.8]. Side effects: ddrpl SE all -7.7 [-11.2,-3.6] (annotated -0.7 n.s.); ddrplidr EX all -1.5 [-2.8,-0.2] (harm).
P2-E12 official 27 test, 3-seed means, SA vs Paper 2 PBR-Net 3 seeds (re-scored 53.2/71.4/85.4/74.2 = Paper 2 rows): MA 53.4 (+0.2 [-1.2,+1.6]),
  HE 72.2 (+0.9 [+0.1,+2.0]), EX 87.5 (+2.1 [+1.1,+3.1]), SE 70.7 (-3.6 [-7.5,+1.0]).
External (5-fold mean) vs ctrl: e-ophtha MA ctrl 42.2: PBR 49.9 (+7.7 [+6.4,+9.2]), SA 49.3 (+7.1 [+5.8,+8.4]), lgMA 44.2 (+2.1);
  e-ophtha EX ctrl 66.1: SA 68.9 (+2.8 [+0.9,+5.0]), lgEX 67.6 (+1.5 [-0.5,+3.3]), pbrEX 63.0 (-3.1 [-5.8,-0.1]). MAPLES pending (reboot).

## 2026-11-30 — P2-E13 PRE-REGISTRATION (before any computation): close the IDRiD official-test gap without training
User chose: (1) DDFU-Net scoring protocol check, (2) ensemble of the new size-aware model with the Paper 2 final, (3) multi-scale TTA.
Code: code/stage_b/p2e13_ens.py. Images: IDRiD validation split (IDRiD_02/06/08/13/30/34/39/41/44/52; never trained on, used by
Paper 2 for selection) and the 27 official test images (scored once).
Models: F = Paper 2 final 11-network model exactly as eval_ext (8 nets at 0.40 + 3 at 0.55, ms_all, MA w0.5); S40 = P2-E12 saoff_s0-2
(latest.pt) at 0.40 with renders at w0.5; S55 = same networks at 0.55 (TTA).
Candidates per lesion: F | S40 | S40+S55 | F+S40 | F+S40+S55 (weights 1/2, 1/4, 1/4).
Selection: per lesion, highest pooled validation AUPR at NATIVE resolution (ties -> earlier in the list). Headline test number = the
selected candidate at native resolution. Secondary (reported, not used for selection): all candidates on test; 512x512 scoring
(DDFU-Net protocol; masks nearest and 'any'), next to the published DDFU-Net values, labelled as a different protocol.
Pipeline checks: F on test at native must reproduce Paper 2's final row (56.1/72.5/89.3/74.0); S40 should be close to P2-E12
(53.4/72.2/87.5/70.7; P2-E12 used the cached 0.40 images).
2026-11-30 09:25 P2-E13 first start failed before any image (OSError: could not reach huggingface to load the SegFormer config; network not up after the reboot). Restarted with HF_HUB_OFFLINE=1 (local cache); HF_HUB_OFFLINE also set in the user systemd manager for later units.
  Offline mode fails (cache holds no safetensors file); network is up now -> restarted online, as all earlier runs.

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

## 2026-11-30 — P2-E14 PRE-REGISTRATION (before training): DDR pretraining -> IDRiD official-split fine-tuning (size-aware model)
Question: does more data (DDR, 757 train images, partial-label loss on MA/SE) help the IDRiD large lesions (HE/SE gap to the literature)?
Arm saoffddr_s0-2 = P2-E12 saoff recipe exactly (train_sa.py, 44 train / 10 valid, 30 ep, repeat 20, lr 6e-5, towers x10, seeds 0-2),
only change: --init runs/ddrsa_s0/latest.pt (P2-E11 DDR size-aware model, epoch 30). No DDR image is in IDRiD; IDRiD test (55-81) is
never in train/valid (checked: max index 54, train/valid disjoint). Cache derived/idrid_off = same files as v7 idrid_only04/native
(symlinks re-pointed after the reboot mount change). PRIMARY latest.pt.
Adoption per lesion: saoffddr replaces saoff for a lesion only if its mean epoch-30 VALIDATION AUPR (w 0.5, 3 seeds) is higher.
Test (27, scored once): saoffddr vs saoff and vs pbroff, paired image bootstrap 2000 seed 0 (code/stage_b/p2e14_summary.py).
Whatever the outcome it is reported; the Paper 2 final composite row changes only if an adopted lesion also beats that row's source
on validation. Smoke test passed (init 0 missing / 0 unexpected keys; one step + validation runs).
  P2-E11 MAPLES (198, 5-fold mean, sa at w0.5 vs ctrl seg, image bootstrap 2000 seed 0): MA 31.5 -> 34.9 (+3.3 [+2.7,+4.0]),
  HE 54.6 -> 55.7 (+1.0 [-2.1,+2.9]), EX 49.3 -> 52.8 (+3.5 [+2.3,+4.6]), SE 23.5 -> 27.3 (+3.7 [+1.3,+6.3]).
  P3-E6 Messidor-2 (1744): M1 QWK 0.690, ref AUROC 0.940, ref sens/spec 83.4/90.7, mild sens 64.8; M2 QWK 0.645 (M2-M1 [-0.067,-0.023]),
  ref AUROC 0.929, mild sens 70.0 (M2-M1 [+1.5,+9.2]).
  P2-E11 DDR test (225, ddrsa with --partial, w0.5 vs ddrctrl seg): MA 16.4 -> 18.4 (+2.0 [+1.0,+3.1]), HE 50.3 -> 53.8 (+3.5 n.s.),
  EX 58.1 -> 61.7 (+3.5 [+0.2,+7.0]), SE 50.5 -> 33.4 (-17.1 [-24.8,-9.7]). SE drop = partial-label side effect (as ddrpl SE -7.7, P2-E10);
  the P2-E10 rule chose --partial on MA only. Reported as is. Name: the size-aware model is called PoSh-Net (Point-Shape Network) in the
  papers; full table code/stage_b/posh_table.py -> results/posh/POSH_TABLE.md. Qualitative figures: code/stage_b/posh_vis.py (images drawn
  at random, seed 0, before predictions; display threshold 0.5).

## 2026-11-30 — P2-E15 / P2-E14b / P2-E16 PRE-REGISTRATION (before training): close the remaining gaps with PoSh-Net
User: items 1-4 (DDR SE fix, DDR-pretrained IDRiD fine-tune, IDRiD SE, DDR MA); OCT thickness -> future work. P2-E14 seed 0 validation
SE 50.1 vs saoff 61.8 suggests the P2-E11 partial-label SE damage carries over (3 seeds pending; P2-E14 rule unchanged).
Code changes (defaults keep all earlier behaviour; checked: new PBRCropsM with se_focus 0 gives identical crops to the old code under the
same seeds; flags with --pl_ch 0 count MA 314/383, HE/EX/SE 383/383): train_sa.py --pl_ch (channels with the partial-label rule, default
'0,3') and --se_focus (share of crops centred on SE, default 0; train_pbr_multi.PBRCropsM gained the same option as train_pbr.PBRCrops);
eval_lg.py arms ddrsama / ddrsamahr (DDR; *hr = native-scale input) and saoffddr2 / saoffse (IDRiD official split).
P2-E15 (DDR, seed 0, PoSh-Net = train_sa.py, recipe of ddrsa_s0, 30 ep x repeat 3):
  ddrsama_s0   : --partial --pl_ch 0 (partial-label rule on MA only; SE uses all annotations), cache ddr_seg_s0.58.
  ddrsamahr_s0 : same, cache ddr_seg_s1.0 (native scale; MA ~1.7x larger in pixels; M2MRF/HRDecoder train at 1024).
  DDR PoSh-Net entry per lesion = highest epoch-30 DDR-VALIDATION AUPR (w 0.5) among ddrsa / ddrsama / ddrsamahr; test once vs ddrctrl
  and ddrfull. Fair literature reference for DDR MA = same-protocol methods (M2MRF 27.9, HRDecoder 24.6); DDFU-Net 42.5 uses 512 x 512
  whole-image scoring (our models 18.3-21.9 under it, v7) and is reported with that note.
P2-E14b (IDRiD official split, seeds 0-2): saoffddr2 = saoff recipe with --init ddrsama_s0/latest.pt (0.58 DDR scale matches IDRiD 0.40 FOV).
P2-E16 (IDRiD official split, seeds 0-2): saoffse = saoff recipe with --se_focus 0.3 (ADE20K init).
IDRiD official PoSh-Net entry per lesion = highest mean epoch-30 VALIDATION AUPR (3 seeds, w 0.5) among saoff / saoffddr / saoffddr2 /
  saoffse; test (27) once vs pbroff and saoff. Paired image bootstrap 2000 seed 0. Code: code/stage_b/p2e15_summary.py
  -> results/posh/P2E15_SUMMARY.md. The Paper 2 composite row stays a separate row. All outcomes reported.
  DDR MA under alternative scoring (analysis only, existing histograms; native resolution, DDR test): pooled all 225 / pooled over the
  124 MA images / mean per-image AUPR over the 124 MA images: ddrctrl 16.4/30.1/35.4, ddrfull 14.7/25.8/34.0, PoSh ddrsa 18.4/33.5/39.4.
  DDFU-Net's DDR MA 42.5 may come from per-image averaging or MA-image-only scoring; NOT verified (paper paywalled). Headline stays
  pooled over all 225 images; the alternative is reported only once DDFU-Net's protocol is confirmed from the paper.
  DDFU-Net PDF read (Herrero-Tudela et al., Ann Biomed Eng 2026, user's copy): DDR official 383/149/225; retina crop then resize to
  512 x 512; AUPR = sum (R_n - R_{n-1}) P_n over thresholds (eq. 13). The paper does NOT state whether AUPR is pooled over all test
  pixels or averaged per image, whether images without a lesion are excluded, or how masks are resized. -> DDFU-Net DDR MA 42.5 stays
  "different / unstated protocol"; ours under per-image averaging (39.4) is reported only as a sensitivity analysis, never as a match.
  Literature metric check (30 Nov): HRDecoder code (github CVIU-CSU/HRDecoder, mmseg/core/evaluation/lesion_metric.py, read via web):
  Dice/IoU at FIXED threshold 0.5 (sigmoid, or argmax for softmax), counts pooled over all test images; AUPR = sklearn auc (trapezoid)
  over only 11 thresholds linspace(0,1,11), pooled counts. Dataset-level resizing not verified (lesion_dataset.py not readable); M2MRF
  metric code not readable (503). DDFU-Net: threshold for Dice/IoU not stated (5-channel softmax output -> argmax likely, unverified).
  Our histograms under the HRDecoder 11-point trapezoid (ours 2000-bin AP -> 11-pt): DDR MA ctrl 16.4->28.4, PBR 14.7->15.1, PoSh
  18.4->19.6; HE 50.3/53.6/53.8 -> 54.6/56.1/55.4; EX 58.1/60.5/61.7 -> 63.9/63.0/62.9; SE 50.5/48.7/33.4 -> 55.6/49.1/41.1.
  IDRiD official PBR/PoSh: MA 53.2/53.4 -> 52.9/53.3, HE 71.4/72.2 -> 70.3/71.8, EX 85.4/87.5 -> 83.0/85.8, SE 74.2/70.7 -> 73.3/71.4.
  -> The 11-point trapezoid is optimistic and model-dependent (large for poorly separated, low-probability outputs). Literature
  comparisons must state the metric; our headline stays the 2000-bin AP; 11-point values reported as a protocol-matched secondary.

## 2026-11-30 — P2-E15c PRE-REGISTRATION (before any of its runs): 3-seed DDR PoSh-Net
After P2-E15, ONE variant among ddrsa / ddrsama / ddrsamahr is picked by the highest mean epoch-30 DDR-validation AUPR (w 0.5, four
lesions; ties -> earlier) (code/stage_b/p2e15c_pick.py), and trained with seeds 1 and 2 using exactly its seed-0 arguments.
The 3-seed ensemble ('<variant>@3' in eval_lg: mean of the three networks' seg and renders, w 0.5) is scored once on the DDR test and is
the final DDR PoSh-Net row, next to the v7 3-seed PBR ensemble (published in Paper 2 tables) and the literature (both metrics).
Note recorded before the pick: ddrsa has DDR-validation SE 63.3 but test SE 33.4, so validation may not reveal the SE damage; the rule
is kept as written (test is not used for the pick). Pick written to results/sa/P2E15C_PICK.txt.

## 2026-12-01 — P2-E17 PRE-REGISTRATION (before any validation or test prediction): DDR MA, test-time input scale
Motivation: DDFU-Net reports DDR MA 42.49 with an unstated metric; our P2-E15c PoSh-Net (ddrsa@3) gives pooled MA AUPR 19.0 and
per-image MA AUPR 40.1 (mean over test images containing MA; this per-image number was computed AFTER the P2-E15c test scoring, as a
protocol sensitivity analysis). The paper will report two rows: (1) pooled AUPR (standard, primary, unchanged = P2-E15c);
(2) per-image AUPR (DDFU-style sensitivity row). P2-E17 only concerns row (2) for MA. No retraining: the same three ddrsa networks.
Candidates (15): input scale {0.58 (training scale), 0.75 (native x 0.75), mean of both} x blend w {0, .25, .5, .75, 1}. Selection: highest DDR-VALIDATION (149 images) per-image MA AUPR; ties -> smaller scale,
then w closest to 0.5. The chosen candidate is scored ONCE on the DDR test (225); the per-image MA row reports it, with its pooled
AUPR also shown. If the chosen candidate is the current one (0.58, w 0.5), the row stays 40.1. Other lesions are not changed.
Code: eval_lg.py --split valid, arm 'ddrsa@3^ms' (writes ddrsa@3, ddrsa@3^0.75, ddrsa@3^ms); pick: code/stage_b/p2e17_pick.py.

## 2026-12-01 — P1-E7 PRE-REGISTRATION (before any Messidor-2 FundusThick feature is computed): Messidor-2 DME, zero-shot
Question: does the OCT-supervised FundusThick network (Paper 1, frozen) carry DME signal on an independent colour-fundus set?
Labels: Messidor-2 adjudicated referable DME (Krause et al. 2018; "hard exudates within 1 DD"), gradable images only: 1,744 (151 DME).
Nothing is fitted, tuned or calibrated on Messidor-2.
Model / preprocessing: exactly P1-E6 / P3-E5 (v7 odf_ebrx 5 fold models via code/stage_a_dme/ft_channel.py, central 30 deg, intensity
matched to OLIVES IR), channel = RED (chosen in P1-E6 on IDRiD-train). Images are given to ft_channel.py through a symlink folder
with lower-case extensions (the script globs *.jp*g / *.png; Messidor-2 has 690 *.JPG); image content unchanged.
PRIMARY: AUROC(ft_cst, DME) with image bootstrap 95% CI (2000, seed 0).
SECONDARY: (a) logistic regression on the 8 ft features fitted on all 413 IDRiD-train images (DME >= 1), exactly as P1-E6, applied
unchanged; (b) GREEN channel ft_cst AUROC as a sensitivity check of the P1-E6 channel choice (reported, never used to choose).
Reading rule fixed now: AUROC CI lower bound > 0.5 = "DME signal transfers"; otherwise "no evidence of transfer". Reported either way.
Code: code/stage_a_dme/p1e7_messidor2_dme.py -> results/stage_a_dme/P1-E7_messidor2_dme.txt.
RESULT P1-E7 (read after the entry; results/stage_a_dme/P1-E7_messidor2_dme.txt): n 1744, DME 151.
  PRIMARY red ft_cst AUROC 0.655 [0.602, 0.709] -> CI lower bound > 0.5: DME signal transfers (weak). Same size as IDRiD test (0.656, n 103).
  (a) logistic 8 ft fitted on IDRiD-train: 0.669 [0.619, 0.717] (IDRiD test was 0.753). (b) green ft_cst 0.623 [0.578, 0.670].
  Mean predicted CST: DME 315.3 vs no DME 306.6 um. Caveat as P1-E6: Messidor-2 DME is exudate-defined, not thickness-defined.

## 2026-12-01 — Dice/IoU thresholds for the DDR PoSh-Net row (written before the DDR validation histograms exist)
Paper 2 reports DDR IoU/Dice of PoSh-Net (ddrsa@3, w 0.5) at a per-lesion threshold chosen on the DDR VALIDATION split (149 images):
the histogram bin (of 2000) maximising pooled Dice, from hist_ddr_s0_latest_valid.npz (P2-E17 run, key 'ddrsa@3'). Test scored once.
Reason: at the fixed 0.5 the blended SE probability never exceeds 0.5 on DDR (test Dice 0.0), i.e. a calibration, not a ranking,
issue (AUPR is threshold-free). IDRiD rows keep the fixed 0.5 (no PoSh validation histograms there). Both are stated in the captions.
RESULT (DDR thresholds, read after the entry): validation-chosen bins MA 685, HE 1067, EX 1339, SE 690 (of 2000, i.e. ~0.34/0.53/0.67/0.35).
  Test PoSh-Net 3 seeds IoU / Dice: MA 15.8/27.3, HE 36.4/53.3, EX 40.2/57.4, SE 22.0/36.0 (paper Table ddr). Control at 0.5 for reference.
RESULT P2-E17 validation pick: ddrsa@3^ms w 0.25 (per-image MA 48.24 vs current 0.58/w0.5 47.89); test scoring running.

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

## 2026-12-01 — P2-E18 PRE-REGISTRATION (before any of its predictions): larger PoSh-Net ensembles + validation-chosen thresholds
Goal: a stronger PoSh-Net headline row without new training, chosen on validation only; the 3-seed rows and all controlled comparisons
stay unchanged. No DDR data in the IDRiD candidates (published IDRiD rows are IDRiD-only), so saoffddr / saoffddr2 are excluded.
IDRiD official split, candidates (all PoSh-Net, w 0.5): E3 = saoff s0-2; E6 = saoff s0-2 + saoffse s0-2 (both trained on the same 44
images); each at input scale 0.40 and as the mean of scales 0.40 and 0.50 ('^ms'): 4 candidates. Per lesion, the candidate with the
highest pooled AUPR on the 10 IDRiD validation images is chosen (ties -> fewer networks, then single scale); IoU / Dice thresholds per
lesion = bin maximising pooled validation Dice of the chosen candidate. The 27 test images are scored once -> "PoSh-Net ensemble" row.
DDR, candidates: ddrsa@3 and ddrsa@3 + ddrsama_s0 (4 networks), each at scale 0.58 and '^ms' (0.58 + 0.75); same per-lesion rule on the
149 DDR validation images (pooled AUPR, w 0.5); thresholds as above; test scored once.
Code: eval_lg.py (ensemble arms 'poshE3'/'poshE6' for idridoff and 'ddrposh4' for DDR, idridoff --split valid), p2e18_pick.py.

## 2026-12-01 — P2-E19 PRE-REGISTRATION (before any of its predictions): IoU / Dice under (a) validation post-processing, (b) 512x512 scoring
Model: per dataset and lesion the P2-E18 pick (validation), probabilities p = 0.5 seg + 0.5 render, same networks and scales.
(a) Post-processing for IoU / Dice at native resolution: binarise at the P2-E18 validation threshold, then remove connected components
smaller than s native pixels, s in {0, 5, 10, 20, 50, 100, 200, 500}; per lesion the s with the highest pooled validation Dice is used
(ties -> smaller s). Reported as an extra row; AUPR is unaffected.
(b) DDFU-Net protocol (images resized to 512x512, stated in its paper): our native-resolution probability maps are resized to 512x512
(bilinear) and the masks to 512x512 (nearest); pooled AUPR over 2000 thresholds, IoU / Dice at the threshold that maximises pooled
Dice on the validation images at 512x512. Reported as a protocol-matched row next to DDFU-Net; the native rows stay primary.
Data: IDRiD official (10 validation / 27 test) and DDR (149 / 225). Test scored once. Code: code/stage_b/eval_p2e19.py, p2e19_summary.py.
RESULT P2-E17 test (read after the entry): chosen ddrsa@3^ms w 0.25 -> per-image MA AUPR 40.4 vs 40.1 (+0.3 [-0.1, +0.8], n.s.);
  pooled 19.0 (unchanged). Existing test keys verified unchanged after the run. Multi-scale input does not close the gap to 42.5.

## 2026-12-01 — P2-E20 PRE-REGISTRATION (before any training): independent reimplementation of DDFU-Net (Herrero-Tudela et al.)
Goal: score DDFU-Net under the same splits and the same evaluation code as PoSh-Net, so the comparison does not rest on published
numbers alone. Approved by the user 1 Dec (runs in parallel, scope exception). Wording rule for the paper: report "our reimplementation
following the published description"; differences are attributed to unspecified details, never to the original authors' integrity.
Architecture (from the paper text + Table 1): multi-task dense U-Net, Ne = 5 encoder / Nd = 7 decoder blocks. Encoder block: conv3x3 ->
conv3x3 on [in, x1] -> conv1x1 on [in, x1, x2], each BN + ReLU, filters 64 * 2^(i-1) (doubled per block), then 2x2 max pool. Bottleneck:
two conv3x3 + BN + ReLU with 2048 filters (not specified in the paper). Decoder block (64 filters): transposed conv3x3 stride 2 + BN +
ReLU -> concat encoder skip -> conv1x1 -> conv3x3 on [x1, up] -> conv1x1 on [up, x1, x2]. Blocks 6-7 (refinement, Eq. 8): stride 1,
no skip, residual h + f(h). Head: 1x1 conv -> 5-class softmax (background, EX, SE, HE, MA). The paper's 77.4 M parameter count could
not be matched exactly from the text; ours is reported next to it.
Data: DDR 383 train / 149 valid / 225 test; IDRiD official split 44 train / 10 valid / 27 test (the paper used a random 90/10 split of
the 54 training images; ours is the split all our models use). Pre-processing: crop to the field-of-view bounding box, resize to
512 x 512 (image bilinear, masks nearest), scale to [0, 1]. Overlapping lesion pixels take the label of the rarer class (MA > SE > HE > EX).
Augmentation (online equivalent of the paper's offline set): scale in {0.8, 0.9, 1.0, 1.1, 1.2} (centre crop / zero pad back to 512),
rotation in {0, 90, 180, 270}, Gaussian noise (sigma U[0, 0.03], p 0.5); one epoch = 12,768 samples (DDR) / 1,107 (IDRiD) as in the paper.
Training: categorical cross-entropy, Adam lr 1e-4, batch 2, ReduceLROnPlateau(val loss, factor 0.1, patience 3, min 1e-9), early stop
on val loss with patience 10, best-val-loss weights kept; max 60 epochs (not stated in the paper); bf16 autocast. Seeds 0, 1, 2
(seed 0 for both datasets first; seeds 1-2 if GPU time allows; the number of seeds finished is reported).
Evaluation (test scored once per seed, same code paths as ours): lesion probability = softmax channel. (a) 512 protocol: GT resized
nearest to the 512 crop (same as P2-E19 b); (b) native protocol: probabilities resized bilinearly to the crop and pasted into the native
frame (0 outside), native GT. Per lesion: pooled AUPR (2000 bins), per-image AUPR (images containing the lesion), HRDecoder 11-threshold
AUPR, IoU / Dice at the threshold maximising pooled validation Dice. Report seed mean (+ 3-seed probability-averaged ensemble if 3 seeds).
Comparison with PoSh-Net: paired image bootstrap on per-image AUPR (2000, seed 0). No result of this run changes any PoSh-Net choice.
Code: code/stage_b/ddfu_model.py, train_ddfu.py, eval_ddfu.py -> runs/ddfu_{ddr,idrid}_s{k}/, results/ddfu/.
RESULT P2-E20 IDRiD seed 0 (read after the entry; results/ddfu/P2E20_idrid_s0.json): early stop at epoch 25, best epoch 14 (val loss 0.0428),
  no NaN / errors. Test (27), pooled AUPR native | 512: MA 39.8 | 40.3, HE 63.2 | 64.1, EX 74.5 | 74.9, SE 52.3 | 52.1.
  IoU / Dice native (val threshold): MA 27.9 / 43.7, HE 42.8 / 59.9, EX 53.3 / 69.5, SE 34.9 / 51.8.
  Published DDFU-Net IDRiD as transcribed in our Paper 2 table: MA 39.2, HE 75.1, EX 66.1, SE 86.3 -> MA reproduced; HE / SE far lower,
  EX higher. The published EX 66.1 < SE 86.3 is unusual for IDRiD -> re-check the column order of their Table 7 before citing.
  Single seed; seeds 1-2 follow. No PoSh-Net choice depends on this.
RESULT P2-E18 test (read after the entry; results/posh/P2E18.md): bug check passed (no traceback / NaN; the 7 existing idridoff keys are
  byte-identical to the backup). AUPR ensemble vs 3-seed: IDRiD MA 54.5 (+1.1 [+0.4, +1.9]*), HE 72.6 (+0.3 n.s.), EX 88.0 (+0.5*),
  SE 69.4 (-1.3 n.s.); DDR MA 18.9 (-0.1 n.s.), HE 54.9 (0.0), EX 61.5 (-0.3 n.s.), SE 39.9 (+3.3 [+0.7, +5.8]*). Small gains; no value
  becomes the best of its table (IDRiD MA stays below the pre-specified PBR-Net ensemble 56.1; DDR SE below DDFU-Net 55.7).

## 2026-12-01 ~20:00 — P2-E20b PRE-REGISTRATION (before any training): DDFU-Net on a paper-style random IDRiD split (sensitivity)
Why: the DDFU-Net paper validated on a random 90/10 split of the 54 IDRiD training images (image list not given); P2-E20 uses the
official 44/10 split that all our models use. P2-E20b checks whether the split choice changes the reimplementation's test scores.
Approved by the user 1 Dec. Split: the 54 official training images (our train 44 + valid 10), permuted with numpy default_rng(0);
first 5 = validation, remaining 49 = training (int(0.1 x 54) = 5, as a Keras-style validation_split would give). Written to
derived/ddfu512/idrid_rs/{train,valid} (symlinks to the P2-E20 files) with the list in results/ddfu/idrid_rs_split.json; test = the
same 27 official test images. Everything else identical to P2-E20 (model, training, augmentation, epoch size 1,107, early stop,
evaluation code, both protocols, threshold chosen on this run's own 5 validation images). Seed 0 only. Reported as a sensitivity
result next to the P2-E20 official-split numbers; the main comparison with PoSh-Net stays on the official split (same training images).
Queue: starts after the P2-E20 IDRiD 3-seed ensemble eval (may run in parallel with DDR seed 1). Run tag: ddfu_idrid_rs_s0.
RESULT P2-E19 test (read after the entry; results/posh/P2E19.md): bug check passed (no traceback, all arrays finite; the no-pp native
  IoU / Dice equal the P2-E18 values for all 8 lesion rows; P2E18 / POSH_TABLE files unchanged). (a) Post-processing (s chosen on
  validation) changes IoU / Dice by <= 0.1 except DDR SE (s 500): 23.9 / 38.5 -> 25.0 / 40.0. IDRiD unchanged (MA 36.6 / 53.5, HE 52.1 /
  68.5, EX 66.7 / 80.0, SE 45.4 / 62.5). (b) 512 protocol: AUPR IDRiD 54.9 / 72.6 / 88.0 / 69.4, DDR 18.5 / 55.0 / 61.5 / 37.8 (MA/HE/EX/SE);
  IoU / Dice within 1.6 of native (DDR HE 35.8 / 52.7). Table-ranking effect checked when the Paper 2 tables are updated.
Note (no result): cudnn.benchmark speed check for P2-E20 (logs/bench_ddfu_cudnn.log) 394 -> 380 ms/step (-3.6%), below the 10% bar;
  DDR seed 0 not restarted, training settings unchanged.
RESULT P2-E20 DDR seed 0 (read after the entry; results/ddfu/P2E20_ddr_s0.json): bug check passed (no traceback; 512 histograms sum to
  4 x 512^2 per image; test images containing MA / SE = 124 / 42 as verified at prep). Early stop after epoch 24, best epoch 14 (val 0.01149).
  Native test AUPR MA 14.9, HE 42.7, EX 60.1, SE 44.6; per-image 35.8 / 54.9 / 65.7 / 54.4; IoU / Dice 14.2 / 24.8, 31.9 / 48.3,
  41.7 / 58.9, 31.5 / 47.9. 512 protocol AUPR 15.8 / 32.9 / 56.2 / 38.8. Versus PoSh-Net 3-seed (19.0 / 55.0 / 61.8 / 36.6): PoSh higher on
  MA, HE, EX AUPR; the reimplementation higher on SE AUPR and on EX / SE IoU / Dice. Single seed; bootstrap after the 3-seed ensemble.
RESULT P2-E20 IDRiD seed 1 (results/ddfu/P2E20_idrid_s1.json): bug check passed (no traceback; 512 histograms complete; 27/27/27/14 test
  images with MA/HE/EX/SE). Early stop, best epoch 10 (val 0.04599). Native AUPR MA 35.9, HE 62.2, EX 75.6, SE 48.9; IoU / Dice
  25.8 / 41.0, 42.2 / 59.3, 53.5 / 69.7, 34.4 / 51.1. Close to seed 0 (39.8 / 63.2 / 74.5 / 52.3); all below PoSh-Net 3-seed.
RESULT P2-E20 IDRiD seed 2 + 3-seed ensemble (results/ddfu/P2E20_idrid_{s2,s012}.json): bug check passed (no traceback; ensemble eval
  loaded seeds 0, 1, 2). Seed 2 native AUPR 38.8 / 57.7 / 84.0 / 42.3. 3-seed mean AUPR MA 38.2, HE 61.0, EX 78.0, SE 47.8; ensemble
  AUPR 40.0 / 65.4 / 81.9 / 53.2, IoU / Dice 27.9 / 43.6, 44.2 / 61.3, 58.4 / 73.8, 32.8 / 49.4. PoSh-Net (3-seed 53.4 / 72.2 / 87.5 / 70.7;
  ensemble 54.5 / 72.6 / 88.0 / 69.4) is higher on every lesion and metric. Paired bootstrap (pre-registered) still to run.
  P2-E20b first start (12:40) failed with CUDA OOM before training (another user's 4.9 GB process on the shared GPU); restarted 13:08
  with a wait for >= 7.5 GB free memory; no output had been written. Old log kept as logs/p2e20b_oom_1240.txt.
RESULT P2-E20 paired bootstrap (pre-registered; code/stage_b/p2e20_boot.py -> results/ddfu/P2E20_boot_{idrid_s012,ddr_s0}.md): checks
  passed (same image order; identical positive-pixel counts per image and lesion in both histogram sets; pooled AUPRs reproduce the
  P2-E18 and P2-E20 values). Per-image AUPR, PoSh-Net ensemble minus DDFU reimplementation [95% CI]:
  IDRiD (DDFU 3-seed ensemble): MA +13.3 [+9.2, +17.4]*, HE +11.8 [+5.4, +19.3]*, EX +2.9 [-0.3, +5.7], SE +9.6 [-6.1, +25.3];
    pooled AUPR significant for MA, HE, EX (+14.5, +7.2, +6.0), SE +16.2 n.s. (14 test images with SE).
  DDR (DDFU seed 0 only, preliminary): MA +4.2 [+2.0, +6.3]*, HE +3.4 [+1.4, +5.5]*, EX +0.4 n.s., SE +1.6 n.s.; pooled MA +4.0*,
    HE +12.3 n.s., EX +1.4 n.s., SE -4.7 n.s. (DDFU higher, CI includes 0). The 3-seed PoSh rows give the same picture.

## 2026-12-02 ~15:00 — P2-E20c PRE-REGISTRATION (before any training): DDFU-Net encoder-filter variants (sensitivity)
Correction note for P2-E20: Table 1 of the DDFU-Net paper lists 128 filters for the encoder block; the text says the encoder filters
double per block and gives no starting value. P2-E20 used 64 -> 1024 (first block 64), an unflagged choice made to approach the
77.4 M parameter count; it is now recorded as unspecified. No single design matches Table 1, the text and 77.4 M together:
fixed 128 = 3.4 M, 64 -> 1024 + 2048 bottleneck (P2-E20) = 87.4 M, 128 -> 2048 without extra bottleneck = 116.7 M.
P2-E20c (approved by the user 2 Dec) trains two further variants, everything else identical to P2-E20 (IDRiD official 44/10 split,
seed 0, same training, evaluation code, both protocols): (v2 'fix128') Table 1 literal: 128 filters in all 5 encoder blocks and a
128-filter bottleneck (two conv3x3), ~3.4 M; (v3 'dbl128') 128 -> 2048 doubling, no extra bottleneck (the deepest encoder block feeds
the decoder), ~116.7 M. Reported as sensitivity rows next to P2-E20 (main = 64 -> 1024). Paired bootstrap vs PoSh-Net as P2-E20.
Queue: after P2-E20b, each start waits for enough free GPU memory. Runs: runs/ddfu_idrid_s0_{fix128,dbl128}.

- 2026-12-02 19:50 NOTE (tooling, no new experiment): live dashboard (code/stage_b/dashboard.py -> results/dashboard.html, units cuanet-dashboard/-dashweb/-dashtunnel) and run_autosummary.sh (unit cuanet-autosummary): writes ddfu_summary JSON for every new P2-E20 test histogram and runs the pre-registered p2e20_boot.py ddr s012 once the DDR ensemble summary exists. Same metrics and code as pre-registered; nothing selected from these outputs.

## P2-E20d (pre-registered 2026-12-02 20:05, before any number is computed): IDRiD PoSh 3-seed IoU/Dice at the validation threshold
Why: the dashboard IDRiD "PoSh-Net, 3 seeds" IoU/Dice came from POSH_METRICS.md (fixed threshold 0.5), while the DDFU rows, the
PoSh ensemble row (P2-E18) and the DDR PoSh 3-seed row use the bin maximising pooled VALIDATION Dice. Make the IDRiD row the same.
Facts checked: test 'saoff' == 'poshE3' (bit-identical, all 4 lesions) = the 3-seed probability ensemble of saoff_s0-2; its 10-image
validation histogram exists (results/off/hist_idridoff_s0_latest_valid.npz, key poshE3, from P2-E18).
Rule: per lesion, w 0.5 (J=2), threshold bin = p2e18_pick.dice_bin on validation poshE3; IoU/Dice pooled on the 27 test images at
that bin (p2e18_pick.iou_dice). AUPR unchanged. Output results/posh/P2E20d_idrid_3seed_valthr.json; the dashboard row switches to it.
The fixed-0.5 numbers stay in POSH_METRICS.md / Paper 2 unchanged (old results kept separate). Any outcome is reported.
RESULT P2-E20d (2026-12-02 20:10): IDRiD PoSh 3-seed (poshE3==saoff), validation Dice bin -> test IoU / Dice:
MA 36.6/53.5 (bin 854), HE 52.1/68.5 (1237), EX 67.1/80.3 (1041), SE 46.6/63.6 (156); mean IoU 50.6, Dice 66.5.
Fixed-0.5 check reproduces POSH_METRICS.md exactly (35.9/51.9/66.9/52.8, 52.9/68.3/80.2/69.1) -> code path verified.
SE drops (52.8 -> 46.6 IoU): the 10-image validation SE bin (156) is far from 0.5; that is the rule, reported as is.
Bug check: P2E18_PICK.json untouched (md5 6bde5aba...); values differ from the P2-E18 ensemble (different bins / hists), no copy.
Dashboard IDRiD 3-seed IoU/Dice now = this row. POSH_METRICS.md / Paper 2 fixed-0.5 numbers unchanged.

- 2026-12-02 20:55 FIX (no result read): P2-E20b/c start-wait now also requires that the main P2-E20 queue is finished or its DDR training is running (gpu_ok in run_p2e20b/c.sh). Reason: in the ~35 min eval gap between DDR s1 and s2 GPU memory frees; a P2-E20b start there would OOM DDR s2 and stop the main queue (no retry). Both units were only waiting (nothing trained); restarted; old wait logs kept as logs/p2e20{b,c}_wait_until_2052.txt.

- 2026-12-02 20:56 REORDER (user request, for the 3 Dec meeting; no result read, no protocol change): run_p2e20r.sh (unit cuanet-p2e20r) stops the main P2-E20 queue right after DDR s1 train+eval (before DDR s2 can checkpoint), lets P2-E20b then P2-E20c (fix128, dbl128) run, then trains/evaluates DDR s2 and the DDR 3-seed ensemble with the same commands (logs/p2e20r.log; P2E20DONE also appended to logs/p2e20.log). Health check accepts p2e20 paused while p2e20r runs.
RESULT (read 3 Dec 08:45) DDR s1, P2-E20b, P2-E20c. Bug check: 0 tracebacks; each run printed the intended arch/split (rs: 49 train /
5 valid; fix128 {base 128, fixed, bott 128}; dbl128 {base 128, bott 0}); smoke tests OK; no retries; no NaN; all stopped by early stop
(DDR s1 23 ep best 12; rs 31 ep best 20; fix128 37 ep best 26; dbl128 27 ep best 16). GPU was free overnight (~105-160 s/epoch).
Native AUPR MA/HE/EX/SE (mean) | IoU mean | Dice mean:
  DDR s1: 14.1/54.8/57.9/40.0 (41.7) | 28.9 | 43.9   (DDR s0: 14.9/42.7/60.1/44.6 (40.6) | 29.8 | 45.0)
  IDRiD rs s0 (P2-E20b): 39.0/65.1/85.9/49.7 (60.0) | 42.7 | 58.5   (official-split s0: 39.8/63.2/74.5/52.3 (57.5) | 39.7 | 56.2)
  IDRiD fix128 (P2-E20c): 37.7/57.0/79.2/33.8 (51.9) | 36.3 | 52.1
  IDRiD dbl128 (P2-E20c): 43.6/61.2/85.1/64.3 (63.5) | 44.1 | 60.4
Bootstrap (pre-registered for P2-E20c), PoSh ensemble (P2-E18) minus variant, per-image AUPR [95% CI]:
  fix128: MA +16.3*, HE +14.7*, EX +5.5*, SE +21.8* (pooled all *).  dbl128: MA +10.6*, HE +9.0*, EX +2.8* [+0.0,+5.2], SE +7.1 [-7.1,+20.8]
  (pooled MA +10.9*, HE +11.4*, EX +2.9*, SE +5.1 n.s.). Files results/ddfu/P2E20_boot_idrid_s0_{fix128,dbl128}.{json,md}.
Main DDFU comparison row stays P2-E20 (64->1024, official split) as pre-registered; b/c are sensitivity rows. PoSh above every variant
on every lesion (AUPR, IoU and Dice means).

## 2026-12-03 RESULT P2-E20 DDR seed 2 + 3-seed ensemble (native, test; read after completion)
- Bug check: 0 tracebacks/NaN, early stop at epoch 15 (best epoch 5), eval done 10:11, autosummary + bootstrap auto-run.
- DDR s2 AUPR 13.0/53.2/58.7/30.6 (mean 38.9); IoU mean 26.1; Dice mean 40.4.
- DDR DDFU s012 ensemble AUPR 15.2/55.7/61.7/44.0 (mean 44.1); IoU 14.0/34.4/40.6/30.2 (29.8); Dice 24.5/51.2/57.7/46.4 (45.0).
- Bootstrap (PoSh minus DDFU s012, pooled AUPR): MA +3.7* ; HE -0.7, EX -0.2, SE -4.1 (all n.s.). Per-image: MA +4.0*, others n.s.
- Reading: on DDR, PoSh is significantly better on MA only; HE/EX/SE are statistically tied with the DDFU reimplementation ensemble.

## 2026-12-03 ~11:35 — P2-E20e PRE-REGISTRATION (before any training): seeds 1 and 2 for the three DDFU sensitivity variants
User request 3 Dec: run the remaining seeds of P2-E20b (random 49/5 split, idrid_rs) and P2-E20c (fix128, dbl128) so each variant
is reported like the main reimplementation (3 seeds, 3-seed mean, 3-seed probability ensemble) in the thesis / Paper 2.
- Runs: idrid_rs s1, s2 (same fixed split file results/ddfu/idrid_rs_split.json; seed changes training only); idrid fix128 s1, s2;
  idrid dbl128 s1, s2. Everything else identical to the seed-0 runs (train_ddfu.py, same epochs, early stop, best.pt by val loss).
- Eval: eval_ddfu.py per seed and the s012 ensemble, valid + test, both protocols; ddfu_summary.py (val-Dice bin for IoU/Dice).
- Comparison: p2e20_boot.py (paired image bootstrap 2000, seed 0, native) PoSh vs each variant's s012 ensemble, scored once.
- Primary result stays P2-E20 main (official split, main arch). Variants are sensitivity analyses only; no variant is selected on test.
- Queue: run_p2e20e.sh, two GPU workers (shared GPU; a lock serialises memory checks so two starts cannot race; crash -> resume).

## 2026-12-03 ~11:46 — P2-E20f PRE-REGISTRATION (before any training): DDFU-Net filter variants on DDR, seeds 0-2
User request 3 Dec: check on DDR too whether the Table-1 reading or the text reading of the DDFU encoder matters. Same two variants
as P2-E20c (fix128 = Table 1 literal, 128 filters all blocks + 128 bottleneck; dbl128 = 128 -> 2048 doubling, no bottleneck),
DDR official split, seeds 0, 1, 2; everything else identical to the P2-E20 DDR runs (train_ddfu.py, early stop, best.pt by val loss).
- Smoke test per arch on DDR first (1 short epoch + 2-image eval, outputs deleted).
- Eval per seed + s012 ensemble, valid + test, both protocols; ddfu_summary.py; p2e20_boot.py ddr s012_{arch} (PoSh vs variant), once.
- Sensitivity only: the primary DDR result stays P2-E20 main. Order: fix128 s0, dbl128 s0, fix128 s1, dbl128 s1, fix128 s2, dbl128 s2.
- Queue run_p2e20f.sh starts after P2-E20e finishes (shared GPU: asl server 4.9 GB + one DDFU run fill it; two runs do not fit).
- 2026-12-03 13:58 P2-E20e interim (bug check: 0 tracebacks/OOM): idrid_rs s1 (27 ep) AUPR mean 61.9; idrid_rs s2 early-stopped at
  epoch 13 with best epoch 3 (val loss on only 5 valid images is noisy: 0.054 -> 0.068/0.073/0.076 -> 0.056 ...), test AUPR mean 45.0
  (MA 14.4). Not a code bug: same pre-registered rule (best val loss, patience 10). Reported as is; noted as instability of the 49/5 split.
  fix128 s1 (20 ep) AUPR mean 58.1.
- 2026-12-03 NOTE (paper re-read, no protocol change): the DDFU-Net paper is inconsistent with itself, not only Table 1 vs text.
  Doubling: "Network Architecture" section ("number of filters in each block of the encoder is doubled") and the Ne/Nd ablation
  ("geometric expansion of filters in the encoder", 5-7 config ~77 M parameters). Fixed 128: Table 1 and the "Encoder Block" paragraph
  ("the same for each block, which is 128"). The 77 M count fits a doubling design (fix128 = 3.4 M), so main/dbl128 follow it; fix128 = Table 1 + Encoder Block reading.

## 2026-12-03 16:52 RESULT P2-E20e (IDRiD variant seeds 1-2 + s012 ensembles; native test; read after completion)
- Bug check: 0 tracebacks/OOM in all 6 train logs and p2e20e_eval.log; all stopped by early stop; P2E20EDONE 16:43.
- Mean AUPR | IoU | Dice (s0 / s1 / s2 / s012 ensemble):
  idrid_rs: 60.0 / 61.9 / 45.0 / 62.5 (ens AUPR 39.0/65.8/84.9/60.2; IoU 41.8; Dice 57.8)
  fix128:   51.9 / 58.1 / 59.2 / 60.7 (ens AUPR 40.0/62.1/83.0/57.8; IoU 41.7; Dice 57.9)
  dbl128:   63.5 / 59.8 / 57.1 / 64.1 (ens AUPR 41.6/65.6/85.0/64.1; IoU 42.4; Dice 58.5)
- Bootstrap PoSh ensemble (P2-E18) minus variant s012, per-image AUPR: rs MA +14.6* HE +11.5* EX +3.7* SE +4.4 n.s.;
  fix128 MA +13.7* HE +12.0* EX +3.2* SE +5.2 n.s.; dbl128 MA +11.7* HE +9.7* EX +2.1 n.s. SE +5.1 n.s. (pooled EX * for all).
- Reading: PoSh is ahead of every variant ensemble on every lesion; significant on MA and HE for all, EX for 2/3 per-image; SE n.s. (14 images).

## 2026-12-05 16:45 — P2-E20f interruption NOTE (no result read)
Machine restarted (up again 16:35); DDR dbl128 s1 had stopped after epoch 21 (last log 06:44; best val 0.01292 at epoch 18, bad 3).
Done before the stop: fix128 s0, dbl128 s0, fix128 s1. Remaining jobs resumed with run_p2e20f_resume.sh (same commands, logs appended):
dbl128 s1 from latest.pt (epoch 21; model, optimiser, scheduler, best/bad restored; data-sampling RNG not restored, so the remaining
epochs differ from an uninterrupted run, which only matters for exact bit-reproducibility), then fix128 s2, dbl128 s2, ensembles, bootstrap.

## 2026-12-05 17:54 — P2-E20f scheduling change (user request; no result read)
After the reboot the asl server was gone and ~9.5 GB was free next to DDR dbl128 s1, so the remaining jobs run on two workers
(run_p2e20f_par.sh, unit cuanet-p2e20g): A = dbl128 s1 (running process kept) then dbl128 s2; B = fix128 s2 now; then the s012 ensembles
and bootstrap as pre-registered. Same commands, thresholds, seeds and outputs; only the order/parallelism changes.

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

## 2026-12-05 18:53 — P2-E20f back to serial (user request; no result read)
The two-worker run slowed each job (dbl128 ~49 min / epoch, fix128 ~43 min) for a small total gain and left ~1 GB GPU memory free.
fix128 s2 was stopped after epoch 0 (latest.pt 18:37) and the parallel queue removed; run_p2e20f_serial.sh (unit cuanet-p2e20s) waits for
the running dbl128 s1, then evaluates it and runs fix128 s2 (resumed from epoch 0) and dbl128 s2 one at a time, then the ensembles and
bootstrap as pre-registered. Same commands and outputs; only the scheduling changes.

## 2026-12-06 13:50 RESULT P2-E20f (DDR filter variants, seeds 0-2 + s012 ensembles; test; read after P2E20FDONE 13:15)
- Bug check: 0 tracebacks/NaN in p2e20f.log and all per-run logs; all 6 runs stopped by early stop (patience 10); n_img per lesion
  124/194/171/42 in every json (same as P2-E20 main); s1 dbl128 resumed after the 5 Dec reboot, fix128 s2 resumed from epoch 0 (logged).
- Native pooled AUPR MA/HE/EX/SE (mean):
  fix128 s0 14.5/45.3/59.0/34.6 (38.4); s1 14.0/50.4/61.1/30.8 (39.1); s2 13.3/45.3/58.2/27.3 (36.0); s012 ens 14.7/49.7/60.6/35.9 (40.2)
  dbl128 s0 14.9/49.9/58.7/37.7 (40.3); s1 16.3/48.6/62.3/45.2 (43.1); s2 16.0/50.5/59.0/35.9 (40.3); s012 ens 16.2/53.1/61.7/44.2 (43.8)
  512 protocol s012 ens: fix128 15.3/44.0/58.8/31.9 (37.5); dbl128 16.9/52.9/60.1/39.8 (42.4).
  Reference (already reported): P2-E20 main ens native 15.2/55.7/61.7/44.0 (44.1), 512 41.6; PoSh ens native 18.9/54.9/61.5/39.9 (43.8), 512 43.2.
- Bootstrap PoSh ens (P2-E18) minus variant ens, pooled AUPR: dbl128 MA +2.7 [-0.1,+5.5] (3-seed row +2.7*), HE +1.9 n.s., EX -0.2 n.s.,
  SE -4.3 n.s.; per-image MA +2.6*, EX 3-seed row -2.6*. fix128 MA +4.2*, HE +5.2 n.s. (per-image +2.6*), EX +0.9 n.s., SE +4.0 n.s.
- Reading: sensitivity only (primary DDR = P2-E20 main, unchanged). Native mean: PoSh 43.8 = dbl128 43.8, main 44.1, fix128 40.2 (tie with
  the two doubling variants). 512 protocol: PoSh 43.2 above all three DDFU ensembles (41.6 / 42.4 / 37.5). MA: PoSh higher than every
  variant (significant vs main and fix128; vs dbl128 per-image * and pooled borderline). SE: DDFU doubling variants higher, n.s.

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

## 2026-12-09 — P1-E8 PRE-REGISTRATION (before any OEFI FundusThick feature is computed): OEFI DME, zero-shot
Question: does the frozen OCT-supervised FundusThick network (colour -> IR-like, red) carry DME signal on an independent public set whose
DME labels are given per eye by retina specialists and are supported by OCT?
Data: OEFI (Hughes-Cano et al. 2024, Comput Biol Med 170:107979; github Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET,
cloned 2026-12-09 to data/oefi/repo). 1,548 colour fundus images (1,174 patients), DME 1,053 / no DME 495. 414 eyes (217 patients) also have
a macular OCT B-scan; on these eyes the fundus and OCT DME labels agree in 414/414 (51 DME). Acquisition dates are not given.
Nothing is fitted, tuned or calibrated on OEFI. Model / preprocessing: exactly P1-E7 (v7 odf_ebrx 5 fold models, ft_channel.py, central 30 deg,
intensity matched to OLIVES IR), channel RED. Green is run only as a sensitivity check.
PRIMARY: the 414 OCT-paired eyes; eye score = mean ft_cst over that eye's fundus images; AUROC(eye score, eye DME), 95% CI by patient
bootstrap (2000, seed 0).
SECONDARY: (a) all 1,548 images, image-level AUROC(ft_cst, DME), patient bootstrap; (b) logistic on the 8 ft features fitted on the 413
IDRiD-train images exactly as P1-E6/E7, applied unchanged to the primary eyes (eye mean of probabilities); (c) green ft_cst on the primary eyes.
Reading rule fixed now: CI lower bound > 0.5 = "DME signal transfers"; otherwise "no evidence of transfer". Reported in thesis/Paper 1 either way.
Caveats fixed now: OEFI DME prevalence is high (68% of images); OCT is single B-scans without a micrometre scale, so no thickness agreement is
computed. Code: code/stage_a_dme/p1e8_oefi_dme.py -> results/stage_a_dme/P1-E8_oefi_dme.txt.
RESULT P1-E8 (read after the entry; results/stage_a_dme/P1-E8_oefi_dme.txt):
  PRIMARY 414 OCT-paired eyes (51 DME, 217 patients): red ft_cst AUROC 0.595 [0.497, 0.685] -> CI includes 0.5: NO EVIDENCE OF TRANSFER.
  (a) all 1,548 images: 0.435 [0.401, 0.469] (below chance). (b) logistic 8 ft: 0.573 [0.457, 0.681]. (c) green: 0.606 [0.519, 0.690].
  Mean predicted CST on primary eyes: DME 319.6 vs no DME 313.6 um. Reported as a negative external result; no post-hoc change is made.

## 2026-12-09 — P1-E9 PRE-REGISTRATION (second round, planned AFTER P1-E6/E7/E8 results were seen): colour -> IR preprocessing
Motivation: P1-E8 (OEFI) gave no evidence of transfer, and a DDR example showed that the image-centre crop is not centred on the fovea, while
the CST is read at the map centre. This is a follow-up round; IDRiD-test, Messidor-2 and OEFI were already scored once with the original
preprocessing, so these new test numbers are weaker evidence and will be labelled "second round" in the thesis/papers.
Model unchanged (v7 odf_ebrx 5 folds, red channel). Code: code/stage_a_dme/ft_variant.py (copy of ft_channel.py).
Candidates (4): crop {centre (original), fovea} x intensity {meanstd (original), hist}.
  fovea = darkest point of the blurred green channel within 0.3 retina diameters of the retina centre (fixed now; visually checked on 10
  IDRiD-train images only); the 30-degree crop is centred there. hist = quantile mapping to the pooled OLIVES IR reference intensities.
SELECTION (validation only): AUROC(ft_cst, DME grade >= 1) on the 413 IDRiD-train images. The candidate with the highest AUROC is chosen;
the original (centre, meanstd; 0.58 in P1-E6) wins ties within 0.005.
TEST (once, chosen candidate only, ft_cst AUROC): IDRiD-test (103), Messidor-2 (1,744 gradable, 151 DME), OEFI primary 414 eyes (51 DME),
same CIs as P1-E6/E7/E8. If the original wins selection, no test is re-run and the round is reported as "no better preprocessing found".
Reading rule: CI lower bound > 0.5 = transfer; the comparison with round 1 is descriptive only.
Code: code/stage_a_dme/p1e9_select.py, p1e9_test.py -> results/stage_a_dme/P1-E9_*.txt.
SELECTION P1-E9 (IDRiD-train 413, read after the entry; results/stage_a_dme/P1-E9_select.txt): centre/meanstd 0.575 (reproduces round 1
exactly), centre/hist 0.578, fovea/meanstd 0.618, fovea/hist 0.632 -> CHOSEN fovea + hist. Now tested once (code p1e9_test.py).
RESULT P1-E9 (read after the entry; results/stage_a_dme/P1-E9_test.txt), chosen fovea+hist vs round 1:
  IDRiD-test 0.566 [0.446, 0.676] (r1 0.656); Messidor-2 0.537 [0.485, 0.586] (r1 0.655); OEFI primary 0.548 [0.453, 0.645] (r1 0.595).
  -> No transfer on any test set; the validation gain (0.575 -> 0.632 on IDRiD-train) did not generalise. Round-1 preprocessing stays
  in the pipeline and in Stage C. Reported as a negative second round. (OEFI all-images 0.632 vs r1 0.435 is secondary, mixed.)

## 9 Dec 2026, post-hoc reporting (no new model fitting)
- P1 CST R^2 (1-SSE/SST), out of fold, calibrated CST, 759 visits, patient bootstrap 2000 seed 0: FundusThick (15) 0.574 [0.430, 0.671]; single 0.530; Ebrahimi single 0.488; DeepRT 0.179; FundusThick+ 0.625. Script stage_a/code/eval_r2_p1.py, output stage_a/results/R2_P1.md. For orientation vs Sukei 2024 (OLIVES fundus, hold-out, R^2 0.286); splits differ.
- Paper 1: DDR grading paragraph and table moved out (reported only in Paper 3); OEFI (P1-E8) and second round (P1-E9) added to the colour-transfer section.
