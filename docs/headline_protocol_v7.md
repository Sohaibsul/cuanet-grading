# CUA-Net: fixed results protocol (frozen 2026-10-22, before the VA-PBR, IDRiD-training and Stage C v8 test results)

Purpose: the presentation (23 Oct 2026) and the final defense show the SAME tables, metrics, comparisons and selection rules.
Numbers may be updated by runs that follow these rules; the structure and the rules do not change. A new idea is added as an extra
row of the same table, chosen by the same validation rule, never by a test result.

General rules (all stages)
- Proposal datasets only: OLIVES (Stage A), DDR + IDRiD (Stage B), DDR (Stage C). FIVES is used only to train the vessel tool (Stage B).
- Every model / hyper-parameter / read-out / blend weight is chosen on a VALIDATION split; each test split is evaluated once.
- Every new component is compared with the identical-recipe arm without it (same data, init, seeds, epochs); significance by paired
  bootstrap (patients for OLIVES, images for DDR / IDRiD); 95 % CI reported; "significant" = CI excludes 0.
- Literature numbers are shown in their own rows, marked "published, other data / protocol" when not directly comparable.
- Negative results are reported in one table (idea, result, lesson).

## Stage A (OLIVES, 5 patient-level folds, out-of-fold, 759 visits with clinical CST)
Headline table T-A1, metrics: CST Pearson r, CST MAE (um, calibrated on the validation fold), ci-DME AUROC (CST >= 300 um),
sensitivity / specificity at 300 um. Rows (fixed):
  1. Zero-shot OCTCube-IR embedding + ridge (published encoder)
  2. Previous Stage A embedding + ridge (v6)
  3. Ebrahimi-style U-Net, re-implemented, same folds (baseline from the literature)
  4. ODF, proposed (label-free: OCT supervision only)            <- the METHOD headline
  5. Hybrid: Stage A embedding + ODF CST                         <- the SYSTEM headline
  6. Ebrahimi et al. 2026, published (other data): AUROC 0.869, sens 69.1, spec 88.7
CST read-out rule (fovea / centre) chosen on the validation folds (eval_odf.py). Ablations in a second table T-A2: zero-shot tokens,
L1 without uncertainty / biomarkers, VAM box. Table T-A3: OCT-biomarker AUROC from the fundus (B-scan and volume level).
Retrieval (R@1) is shown only as a sanity check of the alignment, not as a headline.

## Stage B (lesion segmentation; MA = the focus of the proposal)
Final Stage B model rule: among the 3-seed ensembles PBR and VA-PBR, the one with the higher DDR VALIDATION MA AUPR (blend w chosen on
DDR validation). If IDRiD training (chain E) is run, it is a separate row ("+ IDRiD train"), not a replacement.
Table T-B1, DDR test (225 images, native resolution): per lesion AUPR, Dice, IoU, sensitivity, specificity + means.
  Rows: v6 B3 ens3 | control ens3 | PBR ens3 | VA-PBR ens3 | literature (HRDecoder, DDFU-Net, published protocols).
Table T-B2, IDRiD test (27 images, external: never trained on), same metrics, scale and w chosen on IDRiD train.
  Rows: Thesis-1 Attention U-Net | v6 B3 ens3 | control ens3 | PBR ens3 | VA-PBR ens3 | (+ IDRiD train) | literature.
Paired tests: PBR vs control, PBR vs B3, VA-PBR vs PBR (= the vessel prior), on DDR and on IDRiD.
Mean of 3 seeds of single-model differences reported next to the ensemble difference.

## Stage C (DDR grading)
Test set: leakage-free DDR test (images used by Stage B training removed, 3630) for every fusion row; the official gradable test
(3759) only for the image branch, to compare with the literature (arXiv 2602.03622: QWK 0.861; RETFound 0.776).
Image branch: ConvNeXt-S 768 trained on DDR ONLY (FGADR-trained branches are retired).
Table T-C1, metrics: QWK (argmax and expected-cost), accuracy, macro-F1, grade-1 sensitivity, ECE. Rows (fixed):
  M1 image only (calibrated) | M2-v6feat image + evidence without uncertainty / vessel features | M2 image + v8 evidence (proposed) | M3 evidence only
The proposed system = M2 + uncertainty-aware referral; its numbers are reported whatever they are.
Table T-C2, selective prediction: AURC and QWK / accuracy / grade-1 sensitivity at 100 / 90 / 80 / 70 % coverage,
  max-probability referral vs uncertainty-aware referral; paired bootstrap of AURC.
Evidence model rule: the Stage B final model (rule above), with its validation-chosen w.

## Cross-stage links (one slide)
A -> C: fundus-only DME screening on OLIVES (T-A1 rows 4-5). B -> C: evidence ablation (T-C1 M2 vs M2-v6feat vs M1) and grade-1 sensitivity.
B internal: vessel prior (VA-PBR vs PBR).

## Proposal objective table (kept up to date, same rows)
1 multimodal | 2 small lesions | 3 uncertainty | 4 vessel prior | 5 explainability | 6 public datasets & metrics | semi-supervised (Thesis-1 promise) | efficiency (params, ms / image)

## Amendment 1 (2026-10-22 20:00, user decision, before any FGADR-based v8 test result)
The user allowed FGADR (and FIVES) as extra TRAINING data where it helps the proposal aims; validation and test sets are unchanged
(DDR valid / test, IDRiD test, OLIVES folds). Consequences, fixed now:
- Stage B gets extra rows "+ IDRiD train" (chain E) and "+ IDRiD train + FGADR" (chain F); they compete for the final model by the same
  DDR-validation MA AUPR rule (with PBR ens3, VA-PBR ens3 and the 6-model PBR+VA-PBR ensemble).
- Stage C image branch = ConvNeXt-S 768 trained on DDR + FGADR (DDR validation QWK 0.938); the DDR-only retraining is dropped.
- FGADR use is stated in every table that contains an FGADR-trained model.

## Amendment 2 (2026-10-22 23:55, before any chain-F or Stage C v8 result)
Time constraint (results needed by 09:00): the Stage C evidence model is chosen (same DDR-validation MA AUPR rule) among PBR ens3,
VA-PBR ens3, VA-PBR + IDRiD ens3 and the 6-model ensemble; the DDR + IDRiD + FGADR arm (chain F, ~04:30) is reported for Stage B only.
Stage C starts after chains E2 and G instead of after chain F.

## Amendment 3 (2026-10-23 01:55, after the odf_ebr result, before any odf_ebrx / odf_ebrtok result)
The faithful Ebrahimi re-implementation (odf_ebr) reached CST r 0.704 / AUROC 0.920 vs ODF 0.671 / 0.915 (difference n.s.). It is reported
as the literature baseline row in T-A1 (replacing the ResNet34 "Ebrahimi-style" U-Net, which stays as an extra row). Two new rows test
whether the CUA-Net Stage A contributions add to that stronger backbone: odf_ebrx (+ heteroscedastic NLL + SSIM + biomarker heads) and
odf_ebrtok (+ OCTCube-IR Stage A tokens). The Stage A headline model is the row with the best mean VALIDATION-fold CST r among
odf_f, odf_ebrx, odf_ebrtok (validation r printed in ODF_SUMMARY.md); test numbers of all rows are reported.

## Amendment 4 (2026-10-23 15:30, after the workshop; before any of these results)
Follow-up experiments requested after the presentation (MA Dice; role of the retrieval-trained tokens). Rules fixed now:
- Token ablation: ODF+ with the published zero-shot OCTCube-IR tokens (odf_ebrtok_zs), identical recipe; reported next to ODF+ (retrieval-
  trained tokens) and the no-token variant (odf_ebrx). No headline change.
- Threshold: per-lesion probability threshold for Dice / IoU chosen on DDR VALIDATION (pooled Dice, grid 0.05-0.95), applied unchanged to
  DDR and IDRiD test; reported as an extra column next to the fixed-0.5 Dice.
- Higher resolution: VA-PBR + IDRiD retrained with IDRiD at scale 0.40 (a priori, closest to the 1440-px HRDecoder input; not tuned),
  same recipe / seeds / DDR-validation epoch rule, w = 0 as for the 51.3 model; IDRiD test once at scale 0.40, paired vs the 0.27 model.

## Amendment 5 (2026-10-26, before any pseudo-label result): semi-supervised Stage B (Thesis-1 promise) and full B -> C rerun
- Unlabelled pool: DDR GRADING TRAIN images with grade 0-4, minus every DDR lesion-segmentation image (train, valid AND test: 152 of the
  225 segmentation test images are in the grading train list) -> no image of any test set and no grading valid / test image is used.
- Selection (fixed): random 1,400 images with grade >= 1 that get >= 1 confident MA peak + 500 grade-0 images (seed 0).
- Teacher: PBR ensemble (3 seeds, DDR-only, w 0.25 = the DDR-validation choice), single pass (no flip TTA, speed). Pseudo masks at input scale 0.58: lesion = blended /
  segmentation probability >= 0.5; native MA mask = discs of the confident peaks (heat >= 0.5). Grade cleaning: grade 0 -> all lesion
  masks empty (no DR = no lesions); grade >= 1 without any confident MA peak -> image dropped.
- Student: VA-PBR, same init / seeds / 16 epochs / recipe; training cache = DDR seg train x3 + IDRiD train (0.27) x3 + pseudo x1;
  epoch selection on DDR VALIDATION (real labels). Compared (paired) with VA-PBR + IDRiD, which differs only by the pseudo images.
- w chosen on DDR validation (MA AUPR); IDRiD test at 0.27, w 0. Stage C rerun = evidence from the student ensemble (valid + test),
  fusion_v8 unchanged (tag v9); compared with the v8 Stage C on the same leakage-free test.
- Correction (26 Oct, after ~20 teacher outputs, before any student training): PBR peak confidences never reach 0.5 (0 peaks even on
  grade-4 images), so the 'confident peak (heat >= 0.5)' rule would drop every image. Replaced by the evaluation operating point:
  confident MA = connected component of the blended MA map >= 0.5 (w 0.25); native MA mask = that mask resized (nearest) to native.

## Amendment 6 (2026-10-26 16:45, committee: "train on the dataset you test on"; before any student was trained)
The Amendment-5 student (DDR + IDRiD + pseudo) is cancelled before training. Two dataset-pure semi-supervised arms instead:
- DDR arm: VA-PBR student, DDR seg train x3 + DDR grading pseudo labels x1 (the existing Amendment-5 pseudo set, teacher DDR-only PBR);
  3 seeds, DDR-validation epochs and w; DDR test (headline) paired vs VA-PBR DDR-only ens3; IDRiD test reported as cross-dataset only.
  Stage C rerun with this student's evidence (fusion_v8 unchanged).
- IDRiD arm: everything IDRiD-only, ADE20K init (as the IDRiD-only arm): teacher = IDRiD-only PBR (seed 0, w 0.75 chosen on the IDRiD
  validation split); unlabelled pool = IDRiD GRADING train (413) minus every image that duplicates an IDRiD segmentation train / test image
  (normalised 24x16 grey correlation > 0.95: 25 of the 27 segmentation test images are in the grading train set); same pseudo rules
  (grade 0 -> empty, grade >= 1 needs >= 1 blended-MA component). Student = PBR, real IDRiD train (44) x10 + pseudo x1, 30 epochs,
  IDRiD validation split (10) for epochs and w; baseline = IDRiD-only PBR with seeds 1, 2 added (3 seeds); IDRiD test once, ens3 vs ens3.
- The DDR + IDRiD models (51.3, scale 0.40) stay as extra rows, labelled "trained on DDR + IDRiD".
- Correction (26 Oct 17:00, before any IDRiD-arm training): the > 0.95 / 24x16 duplicate test flagged 395 of 413 grading images (all fundus
  images look alike at that size). Replaced by: each of the 81 segmentation images removes its single best-matching grading image if the
  normalised 64x43 grey correlation is > 0.98 (true copies score ~1.0).
- Decision (26 Oct 17:20, before any IDRiD-arm training): IDRiD pseudo labels DROPPED. With a vessel high-pass signature, 58 of the 81
  IDRiD segmentation images have an exact copy (corr ~1.0) in the IDRiD grading train set and ~20 more score 0.72-0.88 with no clear gap,
  so a leak-free unlabelled IDRiD pool cannot be guaranteed. IDRiD arm = IDRiD-only PBR, 3 seeds (seeds 1, 2 added), ens3 on IDRiD test.
  The DDR arm (DDR only + DDR pseudo) is unchanged.
- IDRiD arm Dice (26 Oct 23:15): the fixed-0.5 Dice of the 3-seed PBR ensemble collapses (MA 18.7: averaged rendered discs fall below 0.5),
  so, as Amendment 4 prescribes for Dice, the per-lesion threshold was chosen on the IDRiD VALIDATION split (10 images, not trained on):
  MA 0.20 -> IDRiD test MA Dice 52.3 (IoU 35.4); AUPR (threshold-free) MA 51.9, mAUPR 67.9.

## Amendment 7 (2026-10-27 00:30, committee: train on the test dataset; before any result)
Stage C image branch retrained on DDR ONLY (train_cnn_v8.py --no_fgadr): ConvNeXt-S, 768 px, retina 800, batch 4 x grad-accum 2, 15
epochs, epoch chosen on DDR validation QWK (script default), i.e. the cnnv7_cnxs768 recipe without FGADR. Fusion / referral rerun with
the unchanged v8 lesion evidence (6-model PBR / VA-PBR ensemble, DDR-only) -> tag v10. Reported next to v8 (DDR + FGADR image branch).

## Amendment 8 (2026-10-27, Stage A, written before any result of these rows)
Goal: improve the fundus-only DME / CST read-out without new training, using only the saved out-of-fold (OOF) outputs of models
already trained on the same 5 patient folds. Two new rows, both fixed here:
- ODF+ ens3 = mean of the validation-calibrated CST of the three Ebrahimi-family U-Nets (odf_ebr, odf_ebrtok, odf_ebrtok_zs);
  each model's CST read-out rule and calibration exactly as eval_odf.py (validation folds only).
- Hybrid+ = the Hybrid (ridge / logistic on [Stage A embedding, odf_ebrtok CST x 20], same CV and penalty grid) plus, each
  repeated 5x: ring thickness means of the predicted map (1, 3, 6 mm discs = r 3, 9, 18 cells of the 56 grid), central predicted SD,
  and the 9 volume-level biomarker probabilities, from odf_ebrtok and odf_ebrtok_zs (all OOF test outputs).
Headline comparison: Hybrid+ vs Hybrid and ODF+ ens3 vs odf_ebrtok (paired patient bootstrap, 1000). Reported whatever the sign.

## Amendment 9 (2026-10-27, Stage A, written before any result)
ODF+ with multi-layer tokens (odf_ebrtok_ml): tokens of OCTCube-IR blocks 12, 18 and 24 (same per-fold Thesis-1 encoders f0..f4),
concatenated on the channel axis (3072) -> LayerNorm -> Linear 3072->128, injected exactly as ODF+; all other settings identical to
odf_ebrtok (nll_ssim, bm_w 0.5, 60 epochs, patience 10, seed 0). Compared with odf_ebrtok (paired patient bootstrap).
If it is better on the VALIDATION folds (mean val CST r of the 5 models, the eval_odf.py rule score), it replaces odf_ebrtok in the
ensemble and the Hybrid+ of Amendment 8 (rows reported as "ens3-ml" / "Hybrid+-ml"); otherwise Amendment 8 rows stay headline.

## Amendment 10 (2026-10-27, Stages B and C, written before any result)
Stage B, IDRiD-only arm at scale 0.40 (idronly04_pbr): identical to the IDRiD-only PBR arm (ADE20K init, IDRiD 44 train / 10 valid
of cache/idrid_only/SPLIT.txt, 30 epochs, repeat 20, lr 6e-5, pbr_w 0.5, seeds 0-2) except the input scale 0.40 (cache idrid_seg_s0.4).
w = median of the three seeds' IDRiD-validation w; ens3 scored once on IDRiD test at 0.40. Dice threshold per lesion chosen on the
10 validation images (thr_idrid_val.py, the Amendment 6 rule). Compared with the 0.27 IDRiD-only ens3 (51.9 / 52.3), paired bootstrap.
Headline IDRiD-only row = whichever has the higher pooled MA AUPR on the 10 VALIDATION images (decided before the test is read).
Stage C, DDR-only image ensemble (cnnv10_ens2): a second DDR-only ConvNeXt-S 768 image branch, identical to cnnv9_ddronly768 except
seed 1 (cnnv10_ddronly768_s1); probabilities of the two averaged (valid and test), then fusion_v8.py with the unchanged v8ens6 evidence
-> tag v11. It replaces v10 as the DDR-only main rows only if the image-branch DDR VALIDATION QWK (grades 0-4, saved hflip-TTA
valid probabilities, argmax) of the ensemble is higher than that of cnnv9_ddronly768 alone; v10 otherwise. (fusion_v8 reports no
validation QWK, so the rule uses the image branch; fixed before training.)

## Amendment 11 (2026-10-27, Stage A token probe, written before any result)
Question: do the OCTCube-IR patch tokens carry LOCAL OCT thickness information at the right place?
Target per token = mean OCT-derived thickness (thick_fixed, um) of the 4x4 cells of the 56x56 grid under that 16x16-pixel patch;
patches with >= 12 finite cells only. Probe = ridge regression token (1024-d) -> local thickness, trained on patches of the 3 training
folds (random 60,000 patches, seed 0), alpha from {1, 10, 1e2, 1e3, 1e4} on the validation fold (k+1), scored on all patches of test
fold k; pooled out-of-fold over the 5 folds. Aligned tokens of test fold k come from encoder f_k (never saw fold k), for every visit.
Rows: aligned (f, block 24, headline), zero-shot (zs, block 24), shuffled (aligned tokens of a random other visit, same patch position),
position-only (training mean thickness of each of the 196 positions). Extra rows: blocks 12 and 18 of f and zs.
Metrics: Pearson r and MAE over all test patches, and "beyond-position" r = correlation after subtracting the position mean
(training folds) from both prediction and target. Headline test: aligned vs zero-shot beyond-position r, patient-cluster bootstrap 1000.
Reported whatever the sign.
Shuffle test (same amendment): the trained odf_ebrtok fold models (no retraining) predict validation and test visits with the tokens
of a random visit of ANOTHER patient in the same fold (seed 0), tag odf_ebrtok_shuf, scored with eval_odf.py exactly as odf_ebrtok.
If tokens are used, CST r / DME AUROC drop vs odf_ebrtok (paired bootstrap). Reported whatever the sign.

## Amendment 12 (2026-10-27, Stage A, written before any result)
Encoder trained for thickness (odf_ebrlora): ODF+ with the fold-k Thesis-1 OCTCube-IR fundus tower inside, frozen (bf16) except
LoRA (rank 8, alpha 16, B zero-initialised) on Wqkv / out_proj / fc1 / fc2 of its last 8 blocks; tokens computed on the fly from the
augmented image. Initialised from odf_ebrtok_fold<k>.pt (so it starts from the current ODF+), then trained with the same losses
(nll_ssim, bm_w 0.5, same augmentation) for 20 epochs, patience 6, batch 16, lr 1e-4 (OneCycle), epoch selection on validation map MAE.
Checks: (1) token probe (Amendment 11 recipe) on the fine-tuned tokens vs aligned block-24 tokens; (2) eval_odf.py odf_ebrtok vs
odf_ebrlora. Rule: odf_ebrlora replaces odf_ebrtok in the ensemble and in Hybrid+ only if its mean VALIDATION CST r (eval_odf.py rule
score) is higher; otherwise reported as an extra row. Runs after the Amendment-10 chain (GPU memory).

## Amendment 13 (2026-10-27, Stage A DME checks, written before any result)
No training; saved out-of-fold predictions only (stage_a/code/dme_checks.py). (1) DME threshold robustness: AUROC and sensitivity /
specificity of every Amendment-8 row at CST >= 300 (headline), 305 and 320 um (DRCR.net Spectralis cut-offs). (2) Expert edema label:
visit positive if a grader marked DRT/ME on any B-scan (secondary: DRT/ME or IRF); visits with expert B-scan labels; scores = ODF+
ensemble calibrated CST (fundus only), and on the overlap with clinical CST also Hybrid+ probability and the clinical Spectralis CST.
AUROC with patient-cluster bootstrap 95% CI. Reported whatever the result; the CST >= 300 headline is not changed by these checks.

## Amendment 14 (2026-10-27, Stage A literature baselines, written before any result)
Two high-impact methods re-run on OLIVES with our 5 patient folds (validation = next fold), after the Amendment-12 run:
(a) Holmberg et al. 2020, Nat. Mach. Intell. (IR fundus -> OCT thickness): DeepRT re-implemented in PyTorch from the public code
    (ResNet-v2 bottleneck encoder enc_filters 8, U-Net decoder dec_filters 32, dropout 0.1, input 256, from scratch, MAE loss, SGD lr 1e-3
    momentum 0.9, batch 10), trained on our OCT thickness targets (output pooled to the 56 x 56 grid), our augmentation, 60 epochs,
    patience 10, tag odf_deeprt; scored with eval_odf.py exactly like ODF+ (CST r, MAE, DME AUROC) and paired vs odf_ebr / odf_ebrtok.
(b) Varadarajan et al. 2020, Nat. Commun. (fundus -> OCT-derived ci-DME): Inception-v3 (ImageNet) classifier, input 299, multi-task
    sigmoid heads ci-DME (clinical CST >= 300 um) + IRF + SRF (grader labels), masked BCE, Adam 1e-4, 30 epochs, patience 8, epoch on
    validation ci-DME AUROC (train_dme_cls.py). Compared on ci-DME AUROC (759 visits) and on the graders' edema label with ODF+ ensemble
    and Hybrid+ (paired patient bootstrap). Deviations from the papers (epochs, LR schedule, single model instead of ensembles) are
    listed as such; results reported whatever they are.

- Amendment 14 note (2026-10-27 19:45, before any DeepRT result): the first DeepRT run crashed at start (lr variable only set when --init_tag was given). Fixed by setting lr = --lr (or 3e-4) for every model; no other change. DeepRT reruns after the Varadarajan folds (night_a14b.sh), same settings.

## Amendment 15 (2026-10-27 22:40, before any result): other frozen foundation models as the token source
Question (paper reviewers): is the OCT-aligned OCTCube-IR encoder needed, or does any strong frozen encoder give the same gain?
- Token sources (frozen, no fine-tuning): RETFound-Green (retinal colour-fundus foundation model, ViT-S/14, 384-d, local weights) and
  DINOv2-L/14 with registers (natural images, 1024-d, timm). Same cached 224 x 224 IR, resized to 392, ImageNet normalisation, final-norm
  patch tokens 28 x 28, 2 x 2 average-pooled to 14 x 14 (cache_fm_tokens.py).
- Model and training identical to odf_ebrtok_zs (ODF+ U-Net, nll_ssim, bm_w 0.5, 60 epochs, patience 10, same 5 patient folds); only the
  token source and the LayerNorm/Linear input width change. Tags odf_ebrtok_rfg, odf_ebrtok_dinol.
- Reported for every model (eval_odf.py): map MAE, CST r, CST MAE, DME AUROC, biomarker AUROC, paired vs odf_ebrtok.
- Ensemble rule (eval_fm.py): candidates ens3, ens3 + RETFound-Green, ens3 + DINOv2-L, ens5. Validation score = mean over the 5 validation
  folds of r between the members' mean calibrated validation CST and the clinical CST (ens3 = 0.7746, computed before training). Highest
  validation score wins, ens3 kept on ties. If a new ensemble wins it replaces ens3 as the headline, and Hybrid+ is refitted with the
  winner's members' map features (adopted if its validation-free OOF result is reported next to the old Hybrid+; both rows are shown).
- If no candidate beats ens3 on validation, the result is reported as "OCT-aligned tokens vs generic foundation-model tokens".

## Amendment 16 (2026-10-27 23:00, before any result): IDRiD-only multi-scale ensemble for HE / EX / SE
- Reason: on IDRiD, SE (74.2) is below HRDecoder (77.7). HE / EX / SE are large lesions; the 0.27-scale models (Amendment 6/7) see more
  context, the 0.40-scale models (Amendment 10) more detail.
- Method (no training): HE / EX / SE probability = mean of the 0.40 ens3 and the 0.27 ens3 (same IDRiD-only 44-image training, same
  seeds). MA is unchanged (0.40 ens3 + PBR, w 0.5), so the MA headline cannot change.
- Rule: computed on the 10 IDRiD validation images first. The multi-scale ensemble replaces the 0.40 HE / EX / SE numbers only if the mean
  pooled validation AUPR over HE, EX and SE is higher than with 0.40 alone; the test is run only after that decision is logged.
  Dice / IoU thresholds again chosen on the same 10 validation images (thr_idrid_val.py).

## Amendment 17 (2026-10-27 23:10, before any result): DDR PBR at a larger input scale (0.80 instead of 0.58)
- Reason: DDR test MA AUPR (19.0) is below M2MRF (28.5) and HRDecoder (24.6). At scale 0.58 the median DDR MA is only ~4 px wide; on
  IDRiD a larger scale helped MA on validation (0.27 -> 0.40). Scoring at 512 x 512 (DDFU-Net protocol) did not change our MA AUPR
  (18-22), so the gap is not an evaluation-resolution artefact.
- Same recipe as ma_pbr_s0/1/2 (same B3 init per seed, 16 epochs, repeat 5, patch 512, lr 3e-5, pbr_w 0.5, epoch chosen on DDR
  validation), only the cache scale changes: cache/ddr_seg_s0.8 (built by the v6 cache_ddr_seg.py, written in V7).
- Rule: DDR validation (149 images, native resolution) pooled MA AUPR of the 0.80 ens3 at its best w vs the 0.58 ens3 (0.3935, w 0.25,
  already on disk). 0.80 replaces 0.58 as the DDR headline only if it is higher; w = argmax on validation. The DDR test is run in both
  cases and reported (as headline or as an extra row).

## Amendment 18 (2026-10-27 23:40): ablations and external grading test for the papers
(a) Stage C evidence ablation (ablation_c.py): M2 refitted on DDR validation without one evidence group / with one group only (MA 9, HE 9,
    EX 5, SE 5, uncertainty 12, vessel 4); leakage-free test; paired bootstrap vs the headline M2. Reporting only: the headline is unchanged.
    Also the official 3,759 test rows for M1 / M2 at 100 % and 80 % coverage.
(b) Stage B PBR component ablation (ablation_b.py) from evaluations already on disk (all w / scales were fixed on validation earlier).
(c) Stage C external test (ext_idrid_c.py) on the IDRiD Disease-Grading TEST set (103 images), TEST ONLY: image branch cnnv10_ens2,
    evidence from the DDR-only v8ens6 Stage B ensemble at scale 0.27 (chosen earlier for these models on the IDRiD segmentation train split)
    with w 0.25, fusion fitted on DDR validation and applied unchanged. No IDRiD grading image is used for training, tuning or calibration.

## Amendment 19 (2026-10-28, before any training): SE-focused IDRiD-only PBR at scale 0.40
Motivation: SE (and HE) trail published IDRiD models. Same recipe as Amendment 10 (`idronly04_pbr_s{0,1,2}`), changed only in:
CE class weights MA/HE/EX/SE 3 / 1.5 / 1 / **2.5** (was 1 for SE); **30%** of crops centred on SE pixels when the image has SE; epoch selection
on the mean of validation [MA (best w), HE, EX, SE] AUPR instead of MA alone. 3 seeds (`idrse04_pbr_s*`), w = median of the seeds' best w.
**Decision rule (10 validation images, pooled AUPR, ens3 at scale 0.40):** adopt for the paper only if SE AUPR > the Amendment-10 ensemble's
(0.6184) **and** the mean of MA/HE/EX/SE AUPR is not lower than Amendment 10's. Otherwise Amendment 10 stays the headline; the test is still run
and reported (pre-registered negative result). The IDRiD test is read only after the decision is logged.
(protocol note: NaN guard added to selection score in smoke test, before any real training)

## Amendment 20 (2026-10-28, before any training): more seeds in all three stages (last GPU runs before the machine is handed back)
Same recipes as the current headline models; only the number of seeds changes. Every rule is validation-only; tests are read after the decision.
- **Stage A:** the five ens5 members (odf_ebr, odf_ebrtok, odf_ebrtok_zs, odf_ebrtok_rfg, odf_ebrtok_dinol) are retrained with seeds 1 and 2
  (tags <member>_s1/_s2, 5 folds each). ens15 replaces ens5 only if its validation score (eval_fm.val_score) is higher than ens5's (0.7892).
  Hybrid+ is re-fitted with the winner's token members (eval_seeds.py → SEEDS_SUMMARY.md).
- **Stage B (IDRiD-only, scale 0.40):** two more seeds (3, 4) of the Amendment-19 winner (idrse04 if A19 adopted, else idronly04). ens5 replaces
  ens3 only if the mean of the MA/HE/EX/SE validation AUPR (10 validation images, pooled) is higher than ens3's. w = median of the 5 seeds' best w.
- **Stage C:** a third DDR-only image-branch seed (cnnv10_ddronly768_s2, same recipe as s1). The 3-seed mean replaces cnnv10_ens2 only if its
  DDR validation image-branch QWK is higher (0.9430); then fusion v12 = fusion_v8 with the same v8ens6 evidence.

## Amendment 21 (2026-10-28, before any training): IDRiD-only PBR-Net at input scale 0.55
Motivation: on IDRiD, going from scale 0.27 to 0.40 raised every lesion (EX 80.1→85.4, SE 69.6→74.2, MA 51.9→53.2); EX/HE/SE still trail
RTNet / HRDecoder / DDFU-Net, which all work at higher effective resolution. Same recipe as Amendment 10 (idronly04), only the IDRiD scale
changes to 0.55 (cache idrid_seg_s0.55, same 44/10 split), 3 seeds (idronly055_pbr_s0-2), w = median of the seeds' best w.
**Rule:** adopt only if the mean of MA/HE/EX/SE pooled AUPR on the 10 validation images (ens3 at 0.55) is higher than idronly04 ens3's
(0.6818). Test at 0.55 read after the decision; paired vs idronly04 ens3. Runs after Amendment 20.

## Amendment 22 (2026-10-28, before any result): DDR two-scale ensemble (no new training) + literature-protocol rows
DDR MA is the weak point (19.0). The three scale-0.80 models trained in Amendment 17 (ddr08_pbr_s0-2) are combined with the three headline
scale-0.58 models (ma_pbr_s0-2): all four lesions, segmentation and rendered MA averaged over the two scale groups (eval_pbr --ms_all).
**Rule (DDR validation, 149 images):** w for the 6-model ensemble = the w with the best validation MA AUPR; adopt only if its mean of
MA/HE/EX/SE validation AUPR is higher than the headline ma_pbr ens3 at w 0.25 (both re-scored by the same script). Test read after.
**Protocol rows (report only, never used for choices):** the DDR headline scored as in M2MRF / HRDecoder (whole image resized to 1024 × 1024,
masks nearest / any).

## Amendment 23 (2026-10-28, before any training): one-lesion specialists for HE, EX and SE (IDRiD-only, scale 0.40)
As DDFU-Net's single-task models: same data, split, scale and schedule as idronly04, but the segmentation loss uses only the target lesion
channel (--lesion_only), no PBR loss (pbr_w 0), and the epoch is chosen on that lesion's validation AUPR (--select). 3 seeds per lesion.
**Rule per lesion (10 validation images, pooled AUPR, ens3):** the specialist replaces the headline for that lesion only if its validation AUPR
is higher (headline idronly04 ens3: HE 0.7178, EX 0.8113, SE 0.6184). MA always comes from PBR-Net. Tests read after the decisions; paired
per-lesion tests vs the headline. Runs after Amendment 22.

## Amendment 24 (2026-10-28, analysis only, no training and no model choice): Stage A uncertainty for referral
U = sqrt(mean member sd^2 + variance of member calibrated CST) of the ens5 members; Spearman(U, |error|) and metrics when only the most
certain 90/80/70 % of visits are kept (stage_a/code/eval_uncert.py → UNCERT_SUMMARY.md). Definition of U fixed before the analysis.

## Amendment 24 (2026-10-28, before any result): IDRiD super-ensemble (stacking of already-trained models, no new training)
Candidates (all IDRiD-only, w 0.5): C1 = idronly04 ens5 (A20); C2 = C1 + idrse04 s0-2 (8 models, scale 0.40); C3 = C2 at 0.40 averaged with
idronly055 s0-2 at 0.55 for all lesions (eval_pbr --ms_all). Rule: the candidate with the highest mean MA/HE/EX/SE validation AUPR (10 images)
is tested; it replaces the headline only if that mean exceeds the headline's (idronly04 ens3, 0.6818). Runs after Amendment 23.

## Amendment 25 (2026-10-28, reviewer comment 1, before any result): equally sized ensemble of the strongest baseline
The Ebrahimi U-Net (odf_ebr recipe) is trained with 15 seeds in total (s0-s2 exist; s3-s14 new), 5 folds each. Its calibrated-CST ensemble is
compared with the FundusThick 15-member ensemble by paired patient-cluster bootstrap (CST r, CST MAE, AUROC). Runs in parallel on free GPU memory.

## Amendment 26 (2026-10-28, reviewer comment 1, before any result): stronger single FundusThick model
Single-model variants (5 folds, same recipe otherwise): bnll = beta-NLL (beta 0.5) + SSIM; cw = centre-weighted loss (central 1 mm x3, inner
ring x2); multi = OCT-aligned + RETFound-Green + DINOv2-L tokens concatenated in one network; multi_bnll_cw = all three. Rule: the variant with
the highest validation CST correlation (eval_fm.val_score on the single model) is the new single model; it is compared with the Ebrahimi single
model on the test folds (paired patient-cluster bootstrap). Runs before Amendment 25 in the same GPU lane.

## Amendment 27 (2026-10-29, before any result): ICDR rule grade from Stage B lesions + agreement referral (stage_c/code/icdr_rule.py)
Thresholds chosen on DDR validation (max QWK, grades 0-3); test once on DDR test and IDRiD grading test; referral of rule-vs-model disagreement
compared with confidence referral at the same referral rate.

## Amendment 29 (2026-11-05, written before any of these runs): no-head controls at 3 seeds (reviewer issue C3)
Reviewer: the +5.7 to +9.9 MA AUPR gain is measured against the w=0 arm of the PBR model, which already lost ~4.6 points to the
single-seed no-head control. Plan, fixed now: train the no-head control (identical recipe, --pbr_w 0, IDRiD-only 44/10 split,
ADE20K init, 30 epochs, repeat 20, lr 6e-5) at scale 0.27 (seeds 1, 2; seed 0 exists) and 0.40 (seeds 0, 1, 2). Score each 3-seed
control ensemble at w=0 on the IDRiD test set once, and report, per scale, with paired image bootstrap CIs:
(i) rendering effect = PBR ens3 at its validation-chosen w (0.5) minus PBR ens3 at w=0 (as before);
(ii) total head effect = PBR ens3 at w=0.5 minus control ens3 (new). (ii) becomes the abstract number whatever its sign.
No checkpoint, scale or w is selected from these test numbers.

### A29 test result (read 2026-11-05 16:10, once; IDRiD test, MA AUPR, paired image bootstrap 2000)
- Controls (no PBR head, 3 seeds): scale 0.27 47.1, scale 0.40 50.4.
- Head w=0 vs control: 0.27 -5.1 [-7.3, -2.9]; 0.40 -2.9 [-6.1, +0.3].
- Head w=0.5 vs control (net effect): 0.27 +4.8 [+2.8, +6.6]; 0.40 +2.8 [+0.7, +4.7].
