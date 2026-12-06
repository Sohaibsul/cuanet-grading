# Files in `src/lesion_evidence/lesion_module/`

| File | What it does (from its header) |
|---|---|
| `ma_model.py` | Stage B novelty (2026-10-21): Hessian Blob-Tube Prior (HBT) microaneurysm branch on top of the v6 B3 model (SegFormer-B2 + high-resolution refinement head). |
| `pbr_model.py` | Stage B novelty (2026-10-21, second design, driven by the MA error analysis): Parametric Blob Rendering (PBR) head for microaneurysms, added inside the v6 B3 model (SegFormer-B2 + high-resolution refinement head). |
| `seg_infer_v6.py` | Shared Stage B v6 inference and metrics. tiled_probs: sliding window over a whole (scaled) fundus image, tiles overlapping by `overlap`, Gaussian-weighted blending (v5 used non-overlapping tiles, which leaves seams), optional flip TTA, ImageNet normalisation of [0,1] RGB. Pooled AUPR from 2000-bin score histograms, as in v5 eval_seg.py. |
| `seg_model_v6.py` | Stage B v6 model: SegFormer-B2 (ADE20K) with an optional high-resolution refinement head. |
| `train_vessel.py` | Stage B v8 (2026-10-22): learned retinal-vessel prior (thesis objective 4: anatomical prior from the vessels). A ResNet34 U-Net trained on expert vessel masks: FIVES (600 train images, 2048 px; test 200 = validation / reported Dice) and the Refined IDRiD vessel class (54 IDRiD training images, 1024 px; the IDRiD lesion test images are never used). All images are brought to a common 1024-px field o |
| `va_model.py` | Stage B v8 novelty (2026-10-22): Vessel-Aware PBR (VA-PBR) = B3 + PBR MA head + a learned ANATOMICAL VESSEL PRIOR inside the network (thesis objective 4 / research question 3: "can anatomical priors from the vessels improve the localisation of small lesions?"). |
