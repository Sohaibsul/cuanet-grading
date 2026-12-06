# Files in `pipeline/`

| File | What it does (from its header) |
|---|---|
| `cuanet_pipeline_v10.py` | CUA-Net end-to-end on ONE colour fundus image (thesis demo, T-E1, protocol_log 2026-12-06). Same structure as the v9 pipeline (cuanet_pipeline_v9_orig.py) but with the FINAL Paper 3 components: 1 image branch : cnnv10_ens2 (2 ConvNeXt-S, 768 px retina crop, hflip TTA); class 5 = ungradable (threshold 0.117, as v9) 2 lesion module : v8ens6 (3 PBR + 3 VA-PBR, MA blend w 0.25) + vessel network -> MA/ |
| `select_te1.py` | T-E1 image choice (pre-registered): one DDR leakage-free test image per true grade 0..4, numpy default_rng(0), names as P3-E8 ddr_lf. |
