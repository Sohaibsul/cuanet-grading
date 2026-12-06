# Files in `src/image_branch/`

| File | What it does (from its header) |
|---|---|
| `cache_retina.py` | Retina-cropped, square-padded copies of the DDR grading images (train/valid/test) and the FGADR images used as extra training data. v5 resized the whole photograph to 512x512, which stretches non-square images differently per camera. Here: bounding box of the retina (gray > 15 on a 1/8 thumbnail, 2 % margin), padded with black to a square, resized to 576 (training crops/resizes to 512), JPEG q95.  |
| `train_cnn_v6.py` | Stage C v6 image branch: ConvNeXt-S (ImageNet-22k) DR grading on DDR, trained on the whole train split (+ FGADR images, as the best v5 recipe clsB: sqrt-balanced sampling, strong augmentation for rare grades). Changes against v5 (new_runs/stage_c/train_oof_cnn_v2.py): * retina-cropped, square-padded inputs (cache_retina.py) instead of stretching the whole photograph to 512 x 512 * epoch chosen by  |
| `train_cnn_v8.py` | [v8 copy, 2026-10-22: --no_fgadr trains on DDR only (thesis-proposal datasets); outputs under CUA-Net-v7_novelty/stage_c.] Stage C v6 image branch: ConvNeXt-S (ImageNet-22k) DR grading on DDR, trained on the whole train split (+ FGADR images, as the best v5 recipe clsB: sqrt-balanced sampling, strong augmentation for rare grades). Changes against v5 (new_runs/stage_c/train_oof_cnn_v2.py): * retina |
