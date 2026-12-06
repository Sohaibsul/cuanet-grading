# Files in `src/negative_results/`

| File | What it does (from its header) |
|---|---|
| `eval_lga.py` | Evaluate the LGA grading network against its base (cnnv7_cnxs768, same recipe without the lesion-attention module) on DDR test: official gradable test (grade < 5, 3759 images) and the leakage-free subset (3630: without the DDR lesion-segmentation images the Stage B model was trained on and the duplicates, fusion_v6.excluded()). Argmax decision (as the base row 0.905), hflip TTA probs. Metrics: QWK |
| `train_lga.py` | Stage C novelty (2026-10-22): Lesion-Guided Attention (LGA) grading network = Stage B -> Stage C link INSIDE the grading model. |
