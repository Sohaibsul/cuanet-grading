# Files in `pipeline/figures/`

| File | What it does (from its header) |
|---|---|
| `make_thesis_arch.py` | Thesis overview architecture (2026-12-06). One figure linking the three papers: Part I FundusThick (Paper 1): OCT-supervised thickness / DME from an IR fundus image. Part II PoSh-Net (Paper 2): point / shape lesion segmentation on colour fundus. Part III evidence-fused DR grading (Paper 3): image branch + lesion evidence (frozen lesion module of the Paper 2 work) + OCT-derived evidence (frozen Fun |
| `make_thesis_pipeline_demo.py` | Thesis figure (T-E1, pre-registered 2026-12-06): the full CUA-Net pipeline on five DDR test images, one per true grade (chosen by numpy default_rng(0) before any output was viewed; all five shown). Per row: input with the reference grade; lesion module output (threshold 0.5) with one labelled box per component; FundusThick thickness map (red channel, central 30 degrees) with CST; grade probabiliti |
| `make_thesis_seg_boxes.py` | Thesis figure (T-E1, pre-registered 2026-12-06): PoSh-Net segmentation of IDRiD test image 59 (three-seed maps, threshold 0.5) with one labelled bounding box per predicted connected component (MA/HE/EX/SE) and dashed boxes for the annotated components. Left: whole image with predicted boxes; right: 2x2 zooms (window with most annotated pixels of each lesion) with predicted and annotated boxes. Sou |
