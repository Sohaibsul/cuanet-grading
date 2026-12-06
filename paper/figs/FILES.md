# Files in `paper/figs/`

| File | What it does (from its header) |
|---|---|
| `make_arch2.py` | Paper architecture figures, v2 design (2026-10-28): card layout, pseudo-3D network blocks, real best-case examples with colour lesion overlays (assets2.npz from make_assets2.py). Writes fig_paper1_arch.{pdf,png} and fig_paper2_arch.{pdf,png} (300 dpi). |
| `make_p3_arch.py` | Paper 3 system figure v2 (2026-12-01): clean three-lane layout. Frozen modules from Paper 1 (FundusThick) and Paper 2 (lesion segmentation) feed an evidence-fusion grader (this work). Real example: DDR test image (grade 2); image-branch probabilities (cnnv10_ens2), lesion evidence (v8ens6, 44 features), FundusThick red-channel thickness map (5 folds; disc mean = ft_ddr_red.csv ft_cst). Writes fig_ |
| `make_p3_arch_v1.py` | Paper 3 system figure (2026-12-01), same visual language as Paper 2 (make_arch2 helpers). Real example: DDR test image (grade 2), image-branch probabilities (cnnv10_ens2), Stage B lesion evidence (v8ens6, 44 features) and FundusThick red-channel thickness map (odf_ebrx 5 folds; its disc mean reproduces ft_ddr_red.csv ft_cst exactly). Writes fig_p3_arch.{pdf,png}. |
| `make_p3_results.py` | Paper 3 result figures (P3-E8 / P3-E8b). Writes fig_p3_bars.pdf, fig_p3_forest.pdf, fig_p3_cm_cov.pdf (+ png). |
