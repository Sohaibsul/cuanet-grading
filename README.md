# Evidence-fused DR grading: image, lesion and OCT-derived evidence from one colour fundus photograph (Paper 3 / Stage C of CUA-Net, with the end-to-end pipeline)

> Private research repository of the MS thesis *CUA-Net: A Clinically Guided Uncertainty-Aware Network for Multimodal DR Segmentation*
> (Sohaib Sulman, FAST-NUCES Islamabad; supervisor Dr. Akhtar Jamil, co-supervisor Mr. Atif Saeed). Part of three repositories:
> `fundusthick` (Paper 1, Stage A), `posh-net` (Paper 2, Stage B), `cuanet-grading` (Paper 3, Stage C and the end-to-end pipeline).

## What this repository is
A DR grader that adds **explicit evidence**, computed from the same colour photograph, to an image-level classifier:
a ConvNeXt-S image branch gives grade probabilities; a **frozen lesion module** (6 SegFormer-based networks with the point-based MA
head + a vessel network) gives **44 lesion features**; **FundusThick** (Paper 1) applied to the red channel gives **8 OCT-derived
features**. A multinomial logistic fusion (<= 266 parameters, fitted on DDR validation only) combines them, and the 20 % least
confident images are referred. It is Stage C of the CUA-Net thesis and Paper 3, and this repository also holds the
**end-to-end single-image pipeline** of the thesis.

Main results (DDR, 3,630 leakage-free test images): lesion evidence raises mild-DR sensitivity from 58.3 % to 73.0 % at unchanged QWK;
the full model (M2+OCT) reaches QWK 0.897 on the official DDR test set (best published on the same images: 0.861); referring 20 %
raises QWK on the rest to 0.951. External zero-shot: Messidor-2 and IDRiD (domain shift remains the main limitation).

## Repository layout
| Folder | Content |
|---|---|
| `src/image_branch/` | retina crop and cache (`cache_retina.py`), ConvNeXt-S training (`train_cnn_v8.py`) |
| `src/lesion_evidence/` | 44 lesion features (`evidence_v8.py`: size, count, ETDRS 4-2-1 quadrants, uncertainty, vessel relation); `lesion_module/` = the frozen networks' code |
| `src/oct_evidence/` | FundusThick on the red channel of colour photographs (`ft_channel.py`, `FT_CHANNEL=red`) -> 8 features |
| `src/fusion/` | evidence fusion (`fusion_v6.py`: fit / cross-validated L2 / predict), selective grading |
| `src/experiments/` | `p3e8_final_tables.py` (all paper tables), external tests (`p3e6_messidor2.py`, `p3e7_m2oct_external.py`), domain-shift corrections |
| `src/analysis/` | calibration (`te2_calibration.py`: reliability diagram, ECE), seeds, robustness |
| `src/negative_results/` | lesion-guided attention grader (tested, not adopted) |
| `pipeline/` | **`cuanet_pipeline_v10.py`: one colour fundus image in -> lesion maps with boxes, thickness map, grade, referral**; figure scripts |
| `tools/figures/` | Figure and table scripts of the paper (the manuscript is added after publication) |
| `results/` | `P3-E8_final_tables.json` (all numbers of the paper tables), external tests, calibration |
| `docs/` | `protocol_log.md`, `PATHS.md` |

## How to reproduce
1. `pip install -r requirements.txt`; download the datasets below; `python tools/set_paths.py --map OLD=NEW ...` (see `docs/PATHS.md`).
2. **Image branch:** `python src/image_branch/train_cnn_v8.py --out <run> --img_size 768 --no_fgadr ...` (2 seeds), then grade probabilities for valid / test.
3. **Lesion evidence:** `python src/lesion_evidence/evidence_v8.py v8ens6 0.25 <split> <6 lesion checkpoints>` -> `evidence_v8ens6_<split>.csv`.
4. **OCT evidence:** `FT_CHANNEL=red python src/oct_evidence/ft_channel.py <fundusthick_base folds> <olives ref> out.csv <image dirs>`.
5. **Fusion and tables:** `python src/experiments/p3e8_final_tables.py` (fits M1 / M2 / M2+OCT on DDR validation and writes every table).
6. **Single image:** `python pipeline/cuanet_pipeline_v10.py image.jpg out_prefix [--fov]` (about 45 s on one GPU; `--fov` for non-DDR cameras).
   It needs the weights below (image branch, lesion module, fusion) and the FundusThick-Base weights of the `fundusthick` repository.

## Datasets (public; download from the official sources described in these papers)
- DDR (Li et al., Inf. Sci. 2019, doi:10.1016/j.ins.2019.06.011): lesion segmentation (757 images) and DR grading
- Messidor-2 (Decenciere et al., Image Anal. Stereol. 2014, doi:10.5566/ias.1155) with the adjudicated grades of Krause et al. (Ophthalmology 2018, doi:10.1016/j.ophtha.2018.01.034)
- IDRiD (Porwal et al., Data 2018, doi:10.3390/data3030025): A. Segmentation (81 images) and B. Disease Grading

## Data splits

The DDR grading test sets are in `splits/`:

- `ddr_test_leakfree.txt`: the 3,630 leakage-free test images used for all internal results.
- `ddr_test_duplicates.txt`: the 3 official test images that duplicate training or validation images.

The leakage-free set is the 3,759 gradable official test images minus the images of the DDR lesion-segmentation train and valid folders (126 test images were used to train or select the lesion module) and minus the 3 duplicates. Fusion fitting on DDR validation excludes the same images. Messidor-2 and IDRiD grading use all gradable images of their official test sets.

## Trained weights
All final weights (and the weights of the reproduced methods) are in the private Hugging Face model repository
**[sohaibsulman/cuanet-grading](https://huggingface.co/sohaibsulman/cuanet-grading)**. The full list with one line per file is in [`WEIGHTS.md`](WEIGHTS.md).

## Protocol
Every experiment was registered in `docs/protocol_log.md` (dated entry: data, model, metric and decision rule) **before** its test
result was read; choices were made on validation data only, test sets were scored once, and results are reported whatever their sign.
Paired bootstrap (2,000 resamples, seed 0); a 95 % interval that excludes zero is called significant.

## Notes
- Research code: each script is one experiment and records its purpose, inputs and outputs in its header (see `FILES.md` in each folder).
- Absolute paths: see `docs/PATHS.md` and `tools/set_paths.py`.
- Status: private until the paper is published; all rights reserved.

## Contact
Sohaib Sulman, Department of Data Science and Artificial Intelligence, National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan. Email: i248068@isb.nu.edu.pk
