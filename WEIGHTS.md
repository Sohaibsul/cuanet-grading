# Weights (sohaibsulman/cuanet-grading, private Hugging Face model repository)

https://huggingface.co/sohaibsulman/cuanet-grading

Weights only (optimizer states removed), PyTorch `torch.load(path, map_location="cpu")` -> state dict (`*.pt`), or a folder for the aligned encoder.

Download everything: `huggingface-cli download sohaibsulman/cuanet-grading --local-dir weights/` (log in first; the repository is private).

| File | What it is |
|---|---|
| `image_branch/cnnv9_ddronly768.pt` | ConvNeXt-S image branch (2-seed average) |
| `image_branch/cnnv10_ddronly768_s1.pt` | ConvNeXt-S image branch (2-seed average) |
| `lesion_module/ma_pbr_s0.pt` | frozen lesion module (6 networks) |
| `lesion_module/ma_pbr_s1.pt` | frozen lesion module (6 networks) |
| `lesion_module/ma_pbr_s2.pt` | frozen lesion module (6 networks) |
| `lesion_module/ma_vapbr_s0.pt` | frozen lesion module (6 networks) |
| `lesion_module/ma_vapbr_s1.pt` | frozen lesion module (6 networks) |
| `lesion_module/ma_vapbr_s2.pt` | frozen lesion module (6 networks) |
| `lesion_module/vessel.pt` | vessel network for vessel-aware MA features |
| `fusion/fusion_p3final.pkl` | M2+OCT fusion fitted on DDR validation |
