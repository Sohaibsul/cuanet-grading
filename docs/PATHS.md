# Absolute paths used by the scripts

The research scripts were run on one workstation and keep its absolute paths. Rewrite them with
`python tools/set_paths.py --map OLD=NEW` (one `--map` per root). Roots and how often they occur:

| Path | Occurrences |
|---|---|
| `/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32` | 28 |
| `/mnt/cuanet/folder2/disk2/data` | 20 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty` | 19 |
| `/media/sohaibsuleman/disk2/CUA-Net-v6_2026` | 12 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31` | 10 |
| `/media/sohaibsuleman/disk2/CUA-Net-v7_novelty` | 10 |
| `~/Desktop/CUA-Net` | 6 |
| `/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026` | 3 |
| `~/data_external/idrid` | 1 |
| `/home/sohaib/fedrated/folder1` | 1 |

Roots: `/mnt/cuanet/folder2/disk2` (current data and runs), `/media/sohaibsuleman/disk2` (the same disk under its former mount point, used by the oldest scripts), `~/Desktop/CUA-Net` (raw datasets), `/home/sohaib/fedrated/folder1/dr_fl_lora/venv` (Python environment).
