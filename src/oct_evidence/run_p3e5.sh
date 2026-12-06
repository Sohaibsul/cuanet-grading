#!/bin/bash
PY=/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python; R=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_c_red
until grep -q UNZIPDONE /mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/logs/ddr_unzip.log; do sleep 30; done
I=/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/data_ddr_grading/DDR-dataset/DR_grading
CK=/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a/checkpoints/odf; OLV=/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/cache/olives_u8_v2
cd /mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_a_dme && FT_CHANNEL=red $PY ft_channel.py $CK $OLV $R/ft_ddr_red.csv $I/valid $I/test || exit 1
A="/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results /mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/DR_grading /mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c_red/seglist.txt /mnt/cuanet/folder2/CUA-Net_update_2026-10-28/CUA-Net/new_runs/stage_c/results/test_dup_exclude.txt"
cd /mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/code
echo "== green (reproduce v9) =="; $PY oct_fusion.py $A /mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/ft_ddr.csv $R/oct_fusion_green_check.json
echo "== red =="; $PY oct_fusion.py $A $R/ft_ddr_red.csv $R/oct_fusion_red.json
echo "== validation CV log-loss =="; $PY /mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c_red/val_nll.py $A /mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/ft_ddr.csv $R/ft_ddr_red.csv
echo P3E5_DONE
