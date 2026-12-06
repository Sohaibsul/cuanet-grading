"""T-E1 image choice (pre-registered): one DDR leakage-free test image per true grade 0..4, numpy default_rng(0), names as P3-E8 ddr_lf."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
tl = F6.labels('test'); evt = load_ev('v8ens6', 'test'); zt = np.load(f'{R7}/gradeprobs_cnnv10_ens2/test.npz'); gpt = set(zt['names'])
names = sorted(n for n, g in tl.items() if g < 5 and n not in F6.excluded() and n in evt.index and n in gpt)
rng = np.random.default_rng(0); pick = {}
for g in range(5):
    c = [n for n in names if tl[n] == g]; pick[g] = str(rng.choice(c))
idx = {n: i for i, n in enumerate(names)}
json.dump({'names_n': len(names), 'pick': pick, 'index': {g: idx[n] for g, n in pick.items()}}, open('te1_pick.json', 'w'), indent=1); print(pick, len(names))
