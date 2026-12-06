"""P3-E0c selection: M1 QWK on all 413 IDRiD TRAIN images (train 104-413 from first run + 001-103 from trfix)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
from sklearn.metrics import cohen_kappa_score, roc_auc_score
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
d = pd.read_csv(f'{G}/2. Groundtruths/a. IDRiD_Disease Grading_Training Labels.csv'); lab = {str(n).strip(): int(g) for n, g in zip(d.iloc[:, 0], d.iloc[:, 1]) if pd.notna(g)}
vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
Xv = evv.loc[vn].values; Xv = (Xv - Xv.mean(0)) / (Xv.std(0) + 1e-9); Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False)
rng = np.random.default_rng(0); res = {}
for how in ('none', 'lonly', 'rgb', 'graham'):
    a = np.load(f'{N}/results/stage_c/idrid_all_{how}_probs.npz'); b = np.load(f'{N}/results/stage_c/idrid_trfix_{how}_probs.npz')
    Pi = {n: p for n, p in zip(a['names'], a['probs']) if int(n[6:9]) > 103}; Pi.update(zip(b['names'], b['probs']))
    names = sorted(n for n in lab if n in Pi); y = np.array([lab[n] for n in names]); Pt = np.stack([Pi[n] for n in names])
    Lt = np.log(Pt[:, :5] / Pt[:, :5].sum(1, keepdims=True) + 1e-8); P = F6.predict(m1, Lt, np.zeros((len(y), Xv.shape[1])), True, False); p = P.argmax(1)
    res[how] = (y, p); yr = y >= 2
    print(f'{how:7s} n={len(y)} M1 QWK {cohen_kappa_score(y, p, weights="quadratic"):.3f} acc {100*(p==y).mean():.1f} AUROC(ref) {roc_auc_score(yr, P[:, 2:].sum(1)):.3f} pred {np.bincount(p, minlength=5)}')
print('true', np.bincount(y, minlength=5))
