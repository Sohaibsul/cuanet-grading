"""P3-E4b: unsupervised label-shift (EM prior) correction for the external IDRiD grading test. Rebuilds M1/M2 exactly as
v7 ext_idrid_c.py (fusion fitted on DDR validation, applied unchanged) from the saved IDRiD image-branch probabilities and evidence."""
import os, re, sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
from sklearn.metrics import cohen_kappa_score, roc_auc_score
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
d = pd.read_csv(f'{G}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv'); lab = {str(n).strip(): int(g) for n, g in zip(d.iloc[:, 0], d.iloc[:, 1]) if pd.notna(g)}
z = np.load(sys.argv[1]); Pi = dict(zip(z['names'], z['probs'])); ev = pd.read_csv(f'{R7}/evidence_v8ens6_idridtest.csv').set_index('filename')
for c in ev.columns:
    if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
names = sorted(n for n in lab if n in Pi and n in ev.index); y = np.array([lab[n] for n in names])
vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd; Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
Xt = (ev.loc[names, list(evv.columns)].values - mu) / sd; Pt = np.stack([Pi[n] for n in names]); Lt = np.log(Pt[:, :5] / Pt[:, :5].sum(1, keepdims=True) + 1e-8)
m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False); P1 = F6.predict(m1, Lt, Xt, True, False)
m2 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, True), True, True); P2 = F6.predict(m2, Lt, Xt, True, True)
for nm, P in (('M1', P1), ('M2', P2)):
    p = P.argmax(1); yr, pr = y >= 2, p >= 2
    print(sys.argv[1].split('/')[-1], nm, 'QWK %.3f acc %.1f ref sens/spec %.1f/%.1f AUROC %.3f' % (cohen_kappa_score(y, p, weights='quadratic'), 100*(p==y).mean(), 100*(pr&yr).sum()/yr.sum(), 100*(~pr&~yr).sum()/(~yr).sum(), roc_auc_score(yr, P[:, 2:].sum(1))), np.bincount(p, minlength=5))
