"""P3-E8b: per-image fused probabilities (descriptive). Copy of the P3-E8 fit; P3-E8 (protocol_log 2026-12-05): Paper 3 final tables. M1 / M2 / M2+OCT exactly as P3-E7 (fitted once on DDR validation), applied to
DDR test (leakage-free + official), Messidor-2 and IDRiD. Full coverage + selective grading (20 % least confident referred, cut per set
and model), paired image bootstrap 2000 seed 0 (selection redone inside every resample)."""
import os, re, sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
from sklearn.metrics import cohen_kappa_score, roc_auc_score, f1_score
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'; OUT = f'{N}/results/stage_c'
stem = lambda s: os.path.splitext(str(s))[0].lower()
def logev(ev):
    for c in ev.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
    return ev
def ftmap(path): d = pd.read_csv(path); d.index = d.filename.map(stem); return d.drop(columns='filename')

# ---- DDR validation fit (identical to P3-E7)
vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
ftd = ftmap(f'{N}/results/stage_c_red/ft_ddr_red.csv')
vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd
Ov = ftd.loc[[stem(n) for n in vn]].values; mo, so = Ov.mean(0), Ov.std(0) + 1e-9; Ov = (Ov - mo) / so
Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False)
m2 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, True), True, True)
XOv = np.hstack([Xv, Ov]); m3 = F6.fit(Lv, XOv, yv, F6.cv_lambda(Lv, XOv, yv, True, True), True, True)
PAIRS = {'M2-M1': ('M2', 'M1'), 'M2+OCT-M2': ('M2+OCT', 'M2'), 'M2+OCT-M1': ('M2+OCT', 'M1')}

def preds(names, Pi, ev, ft):
    Xt = (ev.loc[names, list(evv.columns)].values - mu) / sd; Ot = (ft.loc[[stem(n) for n in names]].values - mo) / so
    Pt = np.stack([Pi[n] for n in names]); Lt = np.log(Pt[:, :5] / Pt[:, :5].sum(1, keepdims=True) + 1e-8)
    return {'M1': F6.predict(m1, Lt, Xt, True, False), 'M2': F6.predict(m2, Lt, Xt, True, True), 'M2+OCT': F6.predict(m3, Lt, np.hstack([Xt, Ot]), True, True)}
S = {}
tl = F6.labels('test'); evt = load_ev('v8ens6', 'test'); zt = np.load(f'{R7}/gradeprobs_cnnv10_ens2/test.npz'); gpt = dict(zip(zt['names'], zt['probs']))
names = sorted(n for n, g in tl.items() if g < 5 and n not in F6.excluded() and n in evt.index and n in gpt); S['ddr_lf'] = (np.array([tl[n] for n in names]), preds(names, gpt, evt, ftd))
d = pd.read_csv('/mnt/cuanet/folder2/disk2/data/messidor2/messidor_data.csv'); d = d[d.adjudicated_gradable == 1].dropna(subset=['adjudicated_dr_grade'])
names = sorted(os.path.splitext(f)[0] for f in d.image_id); lab = dict(zip([os.path.splitext(f)[0] for f in d.image_id], d.adjudicated_dr_grade.astype(int)))
z = np.load(f'{OUT}/gradeprobs_cnnv10_ens2_messidor2.npz'); Pi = dict(zip(z['names'], z['probs'])); ev = logev(pd.read_csv(f'{OUT}/evidence_v8ens6_messidor2.csv').set_index('filename'))
S['messidor2'] = (np.array([lab[n] for n in names]), preds(names, Pi, ev, ftmap(f'{N}/results/stage_a_dme/ft_red_messidor2.csv')))
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
dl = pd.read_csv(f'{G}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv'); lab = {str(n).strip(): int(g) for n, g in zip(dl.iloc[:, 0], dl.iloc[:, 1]) if pd.notna(g)}
z = np.load(f'{R7}/gradeprobs_cnnv10_ens2/idrid_test.npz'); Pi = dict(zip(z['names'], z['probs'])); ev = logev(pd.read_csv(f'{R7}/evidence_v8ens6_idridtest.csv').set_index('filename'))
names = sorted(n for n in lab if n in Pi and n in ev.index); S['idrid'] = (np.array([lab[n] for n in names]), preds(names, Pi, ev, ftmap(f'{N}/results/stage_a_dme/ft_red_test.csv')))
out = {}
for k, (y, P) in S.items():
    out[f'{k}_y'] = y
    for m, p in P.items(): out[f'{k}_{m}'] = p
    print(k, len(y), {m: round(cohen_kappa_score(y, p.argmax(1), weights='quadratic'), 4) for m, p in P.items()})
np.savez(f'{OUT}/P3-E8b_preds.npz', **out); print('P3E8BDONE')
