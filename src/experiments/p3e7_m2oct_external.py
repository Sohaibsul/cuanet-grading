"""P3-E7 (protocol_log 2026-12-01): M2+OCT on Messidor-2 and IDRiD grading, fitted once on DDR validation, applied unchanged."""
import os, re, sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
from sklearn.metrics import cohen_kappa_score, roc_auc_score
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'; OUT = f'{N}/results/stage_c'
stem = lambda s: os.path.splitext(str(s))[0].lower()
def logev(ev):
    for c in ev.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
    return ev
def ftmap(path): d = pd.read_csv(path); d.index = d.filename.map(stem); return d.drop(columns='filename')
# ---- DDR validation fit
vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
ftd = ftmap(f'{N}/results/stage_c_red/ft_ddr_red.csv')
vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
assert all(stem(n) in ftd.index for n in vn)
Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd
Ov = ftd.loc[[stem(n) for n in vn]].values; mo, so = Ov.mean(0), Ov.std(0) + 1e-9; Ov = (Ov - mo) / so
Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False)
m2 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, True), True, True)
XOv = np.hstack([Xv, Ov]); m3 = F6.fit(Lv, XOv, yv, F6.cv_lambda(Lv, XOv, yv, True, True), True, True)
def mets(P, y, ii):
    p = P[ii].argmax(1); yy = y[ii]; yr, pr = yy >= 2, p >= 2; g1 = yy == 1
    return dict(qwk=cohen_kappa_score(yy, p, weights='quadratic'), acc=(p == yy).mean(), mild_sens=(p[g1] == 1).mean() if g1.any() else np.nan,
                ref_sens=(pr & yr).sum() / yr.sum(), ref_spec=(~pr & ~yr).sum() / (~yr).sum(), ref_auroc=roc_auc_score(yr, P[ii][:, 2:].sum(1)))
def run(name, names, y, Pi, ev, ft):
    Xt = (ev.loc[names, list(evv.columns)].values - mu) / sd; Ot = (ft.loc[[stem(n) for n in names]].values - mo) / so
    Pt = np.stack([Pi[n] for n in names]); Lt = np.log(Pt[:, :5] / Pt[:, :5].sum(1, keepdims=True) + 1e-8)
    P = {'M1': F6.predict(m1, Lt, Xt, True, False), 'M2': F6.predict(m2, Lt, Xt, True, True), 'M2+OCT': F6.predict(m3, Lt, np.hstack([Xt, Ot]), True, True)}
    al = np.arange(len(y)); res = {'n': len(y), **{k: mets(v, y, al) for k, v in P.items()}}; rng = np.random.default_rng(0); K = ('qwk', 'acc', 'mild_sens', 'ref_sens', 'ref_spec', 'ref_auroc')
    for b in ('M2', 'M1'):
        D = []
        for _ in range(2000):
            ii = rng.integers(0, len(y), len(y)); a, c = mets(P['M2+OCT'], y, ii), mets(P[b], y, ii); D.append([a[k] - c[k] for k in K])
        D = np.array(D); res[f'M2+OCT-{b}'] = {k: [res['M2+OCT'][k] - res[b][k], float(np.nanpercentile(D[:, j], 2.5)), float(np.nanpercentile(D[:, j], 97.5))] for j, k in enumerate(K)}
    print(name, json.dumps({k: (v if not isinstance(v, dict) else {q: (round(x, 4) if not isinstance(x, list) else [round(t, 4) for t in x]) for q, x in v.items()}) for k, v in res.items()}, default=float)); return res
out = {}
# ---- Messidor-2
d = pd.read_csv('/mnt/cuanet/folder2/disk2/data/messidor2/messidor_data.csv'); d = d[d.adjudicated_gradable == 1].dropna(subset=['adjudicated_dr_grade'])
names = sorted(os.path.splitext(f)[0] for f in d.image_id); lab = dict(zip([os.path.splitext(f)[0] for f in d.image_id], d.adjudicated_dr_grade.astype(int)))
z = np.load(f'{OUT}/gradeprobs_cnnv10_ens2_messidor2.npz'); Pi = dict(zip(z['names'], z['probs'])); ev = logev(pd.read_csv(f'{OUT}/evidence_v8ens6_messidor2.csv').set_index('filename'))
out['messidor2'] = run('messidor2', names, np.array([lab[n] for n in names]), Pi, ev, ftmap(f'{N}/results/stage_a_dme/ft_red_messidor2.csv'))
# ---- IDRiD grading test
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
dl = pd.read_csv(f'{G}/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv'); lab = {str(n).strip(): int(g) for n, g in zip(dl.iloc[:, 0], dl.iloc[:, 1]) if pd.notna(g)}
z = np.load(sys.argv[1] if len(sys.argv) > 1 else f'{R7}/gradeprobs_cnnv10_ens2/idrid_test.npz'); Pi = dict(zip(z['names'], z['probs'])); ev = logev(pd.read_csv(f'{R7}/evidence_v8ens6_idridtest.csv').set_index('filename'))
names = sorted(n for n in lab if n in Pi and n in ev.index)
out['idrid'] = run('idrid', names, np.array([lab[n] for n in names]), Pi, ev, ftmap(f'{N}/results/stage_a_dme/ft_red_test.csv'))
json.dump(out, open(f'{OUT}/P3-E7_m2oct_external.json', 'w'), indent=1, default=float); print('P3E7DONE')
