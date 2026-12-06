"""Fill the DDR grading table (1 Dec 2026): same fits as v9 oct_fusion.py with the red FundusThick features (P3-E5), extra metrics only:
macro-F1 (5 grades) and 95% bootstrap CIs (2000, seed 0) of accuracy and QWK for M1, M2, M2+OCT on the official and leakage-free test.
Sanity: official M1 / M2 must reproduce the published table (acc 87.2 / 86.5, QWK 0.891 / 0.893, macro-F1 72.3 / 73.2)."""
import sys, json, numpy as np, pandas as pd
FT, OUT = sys.argv[5], sys.argv[6]; sys.argv = sys.argv[:5]
sys.path.insert(0, "/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/code"); import stagec_extra as X
from sklearn.metrics import cohen_kappa_score as K, f1_score
ft = pd.read_csv(FT).set_index('filename'); ex = X.excluded()
def get(split, excl):
    y, E, cols, L, names = X.data(split, excl); return y, E, L, ft.loc[names].values
yv, Ev, Lv, Ov = get('valid', ex); res = {}
mu = lambda a: (a.mean(0), a.std(0) + 1e-9)
(me, se), (mo, so) = mu(Ev), mu(Ov)
for tag, excl in (('lf', ex), ('official', set())):
    yt, Et, Lt, Ot = get('test', excl); P = {}
    for nm, xv, xt in (('M1', None, None), ('M2', (Ev - me) / se, (Et - me) / se),
                       ('M2+OCT', np.hstack([(Ev - me) / se, (Ov - mo) / so]), np.hstack([(Et - me) / se, (Ot - mo) / so]))):
        if xv is None: m = X.fit(Lv, np.zeros((len(yv), 1)), yv, 0.0, True, False); P[nm] = X.predict(m, Lt, np.zeros((len(yt), 1)), True, False)
        else: lam = X.cv_lambda(Lv, xv, yv, True, True); m = X.fit(Lv, xv, yv, lam, True, True); P[nm] = X.predict(m, Lt, xt, True, True)
    r = {}
    for nm, v in P.items():
        p = v.argmax(1); rng = np.random.default_rng(0); A, Q = [], []
        for _ in range(2000):
            i = rng.integers(0, len(yt), len(yt)); A.append((p[i] == yt[i]).mean()); Q.append(K(yt[i], p[i], weights='quadratic'))
        r[nm] = dict(n=int(len(yt)), acc=float((p == yt).mean()), acc_ci=np.percentile(A, [2.5, 97.5]).tolist(),
                     qwk=float(K(yt, p, weights='quadratic')), qwk_ci=np.percentile(Q, [2.5, 97.5]).tolist(),
                     macro_f1=float(f1_score(yt, p, average='macro', labels=[0, 1, 2, 3, 4])), mild_sens=float((p[yt == 1] == 1).mean()))
        print(tag, nm, {k: (np.round(v_, 4).tolist() if not isinstance(v_, int) else v_) for k, v_ in r[nm].items()}, flush=True)
    res[tag] = r
json.dump(res, open(OUT, 'w'), indent=1)
