"""A31 item 1: does OCT-derived learning help grading? M1 vs M1+OCT, M2 vs M2+OCT (8 FundusThick features), fit on DDR validation, test once."""
import sys, json, numpy as np, pandas as pd
FT, OUT = sys.argv[5], sys.argv[6]; sys.argv = sys.argv[:5]
import stagec_extra as X
from sklearn.metrics import cohen_kappa_score as K
ft = pd.read_csv(FT).set_index('filename'); ex = X.excluded(); rng = np.random.default_rng(0)
def get(split, excl):
    y, E, cols, L, names = X.data(split, excl); return y, E, L, ft.loc[names].values
yv, Ev, Lv, Ov = get('valid', ex); res = {}
mu = lambda a: (a.mean(0), a.std(0) + 1e-9)
(me, se), (mo, so) = mu(Ev), mu(Ov)
for tag, excl in (('lf', ex), ('official', set())):
    yt, Et, Lt, Ot = get('test', excl); P = {}
    for nm, xv, xt in (('M1', None, None), ('M1+OCT', (Ov - mo) / so, (Ot - mo) / so), ('M2', (Ev - me) / se, (Et - me) / se),
                       ('M2+OCT', np.hstack([(Ev - me) / se, (Ov - mo) / so]), np.hstack([(Et - me) / se, (Ot - mo) / so]))):
        if xv is None: m = X.fit(Lv, np.zeros((len(yv), 1)), yv, 0.0, True, False); P[nm] = X.predict(m, Lt, np.zeros((len(yt), 1)), True, False)
        else: lam = X.cv_lambda(Lv, xv, yv, True, True); m = X.fit(Lv, xv, yv, lam, True, True); P[nm] = X.predict(m, Lt, xt, True, True)
    met = lambda y, p: np.array([K(y, p, weights='quadratic'), (p[y == 1] == 1).mean(), (p[y == 2] == 2).mean(), ((p >= 2) & (y >= 2)).sum() / (y >= 2).sum(), (p == y).mean()])
    r = {k: met(yt, v.argmax(1)).round(4).tolist() for k, v in P.items()}
    for a, b in (('M1+OCT', 'M1'), ('M2+OCT', 'M2')):
        pa, pb = P[a].argmax(1), P[b].argmax(1); d = []
        for _ in range(2000):
            i = rng.integers(0, len(yt), len(yt)); d.append(met(yt[i], pa[i]) - met(yt[i], pb[i]))
        r[f'{a} - {b}'] = dict(d=(met(yt, pa) - met(yt, pb)).round(4).tolist(), lo=np.percentile(d, 2.5, 0).round(4).tolist(), hi=np.percentile(d, 97.5, 0).round(4).tolist())
    res[tag] = r
json.dump(res, open(OUT, 'w'), indent=1)
for t, r in res.items():
    print(t, '[QWK, mild, moderate, referable sens, acc]')
    for k, v in r.items(): print(' ', k, v)
