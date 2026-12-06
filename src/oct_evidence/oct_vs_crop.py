"""Does OCT-derived learning add beyond plain crop statistics? M2+crop vs M2+crop+OCT, paired bootstrap, leakage-free test."""
import sys, json, numpy as np, pandas as pd
A, B, OUT = sys.argv[5:8]; sys.argv = sys.argv[:5]
import stagec_extra as X
from sklearn.metrics import cohen_kappa_score as K
fa, fb = pd.read_csv(A).set_index('filename'), pd.read_csv(B).set_index('filename'); ex = X.excluded(); rng = np.random.default_rng(0)
yv, Ev, _, Lv, nv = X.data('valid', ex); yt, Et, _, Lt, nt = X.data('test', ex)
z = lambda v, t: ((v - v.mean(0)) / (v.std(0) + 1e-9), (t - v.mean(0)) / (v.std(0) + 1e-9))
(ev, et), (cv, ct), (ov, ot) = z(Ev, Et), z(fa.loc[nv].values, fa.loc[nt].values), z(fb.loc[nv].values, fb.loc[nt].values)
P = {}
for nm, xv, xt in (('M2+crop', np.hstack([ev, cv]), np.hstack([et, ct])), ('M2+crop+OCT', np.hstack([ev, cv, ov]), np.hstack([et, ct, ot]))):
    lam = X.cv_lambda(Lv, xv, yv, True, True); P[nm] = X.predict(X.fit(Lv, xv, yv, lam, True, True), Lt, xt, True, True).argmax(1)
met = lambda y, p: np.array([K(y, p, weights='quadratic'), (p[y == 1] == 1).mean(), (p[y == 2] == 2).mean(), ((p >= 2) & (y >= 2)).sum() / (y >= 2).sum(), (p == y).mean()])
d = []
for _ in range(2000):
    i = rng.integers(0, len(yt), len(yt)); d.append(met(yt[i], P['M2+crop+OCT'][i]) - met(yt[i], P['M2+crop'][i]))
r = dict(crop=met(yt, P['M2+crop']).round(4).tolist(), crop_oct=met(yt, P['M2+crop+OCT']).round(4).tolist(), d=(met(yt, P['M2+crop+OCT']) - met(yt, P['M2+crop'])).round(4).tolist(),
         lo=np.percentile(d, 2.5, 0).round(4).tolist(), hi=np.percentile(d, 97.5, 0).round(4).tolist())
json.dump(r, open(OUT, 'w'), indent=1); print(r)
