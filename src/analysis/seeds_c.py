"""Grading across three image-branch seeds (same evidence v8ens6, same fitting): M1 image only vs M2 image + evidence, LF and official test."""
import sys, json, numpy as np
OUT = sys.argv[5]; sys.argv = sys.argv[:5]
import stagec_extra as X
ex = X.excluded(); res = {}
def std(a, *b):
    mu, sd = a.mean(0), a.std(0) + 1e-9; return [(a - mu) / sd] + [(x - mu) / sd for x in b]
for tag in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1', 'cnnv10_ddronly768_s2', 'cnnv10_ens2'):
    yv, Xv, _, Lv, _ = X.data('valid', ex, img=tag); yt, Xt, _, Lt, _ = X.data('test', ex, img=tag); yo, Xo, _, Lo, _ = X.data('test', set(), img=tag)
    Xv, Xt, Xo = std(Xv, Xt, Xo); m1 = X.fit(Lv, Xv[:, :1], yv, 0.0, True, False); lam = X.cv_lambda(Lv, Xv, yv, True, True); m2 = X.fit(Lv, Xv, yv, lam, True, True)
    r = {}
    for nm, y, L_, X_ in (('lf', yt, Lt, Xt), ('official', yo, Lo, Xo)):
        for mk, m, ux in (('M1', m1, False), ('M2', m2, True)):
            P = X.predict(m, L_, X_ if ux else X_[:, :1], True, ux); p = P.argmax(1); s = X.summary(y, P)
            r[f'{nm}_{mk}'] = dict(qwk=float(s['qwk']), acc=float(s['acc']), mf1=float(s['mf1']), mild=float((p[y == 1] == 1).mean()), mod=float((p[y == 2] == 2).mean()), ref_sens=float(s['ref_sens']))
    res[tag] = r; print(tag, {k: round(v['qwk'], 3) for k, v in r.items()}, flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
