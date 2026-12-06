"""Reviewer analyses for Paper 2 Stage C (05 Nov 2026). Reuses stagec_extra.py fitting (fusion_v6 recipe). Read-only on the project.
C1  PBR vs baseline evidence (single models b3s0 / pbrs0, same 28 features) with the headline image branch, leakage-free test.
C4  M1 with a grade-1 logit offset tuned on validation to M2's validation mild sensitivity; mild / referable PR and ROC.
C5  referable images predicted grade 0; high-sensitivity referable operating point fixed on validation; system-level referral numbers.
C6  paired CI of AURC and QWK (M2 - M1).
Abl clean evidence ablation: MA group includes the MA-on/off-vessel features, vessel group = vessel_frac only.
LF  headline numbers on the leakage-free test set; overlap of fusion validation with Stage B training images."""
import sys, json, re
import numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:5] + ['/dev/null']
import stagec_extra as X
from sklearn.metrics import cohen_kappa_score, roc_auc_score, average_precision_score

R7, DDRL, SEGLIST, DUP = sys.argv[1:5]
rng = np.random.default_rng(0)


def fitpred(Lv, Xv, yv, Lt, Xt, use_x=True):
    if use_x and Xv.shape[1]:
        lam = X.cv_lambda(Lv, Xv, yv, True, True); m = X.fit(Lv, Xv, yv, lam, True, True)
        return X.predict(m, Lv, Xv, True, True), X.predict(m, Lt, Xt, True, True), m
    m = X.fit(Lv, Xv[:, :1], yv, 0.0, True, False)
    return X.predict(m, Lv, Xv[:, :1], True, False), X.predict(m, Lt, Xt[:, :1], True, False), m


def met(y, P, p=None):
    p = P.argmax(1) if p is None else p
    yr, pr = y >= 2, p >= 2
    return dict(qwk=cohen_kappa_score(y, p, weights='quadratic'), acc=(p == y).mean(), mild=(p[y == 1] == 1).mean(),
                mod=(p[y == 2] == 2).mean(), rs=(pr & yr).sum() / yr.sum(), rsp=(~pr & ~yr).sum() / (~yr).sum())


def boot(y, fa, fb, B=2000):
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); d.append(fa(i) - fb(i))
    return float(fa(np.arange(len(y))) - fb(np.arange(len(y)))), np.percentile(d, [2.5, 97.5]).round(4).tolist()


def aurc(y, P, i):
    yy, PP = y[i], P[i]; p = PP.argmax(1); o = np.argsort(-PP.max(1)); err = np.cumsum(p[o] != yy[o]) / np.arange(1, len(yy) + 1)
    return float(np.trapezoid(err, np.arange(1, len(yy) + 1) / len(yy)))


def std(Xv, *Xs):
    mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; return [(Xv - mu) / sd] + [(x - mu) / sd for x in Xs]


out = {}
ex = X.excluded()
yv, Xv, cols, Lv, nv = X.data('valid', ex); yt, Xt, _, Lt, nt = X.data('test', ex); yo, Xo, _, Lo, no = X.data('test', set())
yv_all, *_ = X.data('valid', set())
out['valid_n_used'] = len(yv); out['valid_n_all'] = len(yv_all); out['valid_overlap_removed'] = len(yv_all) - len(yv)
Xv, Xt, Xo = std(Xv, Xt, Xo)
Pv2, Po2, m2 = fitpred(Lv, Xv, yv, Lo, Xo); _, Pt2, _ = fitpred(Lv, Xv, yv, Lt, Xt)
Pv1, Po1, m1 = fitpred(Lv, Xv, yv, Lo, Xo, False); _, Pt1, _ = fitpred(Lv, Xv, yv, Lt, Xt, False)

# LF + official headline, QWK and AURC paired CI
for tag, y, P1, P2 in (('official', yo, Po1, Po2), ('lf', yt, Pt1, Pt2)):
    p1, p2 = P1.argmax(1), P2.argmax(1)
    out[tag] = dict(M1=met(y, P1), M2=met(y, P2),
                    dqwk=boot(y, lambda i: cohen_kappa_score(y[i], p2[i], weights='quadratic'), lambda i: cohen_kappa_score(y[i], p1[i], weights='quadratic')),
                    daurc=boot(y, lambda i: aurc(y, P2, i), lambda i: aurc(y, P1, i)),
                    aurc=(aurc(y, P1, np.arange(len(y))), aurc(y, P2, np.arange(len(y)))),
                    mild_auc=(roc_auc_score(y == 1, P1[:, 1]), roc_auc_score(y == 1, P2[:, 1])),
                    mild_ap=(average_precision_score(y == 1, P1[:, 1]), average_precision_score(y == 1, P2[:, 1])),
                    ref_auc=(roc_auc_score(y >= 2, P1[:, 2:].sum(1)), roc_auc_score(y >= 2, P2[:, 2:].sum(1))),
                    dmild_ap=boot(y, lambda i: average_precision_score(y[i] == 1, P2[i, 1]), lambda i: average_precision_score(y[i] == 1, P1[i, 1])))

# C4: M1 with grade-1 offset matched to M2 validation mild sensitivity
target = met(yv, Pv2)['mild']; best = None
for d in np.linspace(0, 4, 401):
    q = np.log(Pv1 + 1e-12); q[:, 1] += d; s = met(yv, None, q.argmax(1))['mild']
    if s >= target: best = d; break
out['c4_offset'] = best; out['c4_val_mild_target'] = target
for tag, y, P1, P2 in (('official', yo, Po1, Po2), ('lf', yt, Pt1, Pt2)):
    q = np.log(P1 + 1e-12); q[:, 1] += best; p1s = q.argmax(1); p2 = P2.argmax(1)
    out['c4_' + tag] = dict(M1shift=met(y, None, p1s), M2=met(y, P2),
                            dmild=boot(y, lambda i: (p2[i][y[i] == 1] == 1).mean(), lambda i: (p1s[i][y[i] == 1] == 1).mean()),
                            dref=boot(y, lambda i: ((p2[i] >= 2) & (y[i] >= 2)).sum() / (y[i] >= 2).sum(), lambda i: ((p1s[i] >= 2) & (y[i] >= 2)).sum() / (y[i] >= 2).sum()),
                            dqwk=boot(y, lambda i: cohen_kappa_score(y[i], p2[i], weights='quadratic'), lambda i: cohen_kappa_score(y[i], p1s[i], weights='quadratic')))

# C5: referable predicted 0, referred share; high-sensitivity operating point; system-level
for k, P in (('M1', Po1), ('M2', Po2)):
    p = P.argmax(1); bad = (yo >= 2) & (p == 0); conf = P.max(1); thr80 = np.sort(conf)[int(round(0.2 * len(yo)))]
    out['c5_' + k] = dict(ref_to0=int(bad.sum()), n_ref=int((yo >= 2).sum()), g0_to_ref=int(((yo == 0) & (p >= 2)).sum()), n0=int((yo == 0).sum()),
                         mod_to0=int(((yo == 2) & (p == 0)).sum()), mod_to1=int(((yo == 2) & (p == 1)).sum()),
                         ref_to0_referred80=int((bad & (conf < thr80)).sum()), ref_to0_medconf=float(np.median(conf[bad])) if bad.any() else None)
    Pv = Pv2 if k == 'M2' else Pv1; sv = Pv[:, 2:].sum(1); ts = np.sort(sv[yv >= 2]); t90 = ts[int(np.floor(0.10 * len(ts)))]   # >=90% val sens
    so = P[:, 2:].sum(1); pr = so >= t90
    out['c5_' + k]['hs_thr'] = float(t90); out['c5_' + k]['hs_test_sens_spec'] = [float((pr & (yo >= 2)).sum() / (yo >= 2).sum()), float((~pr & (yo < 2)).sum() / (yo < 2).sum())]
    # system at 80% coverage: referred images assumed graded correctly
    kept = conf >= thr80; prk = p >= 2
    tp = (kept & prk & (yo >= 2)).sum() + (~kept & (yo >= 2)).sum(); tn = (kept & ~prk & (yo < 2)).sum() + (~kept & (yo < 2)).sum()
    out['c5_' + k]['system80_sens_spec'] = [float(tp / (yo >= 2).sum()), float(tn / (yo < 2).sum())]

# C1: baseline vs PBR evidence (single models, 28 features), headline image branch
def ev(tag):
    yv_, Xv_, c_, Lv_, _ = X.data('valid', ex, ev=tag); yt_, Xt_, _, Lt_, _ = X.data('test', ex, ev=tag); return yv_, Xv_, c_, Lv_, yt_, Xt_, Lt_
A = ev('b3s0'); Bm = ev('pbrs0')
assert A[2] == Bm[2] and (A[0] == Bm[0]).all() and (A[4] == Bm[4]).all()
res = {}
for nm, E in (('b3', A), ('pbr', Bm)):
    xv, xt = std(E[1], E[5]); _, Pt, _ = fitpred(E[3], xv, E[0], E[6], xt); res[nm] = Pt
y = A[4]; pa, pb = res['b3'].argmax(1), res['pbr'].argmax(1)
out['c1'] = dict(n_val=len(A[0]), n_test=len(y), nfeat=len(A[2]), b3=met(y, res['b3']), pbr=met(y, res['pbr']),
                 dqwk=boot(y, lambda i: cohen_kappa_score(y[i], pb[i], weights='quadratic'), lambda i: cohen_kappa_score(y[i], pa[i], weights='quadratic')),
                 dmild=boot(y, lambda i: (pb[i][y[i] == 1] == 1).mean(), lambda i: (pa[i][y[i] == 1] == 1).mean()),
                 dref=boot(y, lambda i: ((pb[i] >= 2) & (y[i] >= 2)).sum() / (y[i] >= 2).sum(), lambda i: ((pa[i] >= 2) & (y[i] >= 2)).sum() / (y[i] >= 2).sum()))

# clean ablation (LF test)
G = {'MA': r'^MA_(?!u_|ncomp_conf)', 'HE': r'^HE_(?!u_|ncomp_conf)', 'EX': r'^EX_(?!u_|ncomp_conf)', 'SE': r'^SE_(?!u_|ncomp_conf)',
     'uncertainty': r'_u_|_conf', 'vessel': r'^vessel_frac$'}
gi = {g: [i for i, c in enumerate(cols) if re.search(r, c)] for g, r in G.items()}
assert sum(len(v) for v in gi.values()) == len(cols), {g: len(v) for g, v in gi.items()}
p2 = Pt2.argmax(1); abl = {'groups': {g: len(v) for g, v in gi.items()}}
def row(idx):
    if not idx: P = Pt1
    else: _, P, _ = fitpred(Lv, Xv[:, idx], yv, Lt, Xt[:, idx])
    p = P.argmax(1); r = met(yt, P)
    r['d_mild_vs_M2'] = boot(yt, lambda i: (p[i][yt[i] == 1] == 1).mean(), lambda i: (p2[i][yt[i] == 1] == 1).mean())
    r['d_mild_vs_M1'] = boot(yt, lambda i: (p[i][yt[i] == 1] == 1).mean(), lambda i: (Pt1.argmax(1)[i][yt[i] == 1] == 1).mean())
    return r
allidx = list(range(len(cols)))
for g, idx in gi.items():
    abl['without_' + g] = row([i for i in allidx if i not in idx]); abl['only_' + g] = row(idx)
abl['only_MA_vessel'] = row(gi['MA'] + gi['vessel'])
out['ablation'] = abl
json.dump(out, open(sys.argv[5] if len(sys.argv) > 5 else '/dev/stdout', 'w'), indent=1, default=float)
