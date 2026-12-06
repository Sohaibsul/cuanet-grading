"""Stage C Amendment 18 (2026-10-27): evidence ablation and official-test rows for the v11 headline (image cnnv10_ens2, evidence v8ens6).
(1) Feature-group ablation: M2 (image + evidence) refitted on DDR validation with one evidence group removed, and with one group only:
    MA (9), HE (9), EX (5), SE (5), uncertainty (_u_ / _conf, 12), vessel (4). Same fitting as fusion_v8.py (F6.cv_lambda / fit /
    predict, lambda by validation CV); scored on the leakage-free test (3630): QWK, grade-1 (mild DR) sensitivity, referable DR (>= 2)
    sensitivity / specificity; paired bootstrap (2000) vs full M2 for QWK and mild-DR sensitivity.
(2) Official gradable test (3759, no exclusion): M1 / M2 and M2 at 80 % coverage (referral by top probability), same fitted models.
Writes stage_c/results/ABLATION_C.md."""
import os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; R7 = os.path.join(V7, 'stage_c', 'results')
sys.path.insert(0, os.path.join(V6, 'stage_c', 'code')); sys.path.insert(0, os.path.dirname(__file__))
import fusion_v6 as F6  # noqa: E402
from fusion_v8 import load_ev  # noqa: E402
IMG, EV = 'cnnv10_ens2', 'v8ens6'
GROUPS = {'MA': r'^MA_(frac|mass|max|top|ncomp|qmin|q_ge)', 'HE': r'^HE_(frac|mass|max|top|ncomp|qmin|q_ge)', 'EX': r'^EX_(frac|mass|max|top|ncomp)$',
          'SE': r'^SE_(frac|mass|max|top|ncomp)$', 'uncertainty': r'_u_|_conf', 'vessel': r'vessel'}


def data(split, excl):
    lab = F6.labels(split); ev = load_ev(EV, split); z = np.load(os.path.join(R7, f'gradeprobs_{IMG}', f'{split}.npz')); gp = dict(zip(z['names'], z['probs']))
    names = sorted(n for n, g in lab.items() if g < 5 and (n not in excl) and n in ev.index and n in gp)
    return np.array([lab[n] for n in names]), ev.loc[names].values, list(ev.columns), np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in names]) + 1e-8)


def mets(y, p):
    g1 = y == 1; yr, pr = y >= 2, p >= 2
    return np.array([cohen_kappa_score(y, p, weights='quadratic'), (p[g1] == 1).mean(), (pr & yr).sum() / yr.sum(), (~pr & ~yr).sum() / (~yr).sum()])


def main():
    ex = F6.excluded(); yv, Xv, cols, Lv = data('valid', ex); yt, Xt, _, Lt = data('test', ex); yo, Xo, _, Lo = data('test', set())
    mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv, Xt, Xo = (Xv - mu) / sd, (Xt - mu) / sd, (Xo - mu) / sd
    own = {i: next(g for g in ('vessel', 'uncertainty', 'MA', 'HE', 'EX', 'SE') if re.search(GROUPS[g], c)) for i, c in enumerate(cols)}   # vessel / uncertainty first
    gi = {g: [i for i in own if own[i] == g] for g in GROUPS}
    assert sorted(sum(gi.values(), [])) == list(range(len(cols))), (len(cols), {g: len(v) for g, v in gi.items()})

    def run(ci, ui=True, X2=None, L2=None):
        lam = F6.cv_lambda(Lv, Xv[:, ci], yv, ui, True); m = F6.fit(Lv if ui else None, Xv[:, ci], yv, lam, ui, True)
        P = F6.predict(m, Lt if ui else None, Xt[:, ci], ui, True); Po = F6.predict(m, Lo if ui else None, Xo[:, ci], ui, True); return P, Po

    allc = list(range(len(cols))); Pfull, Pofull = run(allc)
    m1 = F6.fit(Lv, Xv[:, :1], yv, F6.cv_lambda(Lv, Xv[:, :1], yv, True, False), True, False); P1, Po1 = F6.predict(m1, Lt, Xt[:, :1], True, False), F6.predict(m1, Lo, Xo[:, :1], True, False)
    rows = {'Image only (M1)': P1, 'Image + all evidence (M2, headline)': Pfull}
    for g, ii in gi.items(): rows[f'M2 without {g} ({len(ii)})'] = run([i for i in allc if i not in ii])[0]
    for g, ii in gi.items(): rows[f'Image + {g} only'] = run(ii)[0]
    rng = np.random.default_rng(0); B = [rng.integers(0, len(yt), len(yt)) for _ in range(2000)]; pf = Pfull.argmax(1); mf = mets(yt, pf)
    L = ['# Stage C Amendment 18: evidence ablation (v11: image cnnv10_ens2 + evidence v8ens6)', '',
         f'## (1) Leakage-free DDR test ({len(yt)} images), fitted on DDR validation ({len(yv)})', '',
         '| Model | QWK | Mild-DR sens | Referable sens / spec | dQWK vs M2 [95% CI] | d mild-DR sens vs M2 [95% CI] |', '|---|---|---|---|---|---|']
    for n, P in rows.items():
        p = P.argmax(1); m = mets(yt, p)
        if n.startswith('Image + all'): dq = dm = '–'
        else:
            d = np.array([mets(yt[ix], p[ix]) - mets(yt[ix], pf[ix]) for ix in B]); q = np.nanpercentile(d, [2.5, 97.5], 0)
            dq = f'{m[0] - mf[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}]'; dm = f'{100 * (m[1] - mf[1]):+.1f} [{100 * q[0, 1]:+.1f}, {100 * q[1, 1]:+.1f}]'
        L.append(f'| {n} | {m[0]:.3f} | {100 * m[1]:.1f}% | {100 * m[2]:.1f} / {100 * m[3]:.1f} | {dq} | {dm} |')
    L += ['', f'## (2) Official gradable DDR test ({len(yo)} images, includes the {len(yo) - len(yt)} images removed from the leakage-free set)', '',
          '| Model | Coverage | QWK | Accuracy | Mild-DR sens | Referable sens / spec |', '|---|---|---|---|---|---|']
    for n, P in (('Image only (M1, calibrated)', Po1), ('Image + evidence (M2)', Pofull)):
        for cov in (1.0, 0.8):
            k = np.argsort(-P.max(1))[:int(round(cov * len(yo)))]; p = P[k].argmax(1); m = mets(yo[k], p)
            L.append(f'| {n} | {cov:.0%} | {m[0]:.3f} | {100 * (p == yo[k]).mean():.1f} | {100 * m[1]:.1f}% | {100 * m[2]:.1f} / {100 * m[3]:.1f} |')
    open(os.path.join(R7, 'ABLATION_C.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
