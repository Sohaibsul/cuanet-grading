"""Stage C Amendment 27 (2026-10-29, before any test result): interpretable ICDR rule grade from the Stage B lesion evidence, and
agreement-based referral. Rule (no training; PDR is not visible as a lesion, so grade 4 is left to the image model):
  0 no lesion; 1 MA only; 2 MA plus HE, EX or SE; 3 HE in >= q quadrants with >= 20 components (4-2-1 rule, haemorrhage part).
Presence thresholds (component counts) and q are chosen on DDR validation (max QWK of the rule grade, grades 0-3). Reported on the DDR test
(all labelled images in the evidence file) and the IDRiD grading test: rule-grade QWK; agreement with the fused model M2 (v11); referral
of disagreeing images (|rule - M2| >= 1 for M2 <= 3) compared with referral of the same number of least-confident images.
Writes stage_c/results/ICDR_RULE.md."""
import os, sys, itertools
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; R7 = os.path.join(V7, 'stage_c', 'results')
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
import fusion_v6 as F6, re  # noqa: E402
from fusion_v8 import load_ev  # noqa: E402
qwk = lambda a, b: cohen_kappa_score(a, b, weights='quadratic')


def rule(ev, tma, tles, q):
    ma = ev['MA_ncomp'].values >= tma; oth = (ev['HE_ncomp'].values >= tles) | (ev['EX_ncomp'].values >= tles) | (ev['SE_ncomp'].values >= tles)
    g = np.where(oth, 2, np.where(ma, 1, 0)); return np.where(ev['HE_q_ge20'].values >= q, 3, g)


def m2(split_names, Lt, Xt_raw, evv, vl, gp):
    vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
    Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
    m = F6.fit(Lv, (Xv - mu) / sd, yv, F6.cv_lambda(Lv, (Xv - mu) / sd, yv, True, True), True, True); return F6.predict(m, Lt, (Xt_raw - mu) / sd, True, True)


def logt(ev):
    ev = ev.copy()
    for c in ev.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
    return ev


def main():
    raw_v = pd.read_csv(os.path.join(R7, 'evidence_v8ens6_valid.csv')).set_index('filename'); vl = F6.labels('valid')
    vn = [n for n in raw_v.index if n in vl and vl[n] < 4]; yv = np.array([vl[n] for n in vn]); best = None
    for tma, tles, q in itertools.product([1, 2, 3, 5, 8], [1, 2, 3, 5, 8, 12], [1, 2, 3, 4]):
        k = qwk(yv, rule(raw_v.loc[vn], tma, tles, q))
        if best is None or k > best[0]: best = (k, tma, tles, q)
    _, tma, tles, q = best; L = ['# Stage C Amendment 27: ICDR rule grade from lesion evidence', '', f'Validation-chosen thresholds: MA >= {tma} components, HE/EX/SE >= {tles}, severe if >= {q} quadrants with >= 20 HE (validation QWK grades 0-3: {best[0]:.3f})', '']
    evv = load_ev('v8ens6', 'valid'); z = np.load(os.path.join(R7, 'gradeprobs_cnnv10_ens2', 'valid.npz')); gpv = dict(zip(z['names'], z['probs']))
    for nm, evf, gpf, labf in (('DDR test', 'evidence_v8ens6_test.csv', 'test.npz', lambda: F6.labels('test')),
                               ('IDRiD grading test (external)', 'evidence_v8ens6_idridtest.csv', 'idrid_test.npz', None)):
        raw = pd.read_csv(os.path.join(R7, evf)).set_index('filename'); z = np.load(os.path.join(R7, 'gradeprobs_cnnv10_ens2', gpf)); gp = dict(zip(z['names'], z['probs']))
        if labf: lab = labf()
        else:
            sys.path.insert(0, os.path.dirname(__file__)); import ext_idrid_c as X; lab = X.labels()
        names = [n for n in raw.index if n in lab and lab[n] < 5 and n in gp]; y = np.array([lab[n] for n in names])
        rg = rule(raw.loc[names], tma, tles, q); ev = logt(raw.loc[names])[list(evv.columns)]
        Lt = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in names]) + 1e-8); P = m2(names, Lt, ev.values, evv, vl, gpv); g2 = P.argmax(1)
        s = y <= 3; L += [f'## {nm} ({len(y)} images)', '', f'- Rule grade, images with grade 0-3 ({s.sum()}): QWK {qwk(y[s], rg[s]):.3f}, accuracy {np.mean(y[s] == rg[s]):.3f}; mild-DR sensitivity {np.mean(rg[y == 1] == 1):.3f}',
                          f'- Fused model M2, all images: QWK {qwk(y, g2):.3f}; agreement rule = M2 (M2 <= 3): {np.mean(rg[g2 <= 3] == g2[g2 <= 3]):.3f}']
        dis = (g2 <= 3) & (np.abs(rg - g2) >= 1); n_ref = int(dis.sum()); keep = ~dis; conf = np.argsort(-P.max(1)); keep_c = np.zeros(len(y), bool); keep_c[conf[:len(y) - n_ref]] = True
        L += [f'- Refer disagreeing images ({100 * n_ref / len(y):.1f}%): QWK on kept {qwk(y[keep], g2[keep]):.3f}, accuracy {np.mean(y[keep] == g2[keep]):.3f} | same number by lowest confidence: QWK {qwk(y[keep_c], g2[keep_c]):.3f}, accuracy {np.mean(y[keep_c] == g2[keep_c]):.3f}',
              f'- Error rate among referred: disagreement {np.mean(y[dis] != g2[dis]):.3f} vs confidence {np.mean(y[~keep_c] != g2[~keep_c]):.3f}', '']
    open(os.path.join(R7, 'ICDR_RULE.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
