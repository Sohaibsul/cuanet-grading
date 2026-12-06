"""Stage C uncertainty (proposal promise; 2026-10-22): selective prediction for the grading model that uses the PBR lesion evidence
(M2 = ConvNeXt-S 768 log-probabilities + PBR lesion evidence, fit on DDR validation only, fusion_v6 code). Confidence = top-class
probability; the least confident test images are referred to a clinician. Reports QWK / accuracy / grade-1 sensitivity at coverage
100 / 90 / 80 / 70 %, the area under the risk-coverage curve (AURC, risk = 1 - accuracy) and the expected calibration error (ECE, 15 bins)
on the leakage-free DDR test set; the same for the image branch alone (M1, temperature-calibrated) for reference.
Writes CUA-Net-v7_novelty/stage_c/results/selective_c.txt / .json and reports/fig/fig_risk_coverage.png"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score
V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; sys.path.insert(0, os.path.join(V7, 'stage_c', 'code'))
import compare_evidence as CE  # noqa: E402
F = CE.F


def ece(P, y, nb=15):
    c = P.max(1); p = P.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs((p[m] == y[m]).mean() - c[m].mean())
    return float(e)


def main():
    ex = F.excluded(); D = {}
    for s in ('valid', 'test'):
        lab = F.labels(s); b, g = CE.ev('pbrs0', s), CE.gp(s)
        names = sorted(n for n, y in lab.items() if y < 5 and (s == 'valid' or n not in ex) and n in b.index and n in g)
        D[s] = dict(y=np.array([lab[n] for n in names]), X=b.loc[names].values, L=np.log(np.stack([g[n] for n in names]) + 1e-8).astype(np.float64))
    yv, yt = D['valid']['y'], D['test']['y']; mu, sd = D['valid']['X'].mean(0), D['valid']['X'].std(0) + 1e-9; Xv, Xt = (D['valid']['X'] - mu) / sd, (D['test']['X'] - mu) / sd
    P = {}
    lam = F.cv_lambda(D['valid']['L'], Xv, yv, True, True); P['M2 image + PBR evidence'] = F.predict(F.fit(D['valid']['L'], Xv, yv, lam, True, True), D['test']['L'], Xt, True, True)
    P['M1 image only (calibrated)'] = F.predict(F.fit(D['valid']['L'], Xv, yv, 0.0, True, False), D['test']['L'], Xt, True, False)
    res, out = {}, [f'Selective prediction on the leakage-free DDR test set (n={len(yt)}); confidence = top-class probability; models fit on DDR validation only.']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    for k, Pk in P.items():
        conf = Pk.max(1); pred = Pk.argmax(1); o = np.argsort(-conf); r = {}
        covs = np.arange(1, len(yt) + 1) / len(yt); err = np.cumsum(pred[o] != yt[o]) / np.arange(1, len(yt) + 1); aurc = float(np.trapezoid(err, covs))
        qwk_c = []
        for cov in (1.0, 0.9, 0.8, 0.7):
            m = o[: int(round(cov * len(yt)))]; g1 = yt[m] == 1
            r[f'{int(cov*100)}%'] = dict(qwk=float(cohen_kappa_score(yt[m], pred[m], weights='quadratic')), acc=float((pred[m] == yt[m]).mean()), grade1_sens=float((pred[m][g1] == 1).mean()) if g1.any() else None, n=int(len(m)))
        grid = np.linspace(0.5, 1.0, 11); qwk_c = [cohen_kappa_score(yt[o[: int(round(c * len(yt)))]], pred[o[: int(round(c * len(yt)))]], weights='quadratic') for c in grid]
        r['AURC'] = aurc; r['ECE'] = ece(Pk, yt); res[k] = r
        out.append(f"{k}: ECE {r['ECE']:.3f} | AURC {aurc:.4f} | " + ' | '.join(f"cov {c}: QWK {r[c]['qwk']:.3f} acc {r[c]['acc']:.3f} grade-1 sens {r[c]['grade1_sens']:.3f}" for c in ('100%', '90%', '80%', '70%')))
        ax[0].plot(covs, err, label=k); ax[1].plot(grid, qwk_c, 'o-', label=k)
    ax[0].set_xlabel('coverage (fraction of images graded automatically)'); ax[0].set_ylabel('error rate (1 - accuracy)'); ax[0].set_title('Risk-coverage', fontsize=10)
    ax[1].set_xlabel('coverage'); ax[1].set_ylabel('QWK on the retained images'); ax[1].set_title('QWK when the least confident images are referred', fontsize=10)
    for a in ax: a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(V7, 'reports', 'fig', 'fig_risk_coverage.png'), dpi=180); plt.close(fig)
    txt = '\n'.join(out); print(txt); open(os.path.join(V7, 'stage_c', 'results', 'selective_c.txt'), 'w').write(txt + '\n'); json.dump(res, open(os.path.join(V7, 'stage_c', 'results', 'selective_c.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
