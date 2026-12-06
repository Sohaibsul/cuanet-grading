"""Stage B -> Stage C propagation test (2026-10-22): does the PBR Stage B model give better lesion evidence for DR grading than B3?
Single models on both sides (B3 seed 0 vs B3 + PBR seed 0, evidence_v7.py), identical downstream models of fusion_v6 (fit on DDR
VALIDATION only, ridge lambda by 5-fold CV on validation, tested once on the leakage-free DDR test set):
  M3  lesion evidence only;   M2  image branch (cnnv7_cnxs768 log-probabilities) + lesion evidence.
Reports QWK (argmax and expected-cost decision), accuracy, macro-F1, grade-1 sensitivity, paired bootstrap PBR-evidence minus B3-evidence.
Writes CUA-Net-v7_novelty/stage_c/results/evidence_b3s0_vs_pbrs0.txt / .json"""
import json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; R7 = os.path.join(V7, 'stage_c', 'results')
sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
import fusion_v6 as F  # noqa: E402


def ev(tag, split):
    df = pd.read_csv(os.path.join(R7, f'evidence_{tag}_{split}.csv')).set_index('filename').select_dtypes('number').astype(float)
    for c in df.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): df[c] = np.log1p(df[c].clip(lower=0))
    return df


def gp(split):
    z = np.load(os.path.join(V6, 'stage_c', 'results', 'gradeprobs_cnnv7_cnxs768', f'{split}.npz')); return {str(n): p[:5] / p[:5].sum() for n, p in zip(z['names'], z['probs'])}


def met(y, p): return [cohen_kappa_score(y, p, weights='quadratic'), (y == p).mean(), f1_score(y, p, average='macro', labels=range(5), zero_division=0), recall_score(y, p, labels=[1], average=None, zero_division=0)[0]]


def main():
    ex = F.excluded(); D = {}
    for s in ('valid', 'test'):
        lab = F.labels(s); a, b, g = ev('b3s0', s), ev('pbrs0', s), gp(s)
        names = sorted(n for n, y in lab.items() if y < 5 and (s == 'valid' or n not in ex) and n in a.index and n in b.index and n in g)
        D[s] = dict(names=names, y=np.array([lab[n] for n in names]), b3=a.loc[names].values, pbr=b.loc[names].values, L=np.log(np.stack([g[n] for n in names]) + 1e-8).astype(np.float64))
    yv, yt = D['valid']['y'], D['test']['y']; res = {}; out = [f'Stage B -> C: lesion evidence from B3 seed 0 vs B3 + PBR seed 0 (single models). Fit on DDR validation (n={len(yv)}), test leakage-free n={len(yt)}.']
    for model, ui in (('M3 evidence only', False), ('M2 image (cnnv7_cnxs768) + evidence', True)):
        P = {}
        for src in ('b3', 'pbr'):
            Xv, Xt = D['valid'][src], D['test'][src]; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv, Xt = ((Xv - mu) / sd).astype(np.float64), ((Xt - mu) / sd).astype(np.float64)
            Lv, Lt = (D['valid']['L'], D['test']['L']) if ui else (None, None)
            lam = F.cv_lambda(Lv if ui else np.zeros((len(yv), 5)), Xv, yv, ui, True); m = F.fit(Lv, Xv, yv, lam, ui, True); P[src] = F.predict(m, Lt, Xt, ui, True)
        for rule in ('argmax', 'expcost'):
            pa, pb = F.decide(P['b3'], rule), F.decide(P['pbr'], rule); ma, mb = met(yt, pa), met(yt, pb); rng = np.random.default_rng(0); Dl = []
            for _ in range(2000): ix = rng.integers(0, len(yt), len(yt)); Dl.append(np.array(met(yt[ix], pb[ix])) - np.array(met(yt[ix], pa[ix])))
            Dl = np.array(Dl); key = f'{model} ({rule})'; res[key] = dict(b3=ma, pbr=mb, ci_lo=np.percentile(Dl, 2.5, 0).tolist(), ci_hi=np.percentile(Dl, 97.5, 0).tolist(), p_gt0=(Dl > 0).mean(0).tolist())
            out.append(f'{key:48s} QWK {ma[0]:.3f} -> {mb[0]:.3f} ({100*(mb[0]-ma[0]):+.1f} [{100*np.percentile(Dl[:, 0], 2.5):+.1f}, {100*np.percentile(Dl[:, 0], 97.5):+.1f}]) | acc {ma[1]:.3f} -> {mb[1]:.3f} | '
                       f'macro-F1 {ma[2]:.3f} -> {mb[2]:.3f} ({100*(mb[2]-ma[2]):+.1f} [{100*np.percentile(Dl[:, 2], 2.5):+.1f}, {100*np.percentile(Dl[:, 2], 97.5):+.1f}]) | grade-1 sens {ma[3]:.3f} -> {mb[3]:.3f} ({100*(mb[3]-ma[3]):+.1f} [{100*np.percentile(Dl[:, 3], 2.5):+.1f}, {100*np.percentile(Dl[:, 3], 97.5):+.1f}])')
    txt = '\n'.join(out); print(txt); open(os.path.join(R7, 'evidence_b3s0_vs_pbrs0.txt'), 'w').write(txt + '\n'); json.dump(res, open(os.path.join(R7, 'evidence_b3s0_vs_pbrs0.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
