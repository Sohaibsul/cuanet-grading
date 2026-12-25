"""Supervisor comment 3 (21 Dec 2026): external referral with the fixed DDR-validation threshold c80 (no per-set quantile).
Uses the saved final predictions (P3-E8b_preds.npz); sanity: the 20%-quantile rows must reproduce thesis Table 4.17."""
import numpy as np, pickle, json, sys
from sklearn.metrics import cohen_kappa_score
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'
d = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz')
try:
    c80 = pickle.load(open(f'{N}/code/pipeline/fusion_p3final.pkl', 'rb'))['c80']
except Exception as e:
    print('pickle load failed:', e); c80 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.93
def met(y, p, keep):
    y, g = y[keep], p[keep].argmax(1); r = lambda k: 100 * np.mean(g[y == k] == k) if (y == k).any() else float('nan')
    ref, pr = y >= 2, g >= 2
    return dict(kept=100 * keep.mean(), n_kept=int(keep.sum()), QWK=cohen_kappa_score(y, g, weights='quadratic'), Acc=100 * np.mean(g == y),
                Mild=r(1), Mod=r(2), RefSens=100 * pr[ref].mean(), RefSpec=100 * (~pr[~ref]).mean())
out = {'c80': c80}
print(f'fixed threshold c80 = {c80:.4f}')
for s in ['ddr_lf', 'messidor2', 'idrid']:
    y = d[f'{s}_y']
    for m in ['M1', 'M2', 'M2+OCT']:
        p = d[f'{s}_{m}']; c = p.max(1)
        rows = {'all': met(y, p, np.ones(len(y), bool)), 'q20': met(y, p, c >= np.quantile(c, 0.2))}
        if m == 'M2+OCT':
            k = c >= c80; rows['fixed'] = met(y, p, k)
            rows['fixed']['RefAmongReferred'] = 100 * np.mean(y[~k] >= 2) if (~k).any() else float('nan')
        out[f'{s}/{m}'] = rows
        for kk, v in rows.items():
            print(f'{s:10s} {m:7s} {kk:5s} ' + ' '.join(f'{a}={b:.3f}' if a == 'QWK' else f'{a}={b:.1f}' for a, b in v.items()))
json.dump(out, open(f'{N}/results/stage_c/R3_fixed_threshold.json', 'w'), indent=1)
