"""R4c summary (protocol_log 2026-12-22): unchanged pipeline vs saved M2+OCT predictions on the DDR leakage-free test images run so far."""
import os, json, numpy as np
from sklearn.metrics import cohen_kappa_score
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; O = f'{N}/results/review/R4/full'
names = json.load(open(f'{O}/names.json')); Z = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz'); S, Y = Z['ddr_lf_M2+OCT'], Z['ddr_lf_y']; C80 = 0.9345
d, gate, rows = [], [], []
for i, n in enumerate(names):
    f = f'{O}/{os.path.splitext(n)[0]}.json'
    if not os.path.exists(f): continue
    r = json.load(open(f))
    if 'grade_probs' not in r: gate.append(i); continue
    p = np.array(r['grade_probs']); rows.append((i, p)); d.append(np.abs(p - S[i]).max())
I = np.array([i for i, _ in rows]); P = np.stack([p for _, p in rows]); d = np.array(d); s = S[I]; y = Y[I]
gp, gs = P.argmax(1), s.argmax(1); rp, rs = P.max(1) >= C80, s.max(1) >= C80
q = lambda g, m=slice(None): cohen_kappa_score(y[m], g[m], weights='quadratic')
L = [f'R4c interim: {len(rows) + len(gate)} of {len(names)} images run; {len(gate)} stopped by the quality gate; {len(rows)} compared',
     f'max |dp| vs saved: median {np.median(d):.1e}, 95th pct {np.percentile(d, 95):.1e}, max {d.max():.1e}; within 1e-4 {np.mean(d <= 1e-4):.1%}, within 1e-3 {np.mean(d <= 1e-3):.1%}',
     f'same grade {np.sum(gp == gs)}/{len(I)}; same referral {np.sum(rp == rs)}/{len(I)}',
     f'all graded  pipeline QWK {q(gp):.3f} acc {np.mean(gp == y):.1%} | saved QWK {q(gs):.3f} acc {np.mean(gs == y):.1%}',
     f'referred    pipeline {np.mean(~rp):.1%} | saved {np.mean(~rs):.1%}',
     f'auto-graded pipeline QWK {q(gp, rp):.3f} acc {np.mean(gp[rp] == y[rp]):.1%} | saved QWK {q(gs, rs):.3f} acc {np.mean(gs[rs] == y[rs]):.1%}']
dis = [(names[I[k]], int(y[k]), int(gs[k]), int(gp[k]), round(float(s[k].max()), 4), round(float(P[k].max()), 4)) for k in np.where((gp != gs) | (rp != rs))[0]]
L.append('disagreements (name, true, saved grade, pipeline grade, saved conf, pipeline conf): ' + (str(dis) if dis else 'none'))
print('\n'.join(L)); open(f'{N}/results/review/R4/R4c_SUMMARY.md', 'w').write('\n'.join(L) + '\n')
