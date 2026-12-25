"""R2 (protocol_log 2026-12-22): DDR test, PoSh-Net vs Control and point-only with equal seeds (3 vs 3) and (1 vs 1)."""
import os, sys, glob, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; sys.path.insert(0, f'{N}/code/stage_b')
from train_pbr import WS; from seg_infer_v6 import ap_from_hist
J = WS.index(0.5); LES = ['MA', 'HE', 'EX', 'SE']
z0 = np.load(f'{N}/results/sa/hist_ddr_s0_latest.npz'); z3 = np.load(glob.glob(f'{N}/results/review/R2/hist_ddr*.npz')[0])
assert list(z0['files']) == list(z3['files'])
A = lambda h, ii=slice(None): 100 * ap_from_hist(h[ii, 0].sum(0), h[ii, 1].sum(0))
rng = np.random.default_rng(0); n = 225; idx = [rng.integers(0, n, n) for _ in range(2000)]
L = ['# R2: DDR test (225), equal seeds; pooled AUPR; paired image bootstrap 2000 (seed 0); * = 95% CI excludes 0', '']
for title, P, C, Pt in [('3 seeds each', z0['ddrsa@3'], z3['ddrctrl@3'], z3['ddrfull@3']), ('1 seed each (seed 0)', z0['ddrsa'], z0['ddrctrl'], z0['ddrfull'])]:
    L += [f'## {title}', '', '| Lesion | Control | Point only | PoSh-Net | PoSh − Control | PoSh − Point only |', '|---|---|---|---|---|---|']
    for c, les in enumerate(LES):
        hp, hc, ht = P[:, c, J], C[:, c, 0], Pt[:, c, J]; row = [les, f'{A(hc):.1f}', f'{A(ht):.1f}', f'{A(hp):.1f}']
        for hr in (hc, ht):
            d = [A(hp, i) - A(hr, i) for i in idx]; lo, hi = np.percentile(d, [2.5, 97.5])
            row.append(f'{A(hp) - A(hr):+.1f} [{lo:+.1f}, {hi:+.1f}]' + ('*' if lo > 0 or hi < 0 else ''))
        L.append('| ' + ' | '.join(row) + ' |')
    L.append('')
open(f'{N}/results/review/R2/R2_SUMMARY.md', 'w').write('\n'.join(L)); print('\n'.join(L))
