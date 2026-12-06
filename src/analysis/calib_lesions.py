"""Per-lesion DDR comparison (control vs PBR) under our step AP and the M2MRF metric, raw and with a power calibration p^a fitted per
lesion on DDR validation (a maximises the validation M2MRF AUPR); test read once; paired image bootstrap (1000) vs control."""
import sys, json, numpy as np
from sklearn.metrics import auc
R, OUT = sys.argv[1], sys.argv[2]; NB = 2000; CL = ['MA', 'HE', 'EX', 'SE']; A = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
def ours(p, n):
    tp = np.cumsum(p[::-1]); fp = np.cumsum(n[::-1]); P = p.sum(); return float(np.sum(np.diff(np.concatenate([[0.0], tp / P])) * tp / np.maximum(tp + fp, 1)))
def m2(p, n, a=1.0):
    tps, ps = [], []
    for t in np.linspace(0, 1, 11):
        b = min(int(np.ceil((t ** (1 / a)) * NB)), NB) if t > 0 else 0; tps.append(p[b:].sum()); ps.append(p[b:].sum() + n[b:].sum())   # p^a >= t  <=>  p >= t^(1/a)
    tps, ps = np.array(tps, float), np.array(ps, float)
    with np.errstate(invalid='ignore', divide='ignore'): ppv = np.nan_to_num(tps / ps, nan=1.0); s = np.nan_to_num(tps / p.sum(), nan=0.0)
    return float(auc(s, ppv))
def L(f): z = np.load(f'{R}/{f}.npz', allow_pickle=True); return z['pos'].astype(np.int64), z['neg'].astype(np.int64), [str(x) for x in z['files']]
M = {'Control (no head), 3 seeds': 'ma_control_ens3', 'PBR-Net, 3 seeds': 'ma_pbr_ens3_w0.25', 'PBR-Net two-scale (headline)': 'a22_ms6_w0.25'}
D = {}; res = {}
for nm, t in M.items():
    vp, vn, _ = L(t + '_ddr_valid'); tp, tn, tf = L(t + '_ddr_test'); D[nm] = (tp, tn, tf); res[nm] = {}
    for c, cl in enumerate(CL):
        a = max(A, key=lambda a: m2(vp[:, c].sum(0), vn[:, c].sum(0), a))
        res[nm][cl] = dict(a=a, ours=100 * ours(tp[:, c].sum(0), tn[:, c].sum(0)), m2_raw=100 * m2(tp[:, c].sum(0), tn[:, c].sum(0)), m2_cal=100 * m2(tp[:, c].sum(0), tn[:, c].sum(0), a))
base = 'Control (no head), 3 seeds'; bp, bn, bf = D[base]; rng = np.random.default_rng(0)
for nm in list(M)[1:]:
    tp, tn, tf = D[nm]; assert tf == bf
    for c, cl in enumerate(CL):
        ab, an = res[base][cl]['a'], res[nm][cl]['a']; d1, d2 = [], []
        for _ in range(1000):
            i = rng.integers(0, len(tf), len(tf))
            d1.append(ours(tp[i, c].sum(0), tn[i, c].sum(0)) - ours(bp[i, c].sum(0), bn[i, c].sum(0))); d2.append(m2(tp[i, c].sum(0), tn[i, c].sum(0), an) - m2(bp[i, c].sum(0), bn[i, c].sum(0), ab))
        res[nm][cl]['d_ours'] = [res[nm][cl]['ours'] - res[base][cl]['ours']] + (100 * np.percentile(d1, [2.5, 97.5])).tolist()
        res[nm][cl]['d_m2cal'] = [res[nm][cl]['m2_cal'] - res[base][cl]['m2_cal']] + (100 * np.percentile(d2, [2.5, 97.5])).tolist()
json.dump(res, open(OUT, 'w'), indent=1)
for nm, r in res.items():
    print(nm); [print(f"  {cl}: a={v['a']} ours {v['ours']:.1f} | M2MRF raw {v['m2_raw']:.1f} cal {v['m2_cal']:.1f}" + (f" | d_ours {v['d_ours'][0]:+.1f} [{v['d_ours'][1]:+.1f},{v['d_ours'][2]:+.1f}] d_m2cal {v['d_m2cal'][0]:+.1f} [{v['d_m2cal'][1]:+.1f},{v['d_m2cal'][2]:+.1f}]" if 'd_ours' in v else '')) for cl, v in r.items()]
