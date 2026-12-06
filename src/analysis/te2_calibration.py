"""T-E2 (protocol_log 2026-12-06): calibration of the final grading models on the DDR leakage-free test (saved probabilities, no refit)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; z = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz'); y = z['ddr_lf_y']; M = ['M1', 'M2', 'M2+OCT']
P = {m: z[f'ddr_lf_{m}'] for m in M}; B = np.linspace(0, 1, 16)


def ece(p, yy):
    c = p.max(1); a = (p.argmax(1) == yy).astype(float); e = 0
    for lo, hi in zip(B[:-1], B[1:]):
        k = (c > lo) & (c <= hi)
        if k.any(): e += k.mean() * abs(a[k].mean() - c[k].mean())
    return e


def cw_ece(p, yy):
    out = []
    for g in range(5):
        c = p[:, g]; a = (yy == g).astype(float); e = 0
        for lo, hi in zip(B[:-1], B[1:]):
            k = (c > lo) & (c <= hi) if lo > 0 else (c >= lo) & (c <= hi)
            if k.any(): e += k.mean() * abs(a[k].mean() - c[k].mean())
        out.append(e)
    return float(np.mean(out))


res = {m: {'ece': ece(P[m], y), 'cw_ece': cw_ece(P[m], y)} for m in M}
rng = np.random.default_rng(0); S = {m: [] for m in M}
for _ in range(2000):
    ii = rng.integers(0, len(y), len(y)); [S[m].append([ece(P[m][ii], y[ii]), cw_ece(P[m][ii], y[ii])]) for m in M]
for m in M:
    s = np.array(S[m]); res[m]['ece_ci'] = np.percentile(s[:, 0], [2.5, 97.5]).tolist(); res[m]['cw_ece_ci'] = np.percentile(s[:, 1], [2.5, 97.5]).tolist()
for m in ('M2', 'M2+OCT'):
    d = np.array(S[m]) - np.array(S['M1'])
    res[f'{m}-M1'] = {'ece': res[m]['ece'] - res['M1']['ece'], 'ece_ci': np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
                      'cw_ece': res[m]['cw_ece'] - res['M1']['cw_ece'], 'cw_ece_ci': np.percentile(d[:, 1], [2.5, 97.5]).tolist()}
json.dump(res, open(f'{N}/results/stage_c/TE2_calibration.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
COL = {'M1': '#e07b39', 'M2': '#c2185b', 'M2+OCT': '#2563eb'}
f, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].plot([0, 1], [0, 1], ls='--', color='grey', lw=1)
for m in M:
    c = P[m].max(1); a = (P[m].argmax(1) == y); xs, ys = [], []
    for lo, hi in zip(B[:-1], B[1:]):
        k = (c > lo) & (c <= hi)
        if k.sum() >= 10: xs.append(c[k].mean()); ys.append(a[k].mean())
    ax[0].plot(xs, ys, 'o-', color=COL[m], ms=4, label=f"{m} (ECE {res[m]['ece']*100:.1f}%)")
    ax[1].hist(c, bins=B, histtype='step', lw=1.5, color=COL[m], label=m)
ax[0].set_xlabel('confidence (highest grade probability)'); ax[0].set_ylabel('accuracy'); ax[0].set_title('(a) Reliability diagram (bins with >= 10 images)'); ax[0].legend(fontsize=8)
ax[1].set_yscale('log'); ax[1].set_xlabel('confidence'); ax[1].set_ylabel('images (log scale)'); ax[1].set_title('(b) Confidence histogram'); ax[1].legend(fontsize=8)
f.tight_layout(); [f.savefig(f'{N}/papers/thesis_figs/fig_thesis_calibration.{e}', dpi=200) for e in ('pdf', 'png')]
