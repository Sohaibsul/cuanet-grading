"""Stage C calibration (Thesis-I comment): top-label ECE (15 equal-width bins) with 95% bootstrap CI, class-wise ECE, Brier,
reliability diagram + confidence histogram for M1, M2, M2+OCT. Leakage-free DDR test; fitted on DDR validation exactly as oct_fusion.py."""
import sys, json, numpy as np, pandas as pd
FT, OUT, FIG = sys.argv[5], sys.argv[6], sys.argv[7]; sys.argv = sys.argv[:5]
import stagec_extra as X
ft = pd.read_csv(FT).set_index('filename'); ex = X.excluded(); B = 15; rng = np.random.default_rng(0)
def get(split):
    y, E, cols, L, names = X.data(split, ex); return y, E, L, ft.loc[names].values
yv, Ev, Lv, Ov = get('valid'); yt, Et, Lt, Ot = get('test')
me, se, mo, so = Ev.mean(0), Ev.std(0) + 1e-9, Ov.mean(0), Ov.std(0) + 1e-9
P = {}
m = X.fit(Lv, np.zeros((len(yv), 1)), yv, 0.0, True, False); P['M1'] = X.predict(m, Lt, np.zeros((len(yt), 1)), True, False)
for nm, xv, xt in (('M2', (Ev - me) / se, (Et - me) / se), ('M2+OCT', np.hstack([(Ev - me) / se, (Ov - mo) / so]), np.hstack([(Et - me) / se, (Ot - mo) / so]))):
    m = X.fit(Lv, xv, yv, X.cv_lambda(Lv, xv, yv, True, True), True, True); P[nm] = X.predict(m, Lt, xt, True, True)
def ece(conf, corr):
    b = np.minimum((conf * B).astype(int), B - 1); return sum(abs(corr[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(B) if (b == k).any())
res = {}
for nm, p in P.items():
    conf, pred = p.max(1), p.argmax(1); corr = (pred == yt).astype(float); n = len(yt)
    bs = [ece(conf[i], corr[i]) for i in (rng.integers(0, n, n) for _ in range(1000))]
    cw = [ece(p[:, c], (yt == c).astype(float)) for c in range(5)]
    res[nm] = dict(ece=round(ece(conf, corr), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                   classwise=[round(float(v), 4) for v in cw], brier=round(float(((p - np.eye(5)[yt]) ** 2).sum(1).mean()), 4), acc=round(float(corr.mean()), 4))
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = {'M1': '#94A3B8', 'M2': '#DB2777', 'M2+OCT': '#2563EB'}
f, ax = plt.subplots(1, 2, figsize=(10, 4)); edges = np.linspace(0, 1, B + 1); mid = (edges[:-1] + edges[1:]) / 2
ax[0].plot([0, 1], [0, 1], '--', color='#64748B', lw=1)
for nm, p in P.items():
    conf, corr = p.max(1), (p.argmax(1) == yt); b = np.minimum((conf * B).astype(int), B - 1)
    acc = [corr[b == k].mean() if (b == k).sum() >= 10 else np.nan for k in range(B)]
    ax[0].plot(mid, acc, 'o-', color=C[nm], ms=4, label=f"{nm} (ECE {res[nm]['ece']:.3f})")
    ax[1].hist(conf, bins=edges, histtype='step', lw=1.6, color=C[nm], label=nm)
ax[0].set_xlabel('confidence'); ax[0].set_ylabel('accuracy'); ax[0].set_title('Reliability diagram (15 bins)'); ax[0].legend(frameon=False, fontsize=8); ax[0].set_xlim(0.2, 1); ax[0].set_ylim(0.2, 1)
ax[1].set_xlabel('confidence'); ax[1].set_ylabel('images'); ax[1].set_title('Confidence histogram'); ax[1].set_yscale('log'); ax[1].legend(frameon=False, fontsize=8)
for a in ax: a.spines[['top', 'right']].set_visible(False)
f.tight_layout(); f.savefig(FIG, bbox_inches='tight')
