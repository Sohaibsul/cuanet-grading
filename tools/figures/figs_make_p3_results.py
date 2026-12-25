"""Paper 3 result figures (P3-E8 / P3-E8b). Writes fig_p3_bars.pdf, fig_p3_forest.pdf, fig_p3_cm_cov.pdf (+ png)."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score, confusion_matrix
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; O = f'{N}/papers/p3/figs'
J = json.load(open(f'{N}/results/stage_c/P3-E8_final_tables.json')); Z = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz')
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6})
M = ['M1', 'M2', 'M2+OCT']; ML = {'M1': 'M1 image', 'M2': 'M2 + lesion', 'M2+OCT': 'M2 + lesion + OCT'}
C = {'M1': '#e07b39', 'M2': '#c2185b', 'M2+OCT': '#2563eb'}
SETS = [('ddr_lf', 'DDR test\n(3,630, internal)'), ('messidor2', 'Messidor-2\n(1,744, external)'), ('idrid', 'IDRiD\n(103, external)')]
# ---- Fig: bars
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
for ax, (k, t, sc) in zip(axs, [('qwk', 'QWK', 1), ('mild_sens', 'Mild-DR sensitivity (%)', 100), ('ref_sens', 'Referable-DR sensitivity (%)', 100), ('ref_spec', 'Referable-DR specificity (%)', 100)]):
    for i, (s, _) in enumerate(SETS):
        for j, m in enumerate(M):
            v = J[s]['full'][m][k] * sc; ax.bar(i + (j - 1) * 0.27, v, 0.26, color=C[m], label=ML[m] if i == 0 else None)
            ax.text(i + (j - 1) * 0.27, v + (0.01 if sc == 1 else 1), f'{v:.2f}' if sc == 1 else f'{v:.0f}', ha='center', va='bottom', fontsize=5.2, rotation=90)
    ax.set_xticks(range(3)); ax.set_xticklabels(['DDR', 'Messidor-2', 'IDRiD'], fontsize=6.5); ax.set_title(t, fontsize=7.5); ax.set_ylim(0, 1.15 if sc == 1 else 115)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1)); [fig.savefig(f'{O}/fig_p3_bars.{e}', dpi=300) for e in ('pdf', 'png')]; plt.close(fig)
# ---- Fig: forest of paired differences (full coverage)
MET = [('qwk', 'QWK (x100)', 100), ('mild_sens', 'Mild-DR sens.', 100), ('mod_sens', 'Moderate-DR sens.', 100), ('ref_sens', 'Referable sens.', 100), ('ref_spec', 'Referable spec.', 100)]
CON = [('M2-M1', 'Lesion evidence\n(M2 - M1)', C['M2']), ('M2+OCT-M2', 'OCT features\n(M2+OCT - M2)', C['M2+OCT'])]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, (s, t) in zip(axs, SETS):
    for r, (k, lab, sc) in enumerate(MET):
        for q, (c, cl, col) in enumerate(CON):
            d, lo, hi = (np.array(J[s]['full'][c][k]) * sc); y = r + (q - 0.5) * 0.32
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=col, lw=1.2); ax.plot(d, y, 'o', ms=4, color=col, mfc=col if sig else 'white')
    ax.axvline(0, color='0.5', lw=0.6, ls='--'); ax.set_title(t.replace('\n', ' '), fontsize=8); ax.set_xlabel('difference (points)')
axs[0].set_yticks(range(len(MET))); axs[0].set_yticklabels([m[1] for m in MET]); axs[0].invert_yaxis()
fig.legend([plt.Line2D([], [], color=c[2], marker='o', ms=4, lw=1.2) for c in CON], [c[1].replace(chr(10), ' ') for c in CON], loc='lower center', ncol=2, frameon=False, fontsize=7)
fig.text(0.99, 0.01, 'filled = 95% CI excludes 0', ha='right', fontsize=6, color='0.35')
fig.tight_layout(rect=(0, 0.08, 1, 1)); [fig.savefig(f'{O}/fig_p3_forest.{e}', dpi=300) for e in ('pdf', 'png')]; plt.close(fig)
# ---- Fig: confusion matrices (DDR) + coverage curves
def cov_curve(y, P, covs):
    q, ms = [], []
    for c in covs:
        conf = P.max(1); keep = conf >= np.quantile(conf, 1 - c) if c < 1 else np.ones(len(y), bool); p = P[keep].argmax(1); yy = y[keep]
        q.append(cohen_kappa_score(yy, p, weights='quadratic')); ms.append((p[yy == 1] == 1).mean() * 100)
    return np.array(q), np.array(ms)
fig = plt.figure(figsize=(7.2, 2.5)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.15, 1.15], wspace=0.45)
y = Z['ddr_lf_y']; full = {}
for i, m in enumerate(['M1', 'M2+OCT']):
    ax = fig.add_subplot(gs[i]); cm = confusion_matrix(y, Z[f'ddr_lf_{m}'].argmax(1), labels=range(5)); cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for a in range(5):
        for b in range(5): ax.text(b, a, f'{cmn[a, b]*100:.0f}', ha='center', va='center', fontsize=5.6, color='white' if cmn[a, b] > 0.55 else '0.15')
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xlabel('predicted grade'); ax.set_ylabel('reference grade' if i == 0 else '')
    ax.set_title(f'DDR, {ML[m]}\n(row %)', fontsize=7.5); ax.spines[:].set_visible(True)
    ax.add_patch(plt.Rectangle((0.5, 0.5), 1, 1, fill=False, ec=C[m], lw=1.4))
covs = np.round(np.arange(1.0, 0.499, -0.05), 2)
axq, axm = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
for s, ls in (('ddr_lf', '-'), ('messidor2', '--')):
    for m in M:
        q, ms = cov_curve(Z[f'{s}_y'], Z[f'{s}_{m}'], covs)
        axq.plot(covs * 100, q, ls, color=C[m], lw=1.1); axm.plot(covs * 100, ms, ls, color=C[m], lw=1.1)
        if s == 'ddr_lf': full[m] = q[0]
for ax, t in ((axq, 'QWK'), (axm, 'Mild-DR sensitivity (%)')):
    ax.invert_xaxis(); ax.axvline(80, color='0.6', lw=0.6, ls=':'); ax.set_xlabel('coverage (%)'); ax.set_title(t, fontsize=8)
axq.plot([], [], '-', color='0.3', label='DDR'); axq.plot([], [], '--', color='0.3', label='Messidor-2'); axq.legend(frameon=False, fontsize=6, loc='lower right')
[axm.plot([], [], '-', color=C[m], label=ML[m]) for m in M]; axm.legend(frameon=False, fontsize=5.5, loc='lower left')
fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.85); [fig.savefig(f'{O}/fig_p3_cm_cov.{e}', dpi=300) for e in ('pdf', 'png')]
print('check full-coverage DDR QWK', {m: round(v, 4) for m, v in full.items()}, 'grade-1 recall M1/M2+OCT',
      [round(confusion_matrix(y, Z[f"ddr_lf_{m}"].argmax(1), labels=range(5))[1, 1] / (y == 1).sum(), 4) for m in ('M1', 'M2+OCT')])
