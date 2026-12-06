"""Thesis figure (T-E1, pre-registered 2026-12-06): the full CUA-Net pipeline on five DDR test images, one per true grade (chosen by
numpy default_rng(0) before any output was viewed; all five shown). Per row: input with the reference grade; lesion module output
(threshold 0.5) with one labelled box per component; FundusThick thickness map (red channel, central 30 degrees) with CST; grade
probabilities of the image branch alone and of the final fusion, the decision (auto-grade or refer). Reads results/thesis_demo/*.json|npz
written by code/pipeline/cuanet_pipeline_v10.py. Writes fig_thesis_pipeline_demo.{pdf,png}."""
import os, json, glob
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import label, find_objects
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.environ.get('DEMO_DIR', '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/thesis_demo'); OUTN = os.environ.get('DEMO_OUT', 'fig_thesis_pipeline_demo')
LES = ['MA', 'HE', 'EX', 'SE']; COL = {'MA': '#FF1744', 'HE': '#FF9100', 'EX': '#FFEA00', 'SE': '#00E5FF'}
GR = ['0 no DR', '1 mild', '2 moderate', '3 severe', '4 PDR']


def crop(arr, pm):
    m = arr[..., 0] > 15; ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    return arr[y0:y1, x0:x1], pm[:, y0:y1, x0:x1]


rows = sorted(glob.glob(f'{D}/g[0-4]_*.json'))
f, ax = plt.subplots(len(rows), 4, figsize=(15, 3.6 * len(rows)), gridspec_kw=dict(width_ratios=[1, 1, 0.8, 1.15], wspace=0.42, hspace=0.3))
for r, jf in enumerate(rows):
    J = json.load(open(jf)); Z = np.load(jf[:-5] + '.npz'); true = int(os.path.basename(jf)[1]); arr, pm = crop(Z['arr'], Z['pm'].astype(np.float32))
    a = ax[r, 0]; a.imshow(arr); a.axis('off'); a.set_title(f"Input: DDR test {J['image']}\nreference grade {GR[true]}", fontsize=9)
    a = ax[r, 1]; a.imshow(arr); a.axis('off'); cnt = {}
    for k, l in enumerate(LES):
        lab, n = label(pm[k] > 0.5); cnt[l] = n
        for sl in find_objects(lab):
            if sl is None: continue
            y, x, h, w = sl[0].start, sl[1].start, sl[0].stop - sl[0].start, sl[1].stop - sl[1].start; p = 3
            a.add_patch(Rectangle((x - p, y - p), w + 2 * p, h + 2 * p, fill=False, ec=COL[l], lw=0.8))
            if l != 'MA' and w * h >= 900 or (l == 'MA' and n <= 12):
                a.text(x - p, y - p, l, fontsize=4.5, weight='bold', va='bottom', bbox=dict(boxstyle='square,pad=0.05', fc=COL[l], ec='none'), clip_on=True)
    a.set_title('Lesions: ' + ', '.join(f'{l} {cnt[l]}' for l in LES) + ' components', fontsize=9)
    a = ax[r, 2]; im = a.imshow(Z['thick'], cmap='turbo', vmin=200, vmax=420); a.axis('off'); plt.colorbar(im, ax=a, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
    a.set_title(f"FundusThick thickness (µm)\nCST {J['oct']['ft_cst']:.0f} µm, P(IRF) {J['oct']['ft_irf']:.2f}", fontsize=9)
    a = ax[r, 3]; yy = np.arange(5); gi = np.array(J['image_only_probs']); p = np.array(J['grade_probs'])
    a.barh(yy - 0.2, gi, 0.38, color='#B8B6AD', label='image branch only'); a.barh(yy + 0.2, p, 0.38, color='#2563EB', label='final fusion (image + lesions + OCT)')
    a.set_yticks(yy); a.set_yticklabels(GR, fontsize=8); a.invert_yaxis(); a.set_xlim(0, 1); a.tick_params(labelsize=7); a.legend(fontsize=6.5, loc='center right', frameon=True, framealpha=0.9)
    ok = 'correct' if J['grade'] == true else 'wrong'
    a.set_title(f"Prediction: {GR[J['grade']]} ({ok}), confidence {J['confidence']:.2f}\n-> {J['decision']} (threshold {J['referral_threshold']:.2f})", fontsize=9,
                color='#059669' if J['decision'].startswith('auto') else '#DC2626')
for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'{OUTN}.{e}'), dpi=170, bbox_inches='tight')
print(len(rows), 'rows')
