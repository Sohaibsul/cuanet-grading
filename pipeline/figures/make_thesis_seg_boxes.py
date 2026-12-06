"""Thesis figure (T-E1, pre-registered 2026-12-06): PoSh-Net segmentation of IDRiD test image 59 (three-seed maps, threshold 0.5)
with one labelled bounding box per predicted connected component (MA/HE/EX/SE) and dashed boxes for the annotated components.
Left: whole image with predicted boxes; right: 2x2 zooms (window with most annotated pixels of each lesion) with predicted and
annotated boxes. Source: papers/p2/figs/posh_arch_assets.npz (same maps as Paper 2 Fig. 3). Writes fig_thesis_seg_boxes.{pdf,png}."""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import label, find_objects
HERE = os.path.dirname(os.path.abspath(__file__))
A = np.load('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/papers/p2/figs/posh_arch_assets.npz')
LES = ['MA', 'HE', 'EX', 'SE']; COL = {'MA': '#FF1744', 'HE': '#FF9100', 'EX': '#FFEA00', 'SE': '#00E5FF'}
img = A['img']; gt = A['gt']; fin = A['fin'].astype(np.float32); H, W = img.shape[:2]


def boxes(mask, min_px=1):
    lab, n = label(mask); out = []
    for k, sl in enumerate(find_objects(lab)):
        if sl is None or (lab[sl] == k + 1).sum() < min_px: continue
        out.append((sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start))
    return out


def draw(ax, bxs, c, lab=None, ls='-', lw=1.2, pad=2, fs=5):
    for x, y, w, h in bxs:
        ax.add_patch(Rectangle((x - pad, y - pad), w + 2 * pad, h + 2 * pad, fill=False, ec=c, lw=lw, ls=ls))
        if lab: ax.text(x - pad, y - pad - 1, lab, color='black', fontsize=fs, weight='bold', va='bottom', ha='left',
                        bbox=dict(boxstyle='square,pad=0.08', fc=c, ec='none'), clip_on=True)


f = plt.figure(figsize=(13, 5.6)); g = f.add_gridspec(2, 4, width_ratios=[1.55, 1.55, 1, 1], wspace=0.04, hspace=0.12)
ax = f.add_subplot(g[:, :2]); ax.imshow(img); ax.axis('off')
counts = {}
for k, l in enumerate(LES):
    pb = boxes(fin[k] > 0.5); counts[l] = (len(pb), len(boxes(gt[k])))
    big = [b for b in pb if l != 'MA' and b[2] * b[3] >= {'HE': 900, 'EX': 2500, 'SE': 300}[l]]
    draw(ax, pb, COL[l], None, lw=0.9, pad=3); draw(ax, big, COL[l], l, lw=0.9, pad=3, fs=6)
ax.set_title('PoSh-Net prediction on IDRiD test image 59 (one box per predicted lesion component)', fontsize=10)
f.text(0.55, 0.06, 'Zooms: coloured = predicted component, white dashed = annotated component', fontsize=8)
for k, l in enumerate(LES):
    ax.plot([], [], color=COL[l], lw=3, label=f'{l}: {counts[l][0]} predicted / {counts[l][1]} annotated components')
ax.legend(loc='lower left', fontsize=7.5, framealpha=0.85)
for k, l in enumerate(LES):
    s = 160 if l == 'MA' else 420; m = gt[k].astype(np.float32); best, by, bx = -1, 0, 0
    for y in range(0, H - s, s // 4):
        for x in range(0, W - s, s // 4):
            v = m[y:y + s, x:x + s].sum()
            if v > best: best, by, bx = v, y, x
    a = f.add_subplot(g[k // 2, 2 + k % 2]); a.imshow(img[by:by + s, bx:bx + s]); a.axis('off')
    pb = boxes(fin[k][by:by + s, bx:bx + s] > 0.5)
    gb = [(x, y, w, h) for x, y, w, h in boxes(gt[k][by:by + s, bx:bx + s])]
    draw(a, gb, 'white', None, ls='--', lw=0.9, pad=2); draw(a, pb, COL[l], None, lw=1.1, pad=2)
    draw(a, [b for b in pb if l == 'MA' or b[2] * b[3] >= 400], COL[l], l, lw=1.1, pad=2, fs=5.5)
    a.set_title(f'{l}: zoom', fontsize=9, color='black')
for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_thesis_seg_boxes.{e}'), dpi=220, bbox_inches='tight')
print(counts)
