"""Paper 3 system figure v2 (2026-12-01): clean three-lane layout. Frozen modules from Paper 1 (FundusThick) and Paper 2 (lesion
segmentation) feed an evidence-fusion grader (this work). Real example: DDR test image (grade 2); image-branch probabilities
(cnnv10_ens2), lesion evidence (v8ens6, 44 features), FundusThick red-channel thickness map (5 folds; disc mean = ft_ddr_red.csv ft_cst).
Writes fig_p3_arch.{pdf,png}."""
import os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/reports/paper_figs')
from make_arch2 import pill, arrow, img, canvas, tint, INK, MUTED, PAL  # noqa: E402
from matplotlib.patches import Rectangle, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__)); A = np.load(os.path.join(HERE, 'p3_arch_assets.npz'), allow_pickle=True)
CI, CL, CO, CF, OK, RF = '#EA580C', '#DB2777', '#2563EB', '#7C3AED', '#059669', '#DC2626'


def crop(a):
    m = a[..., 0] > 15; ys, xs = np.nonzero(m); c = a[ys.min():ys.max(), xs.min():xs.max()]
    h, w = c.shape[:2]; s = max(h, w); o = np.zeros((s, s, 3), np.uint8); o[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return np.array(Image.fromarray(o).resize((600, 600), Image.LANCZOS))


def lane(ax, y, h, color, title, tag):
    ax.add_patch(FancyBboxPatch((31, y), 90, h, boxstyle='round,pad=0,rounding_size=1.2', fc=tint(color, 0.06), ec=tint(color, 0.55), lw=0.9, zorder=0.5))
    ax.text(32.5, y + h - 1.9, title, fontsize=7.0, weight='bold', color=color, va='center')
    ax.text(119.5, y + h - 1.9, tag, fontsize=6.0, color=color, va='center', ha='right', style='italic')


def main():
    W, H = 170, 84; f, ax = canvas(W, H)
    ax.add_patch(Rectangle((0, H - 6.2), 1.0, 4.6, fc=CF, ec='none'))
    ax.text(2.2, H - 3.9, 'This work', fontsize=12.5, weight='bold', color=CF, va='center')
    ax.text(18, H - 3.9, 'DR grading by fusing image, lesion and OCT-derived evidence from one colour fundus photograph', fontsize=9.5, color=INK, va='center')
    # input
    img(ax, crop(A['img']), 3, 37, 24, 24, ec=CF, lw=1.2, cap='colour fundus image')
    ax.plot([27, 28.5], [49, 49], color=CF, lw=1.1); ax.plot([28.5, 28.5], [29.5, 68.5], color=CF, lw=1.1)
    for y in (68.5, 49, 29.5): arrow(ax, (28.5, y), (31, y), c=CF)
    # lane A: image branch
    lane(ax, 61, 15, CI, 'A · image branch', 'trained in this work (DDR)')
    pill(ax, 34, 63.5, 30, 7, 'ConvNeXt-S, 2 seeds\n768 px retina crop, flip TTA', CI, fs=6.2)
    p = A['probs']; xs = np.linspace(76, 96, 5); cols = ['#94A3B8', '#FACC15', '#FB923C', '#EF4444', '#991B1B']
    ax.bar(xs, p * 8, width=3.2, bottom=64, color=cols, zorder=3); ax.plot([73.5, 98.5], [64, 64], color='#CBD5E1', lw=0.6, zorder=2)
    for k, x in enumerate(xs): ax.text(x, 63.3, str(k), ha='center', va='top', fontsize=5.8, color=MUTED)
    ax.text(103, 67, 'grade\nprobabilities p', fontsize=6.2, color=INK, va='center', linespacing=1.3)
    arrow(ax, (64, 67), (72, 67), c=CI)
    # lane B: lesion evidence
    lane(ax, 41.5, 15, CL, 'B · lesion evidence', 'frozen lesion module')
    pill(ax, 34, 44, 30, 7, 'lesion segmentation MA · HE · EX · SE\n3 seeds + vessel network', CL, fs=6.0)
    ev = A['ev'].astype(np.float32); evn = np.argsort(np.argsort(ev)) / max(len(ev) - 1, 1); x0, x1 = 72, 104; u = (x1 - x0) / 44
    ax.imshow(evn[None, :], extent=(x0, x1, 47, 50), cmap='RdPu', aspect='auto', zorder=3)
    ax.add_patch(Rectangle((x0, 47), x1 - x0, 3, fc='none', ec='#CBD5E1', lw=0.6, zorder=4))
    for a, b, t in ((x0, x0 + 28 * u, 'size · count · confidence'), (x0 + 28 * u, x0 + 40 * u, 'uncertainty'), (x0 + 40 * u, x1, 'vessel')):
        ax.plot([a + 0.25, b - 0.25], [46, 46], color=CL, lw=0.8); ax.text((a + b) / 2, 45.2, t, ha='center', va='top', fontsize=5.2, color=MUTED)
    ax.text((x0 + x1) / 2, 51.2, '44 lesion features', ha='center', fontsize=6.2, color=INK)
    arrow(ax, (64, 47.5), (72, 47.5), c=CL)
    # lane C: OCT transfer
    lane(ax, 22, 15, CO, 'C · OCT-derived evidence', 'frozen FundusThick module')
    pill(ax, 34, 24.5, 21, 7, 'central 30°, red channel\nIR intensity matching', CO, fs=5.9)
    img(ax, A['ir'], 58, 24, 8, 8, cmap='gray', ec=CO)
    pill(ax, 69, 25, 15, 6, 'FundusThick\n5 fold models', CO, fs=6.0)
    img(ax, A['thick'], 87, 24, 8, 8, cmap='turbo', vmin=200, vmax=400, ec=CO, interp='bicubic')
    fv = dict(zip([str(c) for c in A['ftcols']], A['ft']))
    ax.text(103, 28, f"8 OCT features\n(CST {fv['ft_cst']:.0f} µm, …)", fontsize=6.2, color=INK, va='center', linespacing=1.3)
    arrow(ax, (55, 28), (58, 28), c=CO); arrow(ax, (66, 28), (69, 28), c=CO); arrow(ax, (84, 28), (87, 28), c=CO)
    for y, c in ((67, CI), (47.5, CL), (28, CO)): arrow(ax, (121, y), (126, y), c=c)
    # fusion (this work)
    ax.add_patch(FancyBboxPatch((126, 22), 19, 54, boxstyle='round,pad=0,rounding_size=1.2', fc=tint(CF, 0.12), ec=CF, lw=1.1, zorder=2))
    ax.text(135.5, 72.5, 'evidence\nfusion', ha='center', va='center', fontsize=8.0, weight='bold', color=CF, zorder=3, linespacing=1.2)
    ax.text(135.5, 55, 'P(grade) =\nsoftmax(\nlog p / T\n+ b\n+ W_L · x_lesion\n+ W_O · x_OCT )', ha='center', va='center', fontsize=6.2, color=INK, zorder=3, linespacing=1.35)
    ax.text(135.5, 36.5, 'multinomial\nlogistic, L2\nfitted on DDR\nvalidation only', ha='center', va='center', fontsize=5.8, color=MUTED, zorder=3, linespacing=1.3)
    ax.text(135.5, 25.5, '★ this work', ha='center', va='center', fontsize=6.4, color=CF, weight='bold', zorder=3)
    # outputs
    pill(ax, 149, 60, 18, 9, 'DR grade\n0 – 4', OK, fs=7.5, bold=True, fill=0.2)
    pill(ax, 149, 45.5, 18, 8, 'confidence\n(top probability)', CF, fs=6.2)
    pill(ax, 149, 24, 8.5, 12, 'top\n80 %\n\nauto-\ngrade', OK, fs=5.9, bold=True, fill=0.2)
    pill(ax, 158.5, 24, 8.5, 12, 'bottom\n20 %\n\nrefer', RF, fs=5.9, bold=True, fill=0.12)
    arrow(ax, (145, 64.5), (149, 64.5), c=CF); arrow(ax, (158, 60), (158, 53.5), c=CF)
    arrow(ax, (153.25, 45.5), (153.25, 36), c=OK); arrow(ax, (162.75, 45.5), (162.75, 36), c=RF)
    # evaluation strip
    ax.add_patch(FancyBboxPatch((3, 10), 164, 6.5, boxstyle='round,pad=0,rounding_size=1.0', fc='#F8FAFC', ec='#CBD5E1', lw=0.7, zorder=0.5))
    ax.text(5, 13.25, 'Evaluation', fontsize=7.0, weight='bold', color=INK, va='center')
    ax.text(20, 13.25, 'DDR test (3,630, leakage-free)  ·  zero-shot external: Messidor-2 (1,744), IDRiD (103)  ·  DME check: IDRiD (103)  ·  '
            'ablation: M1 image only, M2 + lesion, M2+OCT (final)', fontsize=6.2, color=INK, va='center')
    ax.text(3, 5.5, f'Example: DDR test image {A["name"]} (grade 2). Thickness map: mean of the 5 FundusThick fold models. Lesion strip: '
            'within-image rank of the 44 features (display only). No external labels are used for training, fitting or calibration.', fontsize=5.8, color=MUTED)
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_p3_arch.{e}'), dpi=300, bbox_inches='tight', pad_inches=0.05)
    print('saved')


if __name__ == '__main__':
    main()
