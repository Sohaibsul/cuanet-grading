"""Paper 3 system figure (2026-12-01), same visual language as Paper 2 (make_arch2 helpers). Real example: DDR test image (grade 2),
image-branch probabilities (cnnv10_ens2), Stage B lesion evidence (v8ens6, 44 features) and FundusThick red-channel thickness map
(odf_ebrx 5 folds; its disc mean reproduces ft_ddr_red.csv ft_cst exactly). Writes fig_p3_arch.{pdf,png}."""
import os, sys
import numpy as np
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/reports/paper_figs')
from make_arch2 import card, pill, slab, arrow, zarrow, img, canvas, tint, INK, MUTED, PAL  # noqa: E402
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle  # noqa: E402
from PIL import Image  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__)); A = np.load(os.path.join(HERE, 'p3_arch_assets.npz'), allow_pickle=True)
C_IMG, C_LES, C_OCT, C_FUS, SEG = '#7C3AED', '#DB2777', '#2563EB', '#7C3AED', PAL['trn']


def crop(a):
    m = a[..., 0] > 15; ys, xs = np.nonzero(m); c = a[ys.min():ys.max(), xs.min():xs.max()]
    h, w = c.shape[:2]; s = max(h, w); o = np.zeros((s, s, 3), np.uint8); o[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return np.array(Image.fromarray(o).resize((600, 600), Image.LANCZOS))


def main():
    W, H = 170, 100; f, ax = canvas(W, H)
    ax.add_patch(Rectangle((0, H - 6.2), 1.0, 4.6, fc=C_FUS, ec='none'))
    ax.text(2.2, H - 3.9, 'Paper 3', fontsize=12.5, weight='bold', color=C_FUS, va='center')
    ax.text(18, H - 3.9, 'DR grading that fuses a CNN with lesion evidence and OCT knowledge transferred from infrared imaging', fontsize=9.5, color=INK, va='center')
    im = crop(A['img'])
    # ---------------- card 1: three evidence sources
    card(ax, 2, 46, 166, 46, 'Three evidence sources from one colour fundus image (all networks frozen)', C_FUS, tag='INPUT → EVIDENCE')
    img(ax, im, 4, 58, 22, 22, ec=C_FUS, lw=1.2, cap='colour fundus image\n(DDR test, grade 2)')
    # row A: image branch
    ya = 77
    ax.text(31, ya + 7.6, 'A · image branch', fontsize=7.2, weight='bold', color=C_IMG, va='center')
    for b in [(31, ya - 4.5, 2.6, 10), (35.5, ya - 3.5, 2.6, 8), (40, ya - 2.5, 2.6, 6), (44.5, ya - 1.8, 2.6, 4.6)]: slab(ax, *b, color=SEG)
    ax.text(57, ya + 0.6, 'ConvNeXt-S, 2 seeds\nretina crop 800 → 768, h-flip TTA', fontsize=6.0, color=MUTED, va='center', linespacing=1.3)
    p = A['probs']; xs = np.linspace(84, 96, 5); cols = ['#94A3B8', '#FACC15', '#FB923C', '#EF4444', '#991B1B']
    ax.bar(xs, p * 9, width=2.0, bottom=ya - 4.5, color=cols, zorder=3)
    for k, x in enumerate(xs): ax.text(x, ya - 5.6, str(k), ha='center', va='top', fontsize=5.8, color=MUTED)
    ax.text(90, ya + 6.2, 'grade probabilities p', ha='center', fontsize=6.3, color=INK)
    arrow(ax, (48, ya), (55.5, ya), c=SEG); arrow(ax, (78, ya), (82.5, ya), c=C_IMG)
    # row B: lesion evidence
    yl = 64
    ax.text(31, yl + 6.6, 'B · lesion evidence (Paper 2 segmentation, frozen)', fontsize=7.2, weight='bold', color=C_LES, va='center')
    pill(ax, 31, yl - 3.5, 24, 7.5, 'lesion maps MA · HE · EX · SE\n3-seed ensemble + vessel net', C_LES, fs=6.0)
    ev = A['ev'].astype(np.float32); evn = np.argsort(np.argsort(ev)) / max(len(ev) - 1, 1)
    ax.imshow(evn[None, :], extent=(60, 100, yl - 1.3, yl + 1.3), cmap='RdPu', aspect='auto', zorder=3)
    ax.add_patch(Rectangle((60, yl - 1.3), 40, 2.6, fc='none', ec='#CBD5E1', lw=0.6, zorder=4))
    u = 40 / 44
    for x0, x1, t in ((60, 60 + 28 * u, 'lesion size · count · confidence'), (60 + 28 * u, 60 + 40 * u, 'uncertainty'), (60 + 40 * u, 100, 'vessel')):
        ax.plot([x0 + 0.2, x1 - 0.2], [yl - 2.3, yl - 2.3], color=C_LES, lw=0.8); ax.text((x0 + x1) / 2, yl - 3.0, t, ha='center', va='top', fontsize=5.3, color=MUTED)
    ax.text(80, yl + 2.6, 'x_lesion: 44 features (28 + 12 + 4)', ha='center', fontsize=6.3, color=INK)
    arrow(ax, (55, yl), (60, yl), c=C_LES)
    # row C: OCT transfer
    yo = 51.5
    ax.text(31, yo + 6.9, 'C · OCT knowledge transfer (Paper 1 FundusThick, frozen)', fontsize=7.2, weight='bold', color=C_OCT, va='center')
    pill(ax, 31, yo - 3.8, 24, 8, 'central 30°, red channel,\nintensity matched to OLIVES IR', C_OCT, fs=6.0)
    img(ax, A['ir'], 58, yo - 4, 8, 8, cmap='gray', ec=C_OCT, cap='IR-like')
    pill(ax, 69, yo - 3, 15, 6, 'FundusThick U-Net\n5 fold models', C_OCT, fs=5.9)
    t = A['thick']; img(ax, t, 87, yo - 4, 8, 8, cmap='turbo', vmin=200, vmax=400, ec=C_OCT, interp='bicubic', cap='thickness (µm)')
    ftc = [str(c) for c in A['ftcols']]; fv = dict(zip(ftc, A['ft']))
    ax.text(98, yo + 1.4, f"x_OCT: 8 features\nCST {fv['ft_cst']:.0f} µm, mean, p95, inner ring,\nσ, DRT / IRF prob., fold spread", fontsize=5.9, color=INK, va='center', linespacing=1.3)
    arrow(ax, (55, yo), (58, yo), c=C_OCT); arrow(ax, (66, yo), (69, yo), c=C_OCT); arrow(ax, (84, yo), (87, yo), c=C_OCT)
    # input fan-out
    for y in (ya, yl, yo): zarrow(ax, (26, 69), (31 if y != ya else 31, y), c=C_FUS, xm=28.5)
    # bus to fusion
    for (x, y, c) in ((97.5, ya - 0.5, C_IMG), (100, yl, C_LES), (129, yo - 2.5, C_OCT)):
        pass
    # ---------------- card 2: fusion and decision
    card(ax, 2, 6, 166, 34, 'Fusion, grading and referral (fitted on the DDR validation split only; test scored once)', C_FUS, tag='DECISION')
    pill(ax, 8, 19, 62, 12, 'evidence fusion (multinomial logistic, L2 by 5-fold CV log-loss)\n'
         'P(grade) = softmax( log p / T + b + W_L · x_lesion + W_O · x_OCT )\n'
         'M1: image + calibration   ·   M2: + lesion   ·   M2+OCT: + OCT (final)', C_FUS, fs=6.4, bold=False, fill=0.12)
    from matplotlib.path import Path
    from matplotlib.patches import FancyArrowPatch
    def parrow(pts, c):
        ax.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle='-|>,head_width=0.32,head_length=0.55', color=c, lw=1.1, zorder=1.5, mutation_scale=10, joinstyle='round'))
    parrow([(98, ya), (108, ya), (108, 44.8), (20, 44.8), (20, 31)], C_IMG)
    parrow([(100, yl), (104, yl), (104, 43.3), (39, 43.3), (39, 31)], C_LES)
    parrow([(124, yo - 3.5), (124, 41.8), (58, 41.8), (58, 31)], C_OCT)
    pill(ax, 76, 21, 22, 8, 'grade 0–4\n(argmax)', PAL['out'], fs=7, bold=True, fill=0.2)
    pill(ax, 104, 21, 18, 8, 'confidence\n(top probability)', C_FUS, fs=6.3)
    pill(ax, 128, 25, 37, 6.5, '80 % most confident: automatic grade', PAL['out'], fs=6.5, bold=True, fill=0.2)
    pill(ax, 128, 16.5, 37, 6.5, '20 % least confident: refer', '#DC2626', fs=6.5, bold=True, fill=0.12)
    arrow(ax, (70, 25), (76, 25), c=C_FUS); arrow(ax, (98, 25), (104, 25), c=C_FUS)
    zarrow(ax, (122, 26), (128, 28.2), c=PAL['out']); zarrow(ax, (122, 24), (128, 19.7), c='#DC2626')
    ax.text(85, 11.6, 'evaluation: DDR test (leakage-free 3,630 and official 3,759)   ·   zero-shot external: IDRiD grading (103), Messidor-2 (1,744)'
            '   ·   DME signal check: IDRiD (103)', ha='center', fontsize=6.3, color=INK)
    ax.text(85, 8.3, 'no external labels are used for training, fitting or calibration', ha='center', fontsize=6.0, color=MUTED, style='italic')
    ax.text(2, 1.6, f'Example: DDR test image {A["name"]} (grade 2). Thickness map = mean of the 5 FundusThick fold models on the IR-like red-channel crop. '
            'Evidence strip = within-image rank of the 44 features (display only).', fontsize=5.9, color=MUTED)
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_p3_arch.{e}'), dpi=300)
    print('saved')


if __name__ == '__main__':
    main()
