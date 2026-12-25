"""Paper architecture figures, v2 design (2026-10-28): card layout, pseudo-3D network blocks, real best-case examples with colour lesion
overlays (assets2.npz from make_assets2.py). Writes fig_paper1_arch.{pdf,png} and fig_paper2_arch.{pdf,png} (300 dpi)."""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle
from matplotlib.colors import to_rgb
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); A = np.load(os.path.join(HERE, 'assets2.npz'), allow_pickle=True)
NAME_A, NAME_B = 'FundusThick', 'PBR-Net'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42})
INK, MUTED = '#1E293B', '#64748B'
PAL = dict(a='#2563EB', b='#DB2777', c='#7C3AED', train='#94A3B8', out='#059669', frz='#0EA5E9', trn='#F97316')
LES = {'MA': '#EF233C', 'HE': '#FB8500', 'EX': '#FFD60A', 'SE': '#00B4D8'}


def tint(c, a):                                     # mix colour with white
    r = np.array(to_rgb(c)); return tuple(1 - a * (1 - r))


def card(ax, x, y, w, h, title, color, tag=None, dashed=False):
    ax.add_patch(FancyBboxPatch((x + 0.5, y - 0.5), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='#E2E8F0', ec='none', zorder=0))     # shadow
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='white', ec=tint(color, 0.55), lw=1.0, ls='--' if dashed else '-', zorder=0.5))
    ax.add_patch(FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle='round,pad=0,rounding_size=1.6', fc=tint(color, 0.12), ec='none', zorder=0.6))
    if tag:
        ax.add_patch(FancyBboxPatch((x + 1.2, y + h - 3.3), len(tag) * 1.15 + 1.6, 2.4, boxstyle='round,pad=0,rounding_size=1.1', fc=color, ec='none', zorder=1))
        ax.text(x + 2.0, y + h - 2.1, tag, color='white', fontsize=6.6, weight='bold', va='center', zorder=2); tx = x + 3.4 + len(tag) * 1.15
    else: tx = x + 1.5
    ax.text(tx, y + h - 2.1, title, color=INK, fontsize=8.2, weight='bold', va='center', zorder=2)


def pill(ax, x, y, w, h, text, color, fs=6.6, bold=False, fill=0.14, tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc=tint(color, fill), ec=color, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc or INK, weight='bold' if bold else 'normal', zorder=3, linespacing=1.3)


def slab(ax, x, y, w, h, color, d=1.6):           # pseudo-3D feature map block
    c = to_rgb(color)
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], fc=tint(color, 0.45), ec=color, lw=0.6, zorder=2))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], fc=tint(color, 0.75), ec=color, lw=0.6, zorder=2))
    ax.add_patch(Rectangle((x, y), w, h, fc=tint(color, 0.3), ec=color, lw=0.7, zorder=2.1))


def arrow(ax, p, q, c=MUTED, lw=1.1, ls='-', rad=0.0, z=1.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>,head_width=0.32,head_length=0.55', color=c, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}',
                                 shrinkA=0, shrinkB=0, zorder=z, mutation_scale=10))


def zarrow(ax, p, q, c=MUTED, lw=1.1, ls='-', xm=None, z=1.5, **kw):
    """Orthogonal elbow arrow: horizontal from p to x = xm, vertical to q's height, horizontal into q."""
    from matplotlib.path import Path
    xm = (p[0] + q[0]) / 2 if xm is None else xm
    ax.add_patch(FancyArrowPatch(path=Path([p, (xm, p[1]), (xm, q[1]), q]), arrowstyle='-|>,head_width=0.32,head_length=0.55', color=c, lw=lw, ls=ls,
                                 zorder=z, mutation_scale=10, joinstyle='round', capstyle='round'))


def img(ax, a, x, y, w, h, cmap=None, vmin=None, vmax=None, ec='#CBD5E1', cap=None, interp='bilinear', capc=INK, lw=0.8):
    ax.imshow(a, extent=(x, x + w, y, y + h), cmap=cmap, vmin=vmin, vmax=vmax, zorder=3, interpolation=interp, aspect='auto')
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.25', fc='none', ec=ec, lw=lw, zorder=4))
    if cap: ax.text(x + w / 2, y - 0.9, cap, ha='center', va='top', fontsize=6.5, color=capc, zorder=4, linespacing=1.2)


def overlay(rgb, masks, alpha=0.55, contour=True):
    o = rgb.astype(np.float32) / 255
    for m, c in masks:
        col = np.array(to_rgb(c)); o[m] = (1 - alpha) * o[m] + alpha * col
        if contour: e = m & ~ndimage.binary_erosion(m, iterations=2); o[e] = col
    return np.clip(o, 0, 1)


def canvas(W, H):
    f = plt.figure(figsize=(W / 14.0, H / 14.0)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); return f, ax


def brighten(a, g=1.25):
    return np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------------------------------------------
def fig_a():
    W, H = 160, 84; f, ax = canvas(W, H)
    ax.add_patch(Rectangle((0, H - 6.2), 1.0, 4.6, fc=PAL['a'], ec='none')); ax.text(2.2, H - 3.9, NAME_A, fontsize=12.5, weight='bold', color=PAL['a'], va='center')
    ax.text(2.2 + len(NAME_A) * 1.85, H - 3.9, 'OCT-distilled retinal thickness and DME from a single infrared fundus image', fontsize=9.5, color=INK, va='center')
    # training-only OCT supervision
    card(ax, 2, 56, 156, 20, 'OCT supervision (training only, not needed at test time)', PAL['train'], tag='TRAIN', dashed=True)
    img(ax, A['a_bscan'], 4.5, 59, 17, 12, cmap='gray', cap='OCT volume (B-scan)')
    pill(ax, 25, 62.5, 15, 5.5, 'ILM–RPE layer\nsegmentation', PAL['train'])
    t = A['a_target']; ok = np.isfinite(t); ys, xs = np.nonzero(ok); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tc = np.ma.masked_invalid(t[y0:y1, x0:x1]); vmin, vmax = 200, 500
    img(ax, tc, 44, 59, 12, 12, cmap='turbo', vmin=vmin, vmax=vmax, cap='thickness target (µm)', interp='bicubic')
    pill(ax, 60, 62.5, 23, 5.5, 'grader B-scan labels\n9 OCT biomarkers (DRT/ME, IRF …)', PAL['train'], fs=6.3)
    pill(ax, 87, 61, 32, 8.5, 'OCT ↔ IR contrastive alignment\nSigLIP · OCTCube-M (608 M params)\nlast blocks fine-tuned', PAL['train'], fs=6.3)
    pill(ax, 123, 61, 32, 8.5, 'losses\nheteroscedastic NLL + SSIM (map)\nline-pooled BCE (biomarkers)', PAL['train'], fs=6.3)
    arrow(ax, (21.5, 65.2), (25, 65.2)); arrow(ax, (40, 65.2), (44, 65.2))
    # input
    card(ax, 2, 6, 25, 47, 'Input', PAL['a'], tag='TEST')
    img(ax, A['a_ir'], 4, 21, 21, 21, ec=PAL['a'], lw=1.2, cap='infrared fundus image\n(the only input)')
    ax.text(14.5, 11.5, 'no OCT, no dilation\nat test time', ha='center', fontsize=6.6, color=MUTED, style='italic')
    # encoders + U-Net card
    card(ax, 30, 6, 74, 47, 'Thickness network (× 5 ensemble members)', PAL['a'])
    for k, (nm, sub) in enumerate((('OCTCube-IR', 'OCT-aligned · ours'), ('RETFound-Green', 'retinal FM'), ('DINOv2-L', 'natural-image FM'))):
        pill(ax, 32.5, 41.5 - k * 4.4, 25, 3.5, f'{nm}  ·  {sub}', PAL['frz'], fs=6.1, fill=0.12)
    ax.text(45, 46.2, '❄ frozen foundation encoder', ha='center', fontsize=6.4, color=PAL['frz'], weight='bold')
    img(ax, A['a_tokpca'], 61, 36.5, 8.5, 8.5, interp='nearest', ec=PAL['frz'], cap='14 × 14 tokens')
    arrow(ax, (57.5, 40.7), (61, 40.7), c=PAL['frz'])
    pill(ax, 72.5, 38.5, 11, 4.5, 'LN + Linear\n1024 → 128', PAL['frz'], fs=5.8, fill=0.12)
    arrow(ax, (69.5, 40.7), (72.5, 40.7), c=PAL['frz'])
    # U-Net slabs
    enc = [(33, 11, 3.0, 17), (38, 13, 3.0, 13), (43, 15, 3.0, 9), (48, 16.5, 3.0, 6)]
    dec = [(60, 16.5, 3.0, 6), (65, 15, 3.0, 9), (70, 13, 3.0, 13), (75, 11, 3.0, 17)]
    for b in enc + dec: slab(ax, *b, color=PAL['trn'])
    for (x, y, w, h), (x2, y2, w2, h2) in zip(enc[:3], dec[::-1][:3]):
        yy = y + h + 2.6; ax.plot([x + w / 2 + 0.8, x + w / 2 + 0.8, x2 + w2 / 2 + 0.8], [y + h + 1.6, yy, yy], color='#CBD5E1', lw=0.8, zorder=1)
        arrow(ax, (x2 + w2 / 2 + 0.8, yy), (x2 + w2 / 2 + 0.8, y2 + h2 + 1.6), c='#CBD5E1', lw=0.8)
    arrow(ax, (52.5, 19.5), (59.5, 19.5), c=PAL['trn'])
    arrow(ax, (78, 38.5), (62.3, 24.3), c=PAL['frz'], lw=1.3, rad=0.15); ax.text(80.6, 31.5, 'fused at\n1/16 scale', fontsize=6.0, color=PAL['frz'], ha='center')
    ax.text(42.5, 8.2, 'EfficientNet-B0 + CBAM encoder', ha='center', fontsize=6.4, color=MUTED); ax.text(69.5, 8.2, 'decoder', ha='center', fontsize=6.4, color=MUTED)
    zarrow(ax, (25, 31.5), (32.5, 38), c=PAL['a'], xm=28.5); zarrow(ax, (25, 31.5), (33, 22), c=PAL['a'], xm=28.5)
    # heads
    pc = A['a_pred'][y0:y1, x0:x1]
    img(ax, pc, 86, 30, 14, 14, cmap='turbo', vmin=vmin, vmax=vmax, ec=PAL['out'], lw=1.2, cap=f'predicted map μ\n(MAE {A["a_mae"]:.0f} µm)', interp='bicubic')
    pill(ax, 86, 18.5, 14, 4, 'uncertainty σ', PAL['out'], fs=6.2); pill(ax, 86, 11, 14, 5.5, '9 biomarker\nprobabilities', PAL['out'], fs=6.2)
    zarrow(ax, (79.8, 25), (86, 34), c=PAL['trn'], xm=84.6); arrow(ax, (79.8, 21), (86, 21), c=PAL['trn']); zarrow(ax, (79.8, 17), (86, 14), c=PAL['trn'])
    # colour bar
    cb = np.linspace(vmin, vmax, 100)[None, :]; ax.imshow(cb, extent=(86, 100, 47.6, 48.6), cmap='turbo', aspect='auto', zorder=3)
    ax.text(86, 46.6, f'{vmin}', fontsize=5.6, color=MUTED, va='top'); ax.text(100, 46.6, f'{vmax} µm', fontsize=5.6, color=MUTED, va='top', ha='right')
    # read-out card
    card(ax, 107, 6, 51, 47, 'Read-out', PAL['c'])
    pill(ax, 109.5, 39, 46, 8, 'ensemble of 5 U-Nets (token source: none · OCTCube-IR ft\n· OCTCube-IR zero-shot · RETFound-Green · DINOv2-L)', PAL['c'], fs=6.1)
    pill(ax, 109.5, 30.5, 46, 6, 'CST = mean of the central 1 mm disc\nlinear calibration on validation folds', PAL['c'], fs=6.2)
    pill(ax, 109.5, 21, 46, 7, f'{NAME_A}+ head (ridge / logistic)\nIR embedding · CST · ring means · σ · biomarkers', PAL['c'], fs=6.2)
    zarrow(ax, (100, 37), (109.5, 43), c=PAL['out']); zarrow(ax, (100, 20.5), (109.5, 24.5), c=PAL['out'], xm=103.5); zarrow(ax, (100, 13.7), (109.5, 23), c=PAL['out'], xm=106)
    arrow(ax, (132.5, 39), (132.5, 36.5), c=PAL['c']); arrow(ax, (132.5, 30.5), (132.5, 28), c=PAL['c'])
    pill(ax, 109.5, 8.5, 22, 9.5, f'CST\n{A["a_cst"]:.0f} µm', PAL['out'], fs=8, bold=True, fill=0.2)
    pill(ax, 133.5, 8.5, 22, 9.5, 'DME\nCST ≥ 300 µm\n(probability)', PAL['out'], fs=7, bold=True, fill=0.2)
    arrow(ax, (120.5, 21), (120.5, 18), c=PAL['out']); arrow(ax, (144.5, 21), (144.5, 18), c=PAL['out'])
    from matplotlib.path import Path                                               # alignment -> OCTCube-IR encoder, routed through free space
    ax.add_patch(FancyArrowPatch(path=Path([(103, 61), (103, 54.6), (76, 54.6), (76, 46.7), (59, 46.7), (59, 43.3), (57.7, 43.3)]),
                                 arrowstyle='-|>,head_width=0.32,head_length=0.55', color=PAL['train'], lw=1.1, ls='--', zorder=1.5, mutation_scale=10))
    for bx, by in ((40, 68.6), (155, 69.6), (83.5, 43.2), (100, 22.7), (100, 16.7), (155.5, 47.2), (155.5, 28.2)):     # new in this work
        ax.add_patch(Circle((bx, by), 1.25, fc='white', ec='#DC2626', lw=0.9, zorder=6)); ax.text(bx, by - 0.05, '★', color='#DC2626', fontsize=7.5, ha='center', va='center', zorder=7)
    ax.text(2, 1.6, 'orange = trainable    blue = frozen    grey dashed = training only    green = outputs    example: one OLIVES test visit (out-of-fold)', fontsize=6.3, color=MUTED)
    ax.text(158, 1.6, '★ = new in this work   (base network: Ebrahimi et al. 2026 EfficientNet-B0/CBAM U-Net)', fontsize=6.3, color='#DC2626', ha='right', weight='bold')
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_paper1_arch.{e}'), dpi=300)
    plt.close(f)


# ------------------------------------------------------------------------------------------------------------------------------------
def fig_b():
    W, H = 160, 92; f, ax = canvas(W, H); T = A['thr']; CL = ['MA', 'HE', 'EX', 'SE']
    ax.add_patch(Rectangle((0, H - 6.2), 1.0, 4.6, fc=PAL['b'], ec='none')); ax.text(2.2, H - 3.9, NAME_B, fontsize=12.5, weight='bold', color=PAL['b'], va='center')
    ax.text(2.2 + len(NAME_B) * 1.85, H - 3.9, 'parametric blob rendering for microaneurysms and evidence-based DR grading with referral', fontsize=9.5, color=INK, va='center')
    im = brighten(A['b_img'], 1.15); P = A['b_prob']; G = A['b_gt'].astype(bool); h, w = im.shape[:2]; iw, ih = 27, 27 * h / w
    pred = overlay(im, [(ndimage.binary_dilation(P[i] >= T[i], iterations=2) if c == 'MA' else P[i] >= T[i], LES[c]) for i, c in enumerate(CL)], alpha=0.7)
    gt = overlay(im, [(ndimage.binary_dilation(G[i], iterations=2) if c == 'MA' else G[i], LES[c]) for i, c in enumerate(CL)], alpha=0.7)
    card(ax, 2, 40, 156, 44, 'Lesion segmentation with the parametric blob rendering (PBR) head', PAL['b'], tag='STAGE B')
    y1 = 59.5
    img(ax, im, 4, y1, iw, ih, ec=PAL['b'], lw=1.2, cap='fundus image (tiles 512)')
    enc = [(35, y1 - 0.5, 2.6, 19), (39.5, y1 + 1.5, 2.6, 15), (44, y1 + 3.5, 2.6, 11), (48.5, y1 + 5, 2.6, 8)]
    for b in enc: slab(ax, *b, color=PAL['trn'])
    ax.text(42, y1 - 2.6, 'SegFormer-B3 encoder + decoder', ha='center', fontsize=6.3, color=MUTED)
    slab(ax, 55, y1 + 1.5, 4.5, 15, PAL['trn']); None
    arrow(ax, (31, y1 + ih / 2), (35, y1 + ih / 2), c=PAL['b']); arrow(ax, (52, y1 + ih / 2), (55, y1 + ih / 2), c=PAL['trn'])
    img(ax, pred, 65, y1, iw, ih, ec=PAL['out'], lw=1.3, cap='predicted lesions (full image)')
    arrow(ax, (61, y1 + ih / 2), (65, y1 + ih / 2), c=PAL['trn'])
    zy, zx, S = A['b_zoom']; ax.add_patch(Rectangle((65 + zx / w * iw, y1 + (h - zy - S) / h * ih), S / w * iw, S / h * ih, fc='none', ec='white', lw=1.0, zorder=5))
    gw = 21; img(ax, gt, 95, y1 + ih - gw * h / w, gw, gw * h / w, ec='#CBD5E1', cap='ground truth', capc=MUTED)
    dc = A['b_dice']; ax.text(105.5, y1 + ih - gw * h / w - 3.4, 'full-image Dice: ' + ' · '.join(f'{c} {100 * d:.0f}' for c, d in zip(CL, dc)), ha='center', fontsize=5.8, color=MUTED, va='top')
    for k, c in enumerate(CL):
        ax.add_patch(Rectangle((94 + k * 6, 56.3), 1.5, 1.5, fc=LES[c], ec='none', zorder=3)); ax.text(96 + k * 6, 57.05, c, fontsize=6.3, va='center', color=INK)
    # PBR row (zoom on the densest MA window)
    zoom = brighten(A['b_img'][zy:zy + S, zx:zx + S], 1.3); heat = A['b_heat'][zy:zy + S, zx:zx + S]; rend = A['b_render'][zy:zy + S, zx:zx + S]
    hz = np.clip(heat / max(heat.max(), 1e-6), 0, 1) ** 0.6; hov = zoom.astype(np.float32) / 255 * (1 - 0.8 * hz[..., None]) + 0.8 * hz[..., None] * np.array(to_rgb('#FFEA00'))
    y2 = 43.5; z = 11.5
    pill(ax, 34, y2 + 2, 21, 7.5, 'PBR head\ncentre heat · sub-pixel offset\n· log-radius', PAL['b'], fs=6.0)
    arrow(ax, (59.5, y1 + 1.0), (52, y2 + 9.5), c=PAL['b'])
    img(ax, np.clip(hov, 0, 1), 60, y2, z, z, ec=PAL['b'], cap='centre heat (zoom)')
    bl = overlay(zoom, [(ndimage.binary_dilation(rend > 0.2, iterations=1), LES['MA'])], alpha=0.85, contour=False)
    img(ax, bl, 76, y2, z, z, ec=PAL['b'], cap='rendered MA blobs')
    arrow(ax, (55, y2 + 5.75), (60, y2 + 5.75), c=PAL['b']); arrow(ax, (71.5, y2 + 5.75), (76, y2 + 5.75), c=PAL['b'])
    pill(ax, 92, y2 + 1.5, 24, 8.5, 'MA = (1 − w)·p_seg + w·p_render\nw chosen on validation', PAL['b'], fs=6.1)
    arrow(ax, (87.5, y2 + 5.75), (92, y2 + 5.75), c=PAL['b'])
    fm = overlay(zoom, [(ndimage.binary_dilation(P[0][zy:zy + S, zx:zx + S] >= T[0], iterations=1), LES['MA'])], alpha=0.85, contour=False)
    img(ax, fm, 120, y2, z, z, ec=PAL['out'], lw=1.2, cap='final MA (zoom)')
    arrow(ax, (116, y2 + 5.75), (120, y2 + 5.75), c=PAL['b']); arrow(ax, (131.5, y2 + 5.75), (136, y2 + 5.75), c=PAL['c'])
    pill(ax, 136, y2 + 2, 20, 30, '3-seed ensemble\n\nmean lesion maps\n+\nseed std\n(uncertainty)\n+\nvessel-aware\nMA counts', PAL['c'], fs=6.2)
    # ---- Stage C card
    card(ax, 2, 4, 156, 34, 'DR grading with lesion evidence and uncertainty-aware referral', PAL['c'], tag='STAGE C')
    img(ax, A['c_img'], 4, 9, 20, 20, ec=PAL['c'], lw=1.2, cap='retina-cropped image (768)')
    enc = [(29, 10, 3.0, 18), (34, 12, 3.0, 14), (39, 14, 3.0, 10), (44, 15.5, 3.0, 7)]
    for b in enc: slab(ax, *b, color=PAL['trn'])
    ax.text(38.5, 7.6, 'ConvNeXt-S (2 seeds)', ha='center', fontsize=6.4, color=MUTED); arrow(ax, (24, 19), (29, 19), c=PAL['c'])
    xs = np.linspace(53, 63, 5); cols = ['#94A3B8', '#FACC15', '#FB923C', '#EF4444', '#991B1B']
    ax.bar(xs, A['c_probs'] * 13, width=1.8, bottom=12, color=cols, zorder=3)
    for k, x in enumerate(xs): ax.text(x, 10.8, str(k), ha='center', fontsize=6, color=MUTED)
    ax.text(58, 27.6, 'grade probabilities p', ha='center', fontsize=6.4, color=INK); arrow(ax, (48, 19), (51.5, 19), c=PAL['trn'])
    ev = A['c_ev']; evn = (ev - ev.min()) / (np.ptp(ev) + 1e-6)
    ax.imshow(evn[None, :], extent=(70, 104, 27, 29.5), cmap='RdPu', aspect='auto', zorder=3); ax.add_patch(Rectangle((70, 27), 34, 2.5, fc='none', ec='#CBD5E1', lw=0.6, zorder=4))
    ax.text(87, 30.5, 'lesion evidence x (44 features from Stage B)', ha='center', fontsize=6.3, color=INK)
    pill(ax, 70, 13, 34, 10, 'evidence fusion (fitted on validation)\nP(grade) = softmax(log p / T + b + W·x)', PAL['c'], fs=6.6, bold=True)
    arrow(ax, (65, 18), (70, 18), c=PAL['c']); arrow(ax, (87, 27), (87, 23), c=PAL['c']); arrow(ax, (146, 45.5), (104, 29.5), c=PAL['c'], rad=-0.1)
    pill(ax, 108, 14.5, 17, 7, 'confidence\n(top probability)', PAL['c'], fs=6.3)
    arrow(ax, (104, 18), (108, 18), c=PAL['c'])
    pill(ax, 130, 19, 26, 7, '80 % most confident\nautomatic grade 0–4', PAL['out'], fs=6.6, bold=True, fill=0.2)
    pill(ax, 130, 9, 26, 7, '20 % least confident\nrefer to ophthalmologist', '#DC2626', fs=6.6, bold=True, fill=0.12)
    zarrow(ax, (125, 19.5), (130, 22.5), c=PAL['out']); zarrow(ax, (125, 16.5), (130, 12.5), c='#DC2626')
    ax.text(2, 1.2, f'Examples: IDRiD test image {A["b_name"]} (IDRiD-only model, 3 seeds, thresholds from validation; white box = zoom) and a DDR test image (grade 2).', fontsize=6.3, color=MUTED)
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_paper2_arch.{e}'), dpi=300)
    plt.close(f)


if __name__ == '__main__':
    fig_a(); fig_b(); print('ARCH2DONE')
