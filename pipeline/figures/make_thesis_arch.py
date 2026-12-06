"""Thesis overview architecture (2026-12-06). One figure linking the three papers:
Part I  FundusThick (Paper 1): OCT-supervised thickness / DME from an IR fundus image.
Part II PoSh-Net (Paper 2): point / shape lesion segmentation on colour fundus.
Part III evidence-fused DR grading (Paper 3): image branch + lesion evidence (frozen lesion module of the Paper 2 work)
         + OCT-derived evidence (frozen FundusThick on the red channel) -> logistic fusion -> grade + referral.
Real example images come from the existing per-paper figure assets (no new computation). Numbers are copied from the paper abstracts.
Writes fig_thesis_arch.{pdf,png}."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/reports/paper_figs')
from make_arch2 import pill, arrow, zarrow, img, canvas, tint, slab, INK, MUTED, LES  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
P = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/papers'
A1 = np.load('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/reports/paper_figs/assets2.npz', allow_pickle=True)
A2 = np.load(f'{P}/p2/figs/posh_arch_assets.npz', allow_pickle=True)
A3 = np.load(f'{P}/p3/figs/p3_arch_assets.npz', allow_pickle=True)
C1, C2, C3, CI, OK, RF, GR = '#2563EB', '#DB2777', '#7C3AED', '#EA580C', '#059669', '#DC2626', '#94A3B8'


def square(a, size=500):
    a = np.asarray(a); m = (a[..., 0] if a.ndim == 3 else a) > 15
    ys, xs = np.nonzero(m); c = a[ys.min():ys.max(), xs.min():xs.max()] if len(ys) else a
    h, w = c.shape[:2]; s = max(h, w); o = np.zeros((s, s) + c.shape[2:], np.uint8)
    o[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
    return np.array(Image.fromarray(o).resize((size, size), Image.LANCZOS))


def overlay(im, maps, thr=0.5):
    o = im.astype(np.float32).copy()
    for k, les in enumerate(('MA', 'HE', 'EX', 'SE')):
        m = maps[k].astype(np.float32) > thr; col = np.array([int(LES[les][i:i + 2], 16) for i in (1, 3, 5)], np.float32)
        o[m] = 0.25 * o[m] + 0.75 * col
    return np.clip(o, 0, 255).astype(np.uint8)


def small(a, size=360):
    a = np.asarray(a, np.float32); a = (a - np.nanmin(a)) / (np.nanmax(a) - np.nanmin(a) + 1e-9)
    return np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((size, int(size * a.shape[0] / a.shape[1])), Image.BILINEAR))


def parrow(ax, pts, c, lw=1.1, ls='-', z=1.5):
    from matplotlib.path import Path
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(path=Path(pts), arrowstyle='-|>,head_width=0.32,head_length=0.55', color=c, lw=lw, ls=ls, zorder=z,
                                 mutation_scale=10, joinstyle='round', capstyle='round'))

def part(ax, x, y, w, h, color, tag, title, sub):
    ax.add_patch(FancyBboxPatch((x + 0.5, y - 0.5), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='#E2E8F0', ec='none', zorder=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='white', ec=tint(color, 0.6), lw=1.1, zorder=0.5))
    ax.add_patch(FancyBboxPatch((x, y + h - 5), w, 5, boxstyle='round,pad=0,rounding_size=1.6', fc=tint(color, 0.13), ec='none', zorder=0.6))
    ax.add_patch(FancyBboxPatch((x + 1.2, y + h - 4.0), len(tag) * 1.2 + 1.8, 3.0, boxstyle='round,pad=0,rounding_size=1.2', fc=color, ec='none', zorder=1))
    ax.text(x + 2.1, y + h - 2.5, tag, color='white', fontsize=7.0, weight='bold', va='center', zorder=2)
    tx = x + 4.0 + len(tag) * 1.2
    ax.text(tx, y + h - 2.5, title, color=INK, fontsize=8.6, weight='bold', va='center', zorder=2)
    ax.text(x + w - 1.5, y + h - 2.5, sub, color=color, fontsize=6.4, style='italic', va='center', ha='right', zorder=2)


def result(ax, x, y, w, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, 4.2, boxstyle='round,pad=0,rounding_size=0.8', fc=tint(color, 0.06), ec=tint(color, 0.45), lw=0.6, zorder=1))
    ax.text(x + 1.2, y + 2.1, 'Key results', fontsize=6.3, weight='bold', color=color, va='center', zorder=2)
    ax.text(x + 12.5, y + 2.1, text, fontsize=6.0, color=INK, va='center', zorder=2)


def main():
    W, H = 196, 132; f, ax = canvas(W, H)
    ax.add_patch(Rectangle((0, H - 6.6), 1.0, 5.0, fc=C3, ec='none'))
    ax.text(2.4, H - 4.1, 'Thesis overview', fontsize=13, weight='bold', color=INK, va='center')
    ax.text(38, H - 4.1, 'Explainable diabetic retinopathy and macular edema assessment from fundus images: thickness, lesions and evidence-fused grading',
            fontsize=8.6, color=MUTED, va='center')

    # ================= Part I: FundusThick (Paper 1) =================
    x0, y0, w0, h0 = 3, 66, 93, 58
    part(ax, x0, y0, w0, h0, C1, 'Part I · Paper 1', 'FundusThick', 'IR fundus  →  OCT thickness and DME')
    # training-only OCT supervision strip
    ax.add_patch(FancyBboxPatch((5, 102), 89, 14.5, boxstyle='round,pad=0,rounding_size=1.0', fc='#F8FAFC', ec=GR, lw=0.8, ls='--', zorder=0.8))
    ax.text(24, 114.9, 'training only: label-free OCT targets', fontsize=6.2, weight='bold', color=MUTED, va='center')
    img(ax, A1['a_bscan'], 7, 104.5, 13, 9, cmap='gray', ec=GR, cap=None)
    ax.text(13.5, 115.2, 'OCT B-scans', fontsize=5.5, color=MUTED, ha='center', va='top')
    pill(ax, 24, 105, 22, 7, 'ILM–RPE layer\nsegmentation (auto)', GR, fs=5.9)
    img(ax, A1['a_target'], 50, 104.5, 10, 9, cmap='turbo', vmin=200, vmax=400, ec=GR, interp='bicubic')
    ax.text(55, 115.2, 'thickness target', fontsize=5.5, color=MUTED, ha='center', va='top')
    pill(ax, 64, 105, 28, 7, 'grader B-scan labels → 9 biomarkers\n(DRT / ME / IRF …)', GR, fs=5.6)
    arrow(ax, (20, 108.5), (24, 108.5), c=GR); arrow(ax, (46, 108.5), (50, 108.5), c=GR)
    # test path
    img(ax, A1['a_ir'], 6, 78, 17, 17, ec=C1, lw=1.1)
    ax.text(14.5, 77.2, 'infrared fundus image\n(only input at test time)', fontsize=5.8, color=INK, ha='center', va='top', linespacing=1.25)
    arrow(ax, (23, 86.5), (27, 86.5), c=C1)
    for i, (hh, ww) in enumerate(((15, 2.6), (12, 2.4), (9.5, 2.2), (7, 2.0))):
        slab(ax, 27.5 + i * 4.0, 86.5 - hh / 2, ww, hh, '#F97316', d=1.2)
    for i, (hh, ww) in enumerate(((7, 2.0), (9.5, 2.2), (12, 2.4))):
        slab(ax, 45.5 + i * 4.0, 86.5 - hh / 2, ww, hh, '#F97316', d=1.2)
    arrow(ax, (43.5, 86.5), (45.5, 86.5), c='#F97316', lw=0.9)
    ax.text(36, 77.0, 'EfficientNet-B0 + CBAM', fontsize=5.5, color=MUTED, ha='center')
    ax.text(50.5, 77.0, 'decoder', fontsize=5.5, color=MUTED, ha='center')
    pill(ax, 30, 96.5, 26, 4, 'frozen foundation-model tokens (IR / OCT-aligned)', '#0EA5E9', fs=5.2)
    arrow(ax, (43, 96.5), (47, 92.8), c='#0EA5E9', lw=0.8)
    arrow(ax, (59, 86.5), (62, 86.5), c=C1)
    img(ax, A1['a_pred'], 62, 80.5, 12, 12, cmap='turbo', vmin=200, vmax=400, ec=C1, interp='bicubic')
    ax.text(68, 79.7, 'thickness map', fontsize=5.5, color=INK, ha='center', va='top')
    arrow(ax, (54, 102), (66, 93.2), c=GR, ls='--', lw=0.8)
    ax.text(61.5, 99.0, 'loss', fontsize=5.2, color=MUTED, ha='center')
    for k, (t, c) in enumerate((('CST (µm)', OK), ('DME probability', OK), ('uncertainty', C1), ('9 OCT biomarkers', C1))):
        pill(ax, 78, 93.5 - k * 4.7, 16, 3.8, t, c, fs=5.6, bold=k < 2, fill=0.16)
        arrow(ax, (74, 86.5), (78, 95.4 - k * 4.7), c=c, lw=0.7)
    ax.text(49.5, 72.8, 'ensemble of 15 networks (5 token sources × 3 seeds)', fontsize=5.6, color=MUTED, ha='center')
    result(ax, 5, 67.2, 89, 'OLIVES 87 patients / 759 visits · DME AUROC 0.899 (trial-stratified) · OCT targets match a 2nd grader (4.8–5.0 vs 4.9 µm)', C1)

    # ================= Part II: PoSh-Net (Paper 2) =================
    x0, y0, w0, h0 = 100, 66, 93, 58
    part(ax, x0, y0, w0, h0, C2, 'Part II · Paper 2', 'PoSh-Net', 'colour fundus  →  lesion maps')
    im2 = np.array(Image.fromarray(A2['img']).resize((570, 380), Image.LANCZOS))
    img(ax, im2, 102, 95, 21, 14, ec=C2, lw=1.1)
    ax.text(112.5, 94.2, 'colour fundus image', fontsize=5.8, color=INK, ha='center', va='top')
    arrow(ax, (123, 102), (126, 102), c=C2)
    for i, (hh, ww) in enumerate(((16, 2.4), (13, 2.3), (10, 2.2), (7.5, 2.0))):
        slab(ax, 126.5 + i * 3.6, 102 - hh / 2, ww, hh, '#A78BFA', d=1.1)
    ax.text(132, 92.0, 'SegFormer-B2 (MiT-B2)\n24.2 M', fontsize=5.4, color=MUTED, ha='center', va='top', linespacing=1.2)
    pill(ax, 142.5, 98, 13, 8, 'MLP decoder\n+ HR head', '#7C3AED', fs=5.6)
    arrow(ax, (140, 102), (142.5, 102), c='#7C3AED', lw=0.9)
    pill(ax, 159, 101.5, 15, 5, 'seg logits\n4 lesions', C2, fs=5.5)
    arrow(ax, (155.5, 104), (159, 104), c=C2, lw=0.9)
    pill(ax, 159, 94, 15, 5.5, 'point tower (MA)\ncentre · offset · radius', C2, fs=5.0, fill=0.22)
    pill(ax, 159, 87, 15, 5.5, 'shape tower (HE·EX·SE)\ntruncated SDF', C2, fs=5.0, fill=0.22)
    ax.plot([157.3, 157.3], [104, 89.75], color=C2, lw=0.8, ls='--', zorder=1.5)
    arrow(ax, (157.3, 96.75), (159, 96.75), c=C2, lw=0.8); arrow(ax, (157.3, 89.75), (159, 89.75), c=C2, lw=0.8)
    ax.text(156.3, 92.5, 'detached\nlogits', fontsize=5.0, color=MUTED, ha='right', va='center', linespacing=1.15)
    pill(ax, 177, 92, 14, 12, 'blend\np = ½ σ(seg)\n+ ½ render', '#7C3AED', fs=5.4)
    parrow(ax, [(174, 104), (175.5, 104), (175.5, 102), (177, 102)], C2); arrow(ax, (174, 96.75), (177, 96.75), c=C2, lw=0.8)
    parrow(ax, [(174, 89.75), (175.5, 89.75), (175.5, 94), (177, 94)], C2)
    # example outputs
    my, mx, ms = [int(v) for v in A2['zoom']]; sl = (slice(my, my + ms), slice(mx, mx + ms))
    zim = np.clip(A2['img'][sl].astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    hz = A2['heat'][sl].astype(np.float32); hz = hz / (hz.max() + 1e-9)
    rz = overlay(zim, [A2['ren'][sl] > 0.3, np.zeros_like(hz, bool), np.zeros_like(hz, bool), np.zeros_like(hz, bool)])
    ov = overlay(A2['img'], A2['fin']); ov = np.array(Image.fromarray(ov).resize((570, 380), Image.LANCZOS))
    img(ax, zim, 103, 74.5, 10, 10, ec=C2, interp='nearest'); ax.text(108, 73.8, 'zoom (input)', fontsize=5.2, color=MUTED, ha='center', va='top')
    img(ax, hz, 115, 74.5, 10, 10, cmap='magma', vmin=0, vmax=1, ec=C2, interp='nearest'); ax.text(120, 73.8, 'MA centre heat', fontsize=5.2, color=MUTED, ha='center', va='top')
    img(ax, rz, 127, 74.5, 10, 10, ec=C2, interp='nearest'); ax.text(132, 73.8, 'rendered MA discs', fontsize=5.2, color=MUTED, ha='center', va='top')
    img(ax, ov, 140, 74.5, 15, 10, ec=C2, lw=1.1); ax.text(147.5, 73.8, 'final lesion maps', fontsize=5.3, color=INK, ha='center', va='top')
    for k, les in enumerate(('MA', 'HE', 'EX', 'SE')):
        ax.add_patch(Rectangle((158.5 + k * 8.2, 79.0), 2.0, 2.0, fc=LES[les], ec='none', zorder=3))
        ax.text(161.0 + k * 8.2, 80.0, les, fontsize=5.6, color=INK, va='center')
    ax.text(174, 76.0, '28.0 M parameters (towers 0.45 M)', fontsize=5.5, color=MUTED, ha='center')
    parrow(ax, [(184, 92), (184, 87.3), (147.5, 87.3), (147.5, 84.5)], C2, lw=1.0)
    result(ax, 102, 67.2, 89, 'IDRiD MA AUPR 53.4 %, mean 71.0 % · better than a no-tower twin in 9/14 dataset–lesion pairs (incl. 3 external sets)', C2)

    arrow(ax, (73.5, 66), (73.5, 46.4), c=C1, lw=1.6, z=5)
    ax.text(75, 60.5, 'FundusThick, frozen\n(applied to the red channel)', fontsize=5.8, color=C1, va='center', linespacing=1.25)
    parrow(ax, [(110, 66), (110, 60), (96, 60), (96, 33)], C2, lw=1.6, z=5)
    ax.text(111.5, 62.0, 'lesion module, frozen\n(DDR ensemble, point-based MA head)', fontsize=5.8, color=C2, va='center', linespacing=1.25)

    # ================= Part III: evidence-fused grading (Paper 3) =================
    x0, y0, w0, h0 = 3, 6, 190, 50
    part(ax, x0, y0, w0, h0, C3, 'Part III · Paper 3', 'Evidence-fused DR grading', 'one colour fundus photograph  →  DR grade 0–4 + referral')
    img(ax, square(A3['img']), 6, 20, 19, 19, ec=C3, lw=1.1)
    ax.text(15.5, 19.2, 'colour fundus image', fontsize=5.8, color=INK, ha='center', va='top')
    ax.plot([25, 27.5], [29.5, 29.5], color=C3, lw=1.1); ax.plot([27.5, 27.5], [16, 44], color=C3, lw=1.1)
    # lanes (top to bottom: C from Part I, B from Part II, A image branch)
    def lane(y, c, t, s):
        ax.add_patch(FancyBboxPatch((30, y - 5.4), 100, 10.8, boxstyle='round,pad=0,rounding_size=1.0', fc=tint(c, 0.06), ec=tint(c, 0.55), lw=0.8, zorder=0.7))
        ax.text(31.3, y + 4.0, t, fontsize=6.4, weight='bold', color=c, va='center'); ax.text(128.7, y + 4.0, s, fontsize=5.6, color=c, va='center', ha='right', style='italic')
    yC, yB, yA = 45, 31, 17
    lane(yC, C1, 'C · OCT-derived evidence', 'module from Part I')
    pill(ax, 33, yC - 4.5, 22, 6, 'central 30°, red channel\nIR intensity matching', C1, fs=5.4)
    img(ax, A3['ir'], 58, yC - 4.7, 6.4, 6.4, cmap='gray', ec=C1)
    pill(ax, 67, yC - 4.2, 13, 5.4, 'FundusThick\n5 fold models', C1, fs=5.3)
    img(ax, A3['thick'], 83, yC - 4.7, 6.4, 6.4, cmap='turbo', vmin=200, vmax=400, ec=C1, interp='bicubic')
    ax.text(105, yC - 1.5, '8 OCT features\n(CST, ring means, DME …)', fontsize=5.5, color=INK, va='center', linespacing=1.25)
    for a, b in ((55, 58), (64.4, 67), (80, 83)): arrow(ax, (a, yC - 1.5), (b, yC - 1.5), c=C1)
    lane(yB, C2, 'B · lesion evidence', 'module from Part II')
    pill(ax, 70, yB - 4.5, 30, 6, 'lesion maps MA · HE · EX · SE\n+ vessel network', C2, fs=5.5)
    ev = A3['ev'].astype(np.float32); evn = np.argsort(np.argsort(ev)) / max(len(ev) - 1, 1)
    ax.imshow(evn[None, :], extent=(104, 127, yB - 1.0, yB + 1.2), cmap='RdPu', aspect='auto', zorder=3)
    ax.add_patch(Rectangle((104, yB - 1.0), 23, 2.2, fc='none', ec='#CBD5E1', lw=0.5, zorder=4))
    ax.text(115.5, yB - 2.2, '44 features (size · count · quadrants ·\nuncertainty · vessels)', fontsize=5.0, color=INK, va='top', ha='center', linespacing=1.2)
    arrow(ax, (100, yB - 1.5), (104, yB - 1.5), c=C2)
    lane(yA, CI, 'A · image branch', 'trained in Part III (DDR)')
    pill(ax, 33, yA - 4.5, 30, 6, 'ConvNeXt-S, 2 seeds · 768 px · flip TTA', CI, fs=5.7)
    p = A3['probs']; xs = np.linspace(80, 98, 5); cols = ['#94A3B8', '#FACC15', '#FB923C', '#EF4444', '#991B1B']
    ax.bar(xs, p * 6.0, width=2.8, bottom=yA - 4.0, color=cols, zorder=3); ax.plot([77, 101], [yA - 4.0, yA - 4.0], color='#CBD5E1', lw=0.6, zorder=2)
    for k, xx in enumerate(xs): ax.text(xx, yA - 4.4, str(k), ha='center', va='top', fontsize=5.0, color=MUTED)
    ax.text(105, yA - 1.5, 'grade probabilities p', fontsize=5.8, color=INK, va='center')
    arrow(ax, (63, yA - 1.5), (76, yA - 1.5), c=CI)
    # input bracket into each lane (lane B module sits further right)
    arrow(ax, (27.5, yC - 1.5), (33, yC - 1.5), c=C3); arrow(ax, (27.5, yA - 1.5), (33, yA - 1.5), c=C3)
    arrow(ax, (27.5, yB - 1.5), (70, yB - 1.5), c=C3)
    for yy, c in ((yC - 1.5, C1), (yB - 1.5, C2), (yA - 1.5, CI)): arrow(ax, (130, yy), (135, yy), c=c)
    # fusion
    ax.add_patch(FancyBboxPatch((135, 10.5), 21, 39.5, boxstyle='round,pad=0,rounding_size=1.2', fc=tint(C3, 0.12), ec=C3, lw=1.1, zorder=2))
    ax.text(145.5, 46.5, 'evidence fusion', ha='center', va='center', fontsize=7.4, weight='bold', color=C3, zorder=3)
    ax.text(145.5, 33.5, 'softmax( log p / T + b\n+ W_L · x_lesion\n+ W_O · x_OCT )', ha='center', va='center', fontsize=5.6, color=INK, zorder=3, linespacing=1.4)
    ax.text(145.5, 18.5, 'multinomial logistic, L2\n≤ 266 parameters\nfitted on DDR validation only', ha='center', va='center', fontsize=5.2, color=MUTED, zorder=3, linespacing=1.3)
    # outputs
    pill(ax, 160, 37, 31, 9, 'DR grade 0 – 4\n+ confidence', OK, fs=7.0, bold=True, fill=0.2)
    arrow(ax, (156, 41.5), (160, 41.5), c=C3)
    pill(ax, 160, 13.5, 15, 13, 'top 80 %\nconfident\n\nauto-grade', OK, fs=5.6, bold=True, fill=0.2)
    pill(ax, 177, 13.5, 14, 13, 'bottom 20 %\n\nrefer to\ngrader', RF, fs=5.6, bold=True, fill=0.12)
    arrow(ax, (167.5, 37), (167.5, 26.5), c=OK); arrow(ax, (184, 37), (184, 26.5), c=RF)
    ax.text(175.8, 31.8, 'split by\nconfidence', fontsize=5.0, color=MUTED, ha='center', va='center', linespacing=1.1)
    result(ax, 5, 7.2, 186, 'DDR (3,630 leakage-free test): mild-DR sensitivity +14.7 points · QWK 0.897 (official test) · QWK 0.951 after referring 20 %  ·  '
           'zero-shot external tests: Messidor-2 (1,744), IDRiD (103)', C3)
    ax.text(3, 2.4, 'Blue = Part I (FundusThick), pink = Part II (lesion segmentation), purple = Part III (fusion, grading). Dashed grey = used only in training. '
            'Part III uses the frozen DDR lesion ensemble of the Part II work (point-based MA head), not the final PoSh-Net checkpoint. Example images from the paper figures.',
            fontsize=5.3, color=MUTED)
    for e in ('pdf', 'png'): f.savefig(os.path.join(HERE, f'fig_thesis_arch.{e}'), dpi=300, bbox_inches='tight', pad_inches=0.05)
    print('saved')


if __name__ == '__main__':
    main()
