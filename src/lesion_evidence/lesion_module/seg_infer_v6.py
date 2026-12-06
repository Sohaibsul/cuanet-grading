"""Shared Stage B v6 inference and metrics.
tiled_probs: sliding window over a whole (scaled) fundus image, tiles overlapping by `overlap`, Gaussian-weighted blending
(v5 used non-overlapping tiles, which leaves seams), optional flip TTA, ImageNet normalisation of [0,1] RGB.
Pooled AUPR from 2000-bin score histograms, as in v5 eval_seg.py."""
import os
import numpy as np, torch, torch.nn.functional as F

IMN = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
FLIPS = ((), (3,), (2,), (2, 3)); NB = 2000; EDGES = np.linspace(0, 1, NB + 1)


def gauss(ps, sigma=0.25):
    ax = torch.linspace(-1, 1, ps); g = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); w = g[:, None] * g[None, :]; return (w / w.max()).clamp_min(1e-3)


@torch.no_grad()
def tiled_probs(models, img_u8, ps=512, overlap=0.25, flips=True, dev='cuda', batch=4):
    """img_u8: (H, W, 3) uint8. Returns (C, H, W) float32 sigmoid probabilities averaged over models and flips."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - IMN[0]) / IMN[1]).to(dev); w = gauss(ps).to(dev); acc = None; den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs]); p = 0
        with torch.autocast('cuda', dtype=torch.float16):
            for m in models:
                for d in (FLIPS if flips else ((),)):
                    q = torch.sigmoid(m(torch.flip(t, dims=d) if d else t).float()); p = p + (torch.flip(q, dims=d) if d else q)
        p = p / (len(models) * (len(FLIPS) if flips else 1))
        if acc is None: acc = torch.zeros(p.shape[1], Hp, Wp, device=dev)
        for (y, xx), pp in zip(cs, p):
            acc[:, y:y + ps, xx:xx + ps] += pp * w; den[y:y + ps, xx:xx + ps] += w
    return (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy()


def hist_pos_neg(prob, gt):
    return np.histogram(prob[gt], bins=EDGES)[0], np.histogram(prob[~gt], bins=EDGES)[0]


def ap_from_hist(pos, neg):
    tp = np.cumsum(pos[::-1]); fp = np.cumsum(neg[::-1]); P = pos.sum()
    if P == 0: return float('nan')
    prec = tp / np.maximum(tp + fp, 1); rec = tp / P
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def load_cached(path):
    z = np.load(path); C, H, W = z['shape']; return z['img'], np.unpackbits(z['mask'], axis=-1)[..., :W].astype(bool).reshape(C, H, W)


def build_models(ckpts, dev='cuda'):
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from seg_model_v6 import make_model
    ms = []
    for ck in ckpts:
        s = torch.load(ck, map_location='cpu', weights_only=False)
        m = make_model(s.get('arch', {})); m.load_state_dict(s['model_state']); ms.append(m.to(dev).eval())
    return ms
