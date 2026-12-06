"""Stage B novelty (2026-10-21, second design, driven by the MA error analysis): Parametric Blob Rendering (PBR) head for
microaneurysms, added inside the v6 B3 model (SegFormer-B2 + high-resolution refinement head).

Evidence (DDR validation, B3, stage_b/results/ma_error_analysis2.json):
  * 67 % of the false-positive MA pixels lie within 3 px of a true MA: predicted MAs are too big (median predicted / true area 1.55,
    component IoU 0.43), i.e. an EXTENT error. The model works at input scale 0.58 and its blobs are upsampled to native resolution.
  * 30 % of the true MAs get p < 0.1 everywhere (missed), and they are the smallest ones: pixel losses weight an object by its area,
    so a 2-3 px MA hardly counts.
  * The Hessian vessel test did not separate true from false MAs (98.5 % vs 90 % "vessel-like"), which is why the HBT prior failed.

Design. A microaneurysm is a small round spot, so instead of only painting pixels the PBR head describes each MA by parameters:
  heat   - centre heat-map (one peak per MA, CenterNet-style penalty-reduced focal loss: every MA counts once, whatever its size)
  offset - sub-pixel position of the centre (the input is at scale 0.58, one input pixel = 1.7 native pixels)
  radius - log radius in input pixels, regressed against the radius measured on the NATIVE-resolution annotation
At inference the peaks are rendered as soft discs directly at native resolution (score = peak confidence), so MA extents are crisp
and correctly sized, and blended with the segmentation map: p = (1 - w) * p_seg + w * p_render, w chosen on DDR validation.
The head reads the full-resolution decoder features of the HR head plus the segmentation MA logit; zero-initialised offset / radius,
heat bias at prior 0.01. The segmentation branch keeps its own loss, so the model is B3 + a new MA head trained jointly from B3.
Checkpoints store arch = {'hr': True, 'pbr': True}."""
import math, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
V6B = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026/stage_b/code'
sys.path.insert(0, V6B)
import seg_model_v6  # noqa: E402
from seg_model_v6 import SegFormerV6, cbr  # noqa: E402
from scipy import ndimage  # noqa: E402


class SegFormerPBR(SegFormerV6):
    def __init__(self, num_classes=4, pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, hr=True, pretrained=pretrained)
        self.pbr_tower = nn.Sequential(cbr(32 + 1, 48), cbr(48, 48), cbr(48, 32))
        self.pbr_heat = nn.Conv2d(32, 1, 1); self.pbr_off = nn.Conv2d(32, 2, 1); self.pbr_rad = nn.Conv2d(32, 1, 1)
        nn.init.normal_(self.pbr_heat.weight, std=1e-3); nn.init.constant_(self.pbr_heat.bias, -math.log(99.0))   # prior 0.01
        for m in (self.pbr_off, self.pbr_rad): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        nn.init.constant_(self.pbr_rad.bias, math.log(2.0))                                                        # ~2 input px

    def forward(self, x, return_pbr=False):
        size = x.shape[-2:]
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if not (return_pbr or self.training): return out                       # plain B3 interface (tiled_probs, val_aupr, eval_seg_v6)
        z = self.pbr_tower(torch.cat([f, out[:, :1]], 1))
        return out, {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * 0.75, 'logr': self.pbr_rad(z)}


def make_model(arch=None, num_classes=4):
    arch = arch or {}
    if arch.get('pbr'): return SegFormerPBR(num_classes, pretrained=arch.get('pretrained', seg_model_v6.PRETRAINED))
    import ma_model; return ma_model.make_model(arch, num_classes)


def install():
    """v6 inference code (build_models -> seg_model_v6.make_model) can then load PBR checkpoints (segmentation output only)."""
    import ma_model; ma_model.install(); seg_model_v6.make_model = make_model


# ---------------------------------------------------------------- targets (computed per training crop from the native annotation)
def pbr_targets(ma_native_crop, patch):
    """ma_native_crop: (h, w) bool native-resolution MA mask of the crop region (already flipped / rotated like the image), the crop is
    resized to patch x patch for the network. Returns heat (P, P) float, peak (P, P) bool, off (2, P, P), logr (P, P) float32."""
    P = patch; heat = np.zeros((P, P), np.float32); peak = np.zeros((P, P), bool); off = np.zeros((2, P, P), np.float32); logr = np.zeros((P, P), np.float32)
    h, w = ma_native_crop.shape; lab, n = ndimage.label(ma_native_crop)
    if n == 0: return heat, peak, off, logr
    idx = np.arange(1, n + 1); cy, cx = (np.array(v) for v in zip(*ndimage.center_of_mass(ma_native_crop, lab, idx))); area = ndimage.sum(ma_native_crop, lab, idx)
    sx, sy = P / w, P / h; px = (cx + 0.5) * sx - 0.5; py = (cy + 0.5) * sy - 0.5; r = np.sqrt(area / math.pi) * math.sqrt(sx * sy)
    yy, xx = np.mgrid[0:P, 0:P]
    for x0, y0, rr in zip(px, py, r):
        ix, iy = int(round(x0)), int(round(y0))
        if not (0 <= ix < P and 0 <= iy < P): continue
        sg = max(rr / 2.0, 1.0); R = int(math.ceil(3 * sg)); y1, y2, x1, x2 = max(iy - R, 0), min(iy + R + 1, P), max(ix - R, 0), min(ix + R + 1, P)
        g = np.exp(-((xx[y1:y2, x1:x2] - ix) ** 2 + (yy[y1:y2, x1:x2] - iy) ** 2) / (2 * sg * sg)); heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], g)
        peak[iy, ix] = True; off[0, iy, ix] = x0 - ix; off[1, iy, ix] = y0 - iy; logr[iy, ix] = math.log(max(rr, 0.5))
    return heat, peak, off, logr


def pbr_loss(pred, heat, peak, off, logr):
    """CenterNet penalty-reduced focal loss on the centre heat-map + L1 on offset and log-radius at the true centres; every MA weighs 1."""
    h = pred['heat'][:, 0].float(); p = torch.sigmoid(h).clamp(1e-4, 1 - 1e-4); pk = peak.float(); n = pk.sum().clamp_min(1.0)
    pos = -(F.logsigmoid(h) * (1 - p) ** 2 * pk).sum(); neg = -(F.logsigmoid(-h) * p ** 2 * (1 - heat) ** 4 * (1 - pk)).sum()
    l_off = (F.l1_loss(pred['off'].float(), off, reduction='none').sum(1) * pk).sum() / n
    l_r = (F.l1_loss(pred['logr'][:, 0].float(), logr, reduction='none') * pk).sum() / n
    return (pos + neg) / n, l_off, l_r


# ---------------------------------------------------------------- inference: tiled PBR maps, peak decoding, native rendering
@torch.no_grad()
def tiled_pbr(model, img_u8, imn, gauss, ps=512, overlap=0.25, dev='cuda', batch=4):
    """Same tiling / Gaussian blending as seg_infer_v6.tiled_probs (no flips: offsets are direction-dependent).
    Returns seg probabilities (4, H, W) and heat probability (H, W), offset (2, H, W), log-radius (H, W), all at input scale."""
    H, W = img_u8.shape[:2]; st = max(1, int(ps * (1 - overlap)))
    ys = list(range(0, max(H - ps, 0) + 1, st)); xs = list(range(0, max(W - ps, 0) + 1, st))
    if ys[-1] + ps < H: ys.append(H - ps)
    if xs[-1] + ps < W: xs.append(W - ps)
    Hp, Wp = max(H, ps), max(W, ps); x = torch.zeros(1, 3, Hp, Wp); x[0, :, :H, :W] = torch.from_numpy(img_u8).permute(2, 0, 1).float() / 255
    x = ((x - imn[0]) / imn[1]).to(dev); w = gauss(ps).to(dev); acc = torch.zeros(8, Hp, Wp, device=dev); den = torch.zeros(Hp, Wp, device=dev)
    coords = [(y, xx) for y in ys for xx in xs]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]; t = torch.cat([x[:, :, y:y + ps, xx:xx + ps] for y, xx in cs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=(str(dev) != 'cpu')):
            seg, q = model(t, return_pbr=True)
        o = torch.cat([torch.sigmoid(seg.float()), torch.sigmoid(q['heat'].float()), q['off'].float(), q['logr'].float()], 1)
        for (y, xx), oo in zip(cs, o):
            acc[:, y:y + ps, xx:xx + ps] += oo * w; den[y:y + ps, xx:xx + ps] += w
    a = (acc / den.clamp_min(1e-6))[:, :H, :W].float().cpu().numpy(); return a[:4], a[4], a[5:7], a[7]


def decode(heat, off, logr, thr=0.01, topk=3000):
    """3 x 3 non-maximum suppression on the heat-map -> centres (x, y) and radii in input pixels, confidences (at most topk peaks)."""
    t = torch.from_numpy(heat)[None, None]; keep = ((t == F.max_pool2d(t, 3, 1, 1)) & (t > thr))[0, 0].numpy()
    ys, xs = np.nonzero(keep)
    if len(ys) > topk: k = np.argsort(heat[ys, xs])[-topk:]; ys, xs = ys[k], xs[k]
    return xs + off[0, ys, xs], ys + off[1, ys, xs], np.exp(logr[ys, xs]), heat[ys, xs]


def render(cx, cy, r, s, sx, sy, H, W, tau=0.5):
    """Soft discs at NATIVE resolution: centre ((c + 0.5) * scale - 0.5), radius r * scale, value = confidence * sigmoid((R - d) / tau);
    overlapping discs keep the maximum. sx, sy = native / input size ratios."""
    out = np.zeros((H, W), np.float32)
    for k in np.argsort(s):
        X, Y, R = (cx[k] + 0.5) * sx - 0.5, (cy[k] + 0.5) * sy - 0.5, r[k] * math.sqrt(sx * sy); m = int(math.ceil(R + 4 * tau + 1))
        x1, x2, y1, y2 = max(int(X) - m, 0), min(int(X) + m + 1, W), max(int(Y) - m, 0), min(int(Y) + m + 1, H)
        if x1 >= x2 or y1 >= y2: continue
        yy, xx = np.mgrid[y1:y2, x1:x2]; d = np.sqrt((xx - X) ** 2 + (yy - Y) ** 2)
        v = s[k] / (1 + np.exp(-(R - d) / tau)); out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], v)
    return out
