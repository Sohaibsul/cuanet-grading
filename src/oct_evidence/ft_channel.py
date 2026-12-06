# phase32 P1-E6: copy of v9 ft_ddr.py with FT_CHANNEL = green (original) | red | gray; nothing else changed.
"""Phase 31, OCT transfer: run the OCT-supervised FundusThick network (odf_ebrx: Ebrahimi U-Net + heteroscedastic + line-pooled biomarker
heads, 5 fold models, no tokens) on DDR colour images made IR-like (central 2/3 of the field = 30 of 45 degrees, green channel,
intensity matched to OLIVES IR). Writes per-image features. usage: ft_ddr.py ckpt_dir olives_u8_dir out.csv img_dir [img_dir ...]"""
import sys, os, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd, timm
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
CK, OLV, OUT, DIRS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


def cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Heads(nn.Module):
    def __init__(self, c, k):
        super().__init__(); self.mu = nn.Conv2d(c, 1, 1); self.lv = nn.Conv2d(c, 1, 1); self.bm = nn.Conv2d(c, k, 1)

    def forward(self, f): return self.mu(f)[:, 0], self.lv(f)[:, 0].clamp(-6, 6), self.bm(f)


class CBAM(nn.Module):
    def __init__(self, c, r=8):
        super().__init__(); self.mlp = nn.Sequential(nn.Conv2d(c, max(c // r, 4), 1), nn.ReLU(True), nn.Conv2d(max(c // r, 4), c, 1)); self.sp = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        return x * torch.sigmoid(self.sp(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class EbrahimiUNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.enc = timm.create_model('efficientnet_b0', pretrained=False, features_only=True, out_indices=(1, 2, 3, 4)); ch = self.enc.feature_info.channels()
        self.att = nn.ModuleList([CBAM(c) for c in ch[:3]])
        self.l4 = cbr(ch[3], 192); self.l3 = cbr(192 + ch[2], 128); self.l2 = cbr(128 + ch[1], 96); self.l1 = cbr(96 + ch[0], 96); self.d3 = cbr(96, 96); self.h = Heads(96, k)

    def forward(self, img):
        f1, f2, f3, f4 = self.enc(img); up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        f1, f2, f3 = self.att[0](f1), self.att[1](f2), self.att[2](f3)
        x = self.l4(f4); x = self.l3(torch.cat([up(x, f3), f3], 1)); x = self.l2(torch.cat([up(x, f2), f2], 1)); x = self.l1(torch.cat([up(x, f1), f1], 1))
        return self.h(self.d3(x))


ref = np.stack([np.load(f)['ir'][..., 0] for f in sorted(glob.glob(os.path.join(OLV, '*.npz')))[::60]]).astype(np.float32)
M0, S0 = float(ref.mean()), float(ref.reshape(len(ref), -1).std(1).mean())


def prep(path):
    a = np.asarray(Image.open(path).convert('RGB')); m = a[..., 0] > 15; ys, xs = np.nonzero(m)
    if len(ys) < 100: ys, xs = np.array([0, a.shape[0] - 1]), np.array([0, a.shape[1] - 1])
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; d = max(ys.max() - ys.min(), xs.max() - xs.min()); h = int(d * 2 / 3 / 2)
    ch = {'green': a[..., 1].astype(np.float32), 'red': a[..., 0].astype(np.float32), 'gray': a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)}[os.environ.get('FT_CHANNEL', 'green')]
    g = np.pad(ch, h, mode='constant')[int(cy):int(cy) + 2 * h, int(cx):int(cx) + 2 * h].astype(np.float32)
    g = np.asarray(Image.fromarray(g).resize((224, 224), Image.BILINEAR), np.float32)
    g = np.clip((g - g.mean()) / (g.std() + 1e-6) * S0 + M0, 0, 255) / 255.0
    return np.repeat(g[None], 3, 0)


files = sorted(p for d in DIRS for p in glob.glob(os.path.join(d, '*.jp*g')) + glob.glob(os.path.join(d, '*.png')))
dev = 'cuda'; models = []
for k in range(5):
    m = EbrahimiUNet(9); m.load_state_dict(torch.load(os.path.join(CK, f'odf_ebrx_fold{k}.pt'), map_location='cpu', weights_only=False)['model']); models.append(m.to(dev).eval())
yy, xx = np.mgrid[0:56, 0:56]; rr = np.hypot(yy - 28, xx - 28); disc, ring = torch.tensor(rr <= 3), torch.tensor((rr > 3) & (rr <= 9))
rows = []
with ThreadPoolExecutor(8) as ex, torch.no_grad():
    for i in range(0, len(files), 64):
        fb = files[i:i + 64]; x = torch.tensor(np.stack(list(ex.map(prep, fb)))).to(dev); per = []
        for m in models:
            mu, lv, bm = m(x); t = (mu * 60 + 280).cpu(); sd = (torch.exp(lv / 2) * 60).cpu(); p = torch.sigmoid(bm).cpu()
            line = torch.logsumexp(bm, 3).cpu() - np.log(56); pv = torch.sigmoid(line).amax(2)          # line-pooled B-scan prob, max over B-scans
            per.append(torch.stack([t[:, disc].mean(1), t.mean((1, 2)), t.flatten(1).quantile(0.95, 1), t[:, ring].mean(1), sd[:, disc].mean(1), pv[:, 7], pv[:, 8]], 1))
        per = torch.stack(per); f = per.mean(0); spread = per[:, :, 0].std(0)
        for j, p_ in enumerate(fb): rows.append([os.path.basename(p_)] + f[j].tolist() + [float(spread[j])])
        if i % 1280 == 0: print(i, len(files), flush=True)
pd.DataFrame(rows, columns=['filename', 'ft_cst', 'ft_mean', 'ft_p95', 'ft_inner', 'ft_sd_c', 'ft_drt', 'ft_irf', 'ft_cst_spread']).to_csv(OUT, index=False)
print('done', len(rows), 'OLIVES ref mean/sd', M0, S0)
