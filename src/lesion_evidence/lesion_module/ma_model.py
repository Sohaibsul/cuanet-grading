"""Stage B novelty (2026-10-21): Hessian Blob-Tube Prior (HBT) microaneurysm branch on top of the v6 B3 model
(SegFormer-B2 + high-resolution refinement head).

Why. A microaneurysm (MA) is a small, roughly circular DARK spot in the green channel; the structures it is most often confused with
are retinal vessels (dark elongated tubes: crossings, branch points, vessel ends) and noise. Second derivatives separate the two
shapes: at a dark blob both Hessian eigenvalues are large and positive, along a dark vessel only the cross-vessel eigenvalue is.
Hand-crafted MA detectors used this; deep segmenters ignore it. HBT computes these responses inside the network (fixed Gaussian
derivative filters, several scales, contrast-normalised, differentiable), encodes them with a small learned stem and feeds them, with
the full-resolution decoder features, to a dedicated MA branch whose output is added to the MA logit (zero-initialised, so training
starts exactly from B3). A learned scalar weight also subtracts the tube (vessel) response from the MA logit (initialised to 0), so the
model can learn explicit vessel suppression; its value is reported as an interpretable parameter.

ma_arch:
  'control'   B3 unchanged (fine-tuned with the same recipe; isolates the effect of extra training)
  'branch'    B3 + MA branch fed only by decoder features (isolates the effect of extra capacity)
  'hbt'       B3 + MA branch fed by decoder features + Hessian blob-tube prior (proposed)
Checkpoints store arch = {'hr': True, 'ma_arch': ...}; make_model() builds any v6 or v7 Stage B model."""
import math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
V6B = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026/stage_b/code'
sys.path.insert(0, V6B)
import seg_model_v6  # noqa: E402
from seg_model_v6 import SegFormerV6, cbr  # noqa: E402

SIGMAS = (1.0, 1.5, 2.0, 3.0)
IMN_G = (0.456, 0.224)   # ImageNet mean / std of the green channel


def gauss_deriv_kernels(sigma):
    r = int(math.ceil(3 * sigma)); x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    g1 = -x / sigma ** 2 * g; g2 = (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g
    return g, g1, g2


class HessianBlobTube(nn.Module):
    """Green channel -> per scale: blobness, tubeness, isotropy (contrast-normalised, sigma^2-scaled) + local-contrast green. No weights."""

    def __init__(self, sigmas=SIGMAS):
        super().__init__(); self.sigmas = sigmas
        for i, s in enumerate(sigmas):
            g, g1, g2 = gauss_deriv_kernels(s)
            self.register_buffer(f'g{i}', g); self.register_buffer(f'g1_{i}', g1); self.register_buffer(f'g2_{i}', g2)
        gb, _, _ = gauss_deriv_kernels(8.0); self.register_buffer('gbig', gb)

    @staticmethod
    def sep(x, kx, ky):
        x = F.conv2d(F.pad(x, (len(kx) // 2,) * 2 + (0, 0), mode='reflect'), kx.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0) + (len(ky) // 2,) * 2, mode='reflect'), ky.view(1, 1, -1, 1))

    def forward(self, x):
        g = (x[:, 1:2] * IMN_G[1] + IMN_G[0]).float()                                   # green channel in [0, 1]
        mu = self.sep(g, self.gbig, self.gbig); sd = (self.sep(g * g, self.gbig, self.gbig) - mu ** 2).clamp_min(1e-6).sqrt()
        feats = [((g - mu) / (sd + 0.02)).clamp(-5, 5)]
        for i, s in enumerate(self.sigmas):
            G, G1, G2 = getattr(self, f'g{i}'), getattr(self, f'g1_{i}'), getattr(self, f'g2_{i}')
            ixx, iyy, ixy = self.sep(g, G2, G), self.sep(g, G, G2), self.sep(g, G1, G1)
            ixx, iyy, ixy = [s * s * t / (sd + 0.02) for t in (ixx, iyy, ixy)]          # scale- and contrast-normalised
            tr, df = (ixx + iyy) / 2, (((ixx - iyy) / 2) ** 2 + ixy ** 2).clamp_min(1e-12).sqrt()
            l1, l2 = tr - df, tr + df                                                   # l1 <= l2; dark blob: both > 0
            blob, tube = F.relu(l1), F.relu(l2) - F.relu(l1)
            iso = (l1 / (l2.abs() + 1e-3)).clamp(-1, 1)
            feats += [blob.clamp(max=5), tube.clamp(max=5), iso]
        return torch.cat(feats, 1)                                                      # 1 + 3 * len(sigmas) channels


class SegFormerMA(SegFormerV6):
    def __init__(self, num_classes=4, ma_arch='hbt', pretrained=seg_model_v6.PRETRAINED):
        super().__init__(num_classes, hr=True, pretrained=pretrained); self.ma_arch = ma_arch
        if ma_arch in ('branch', 'hbt'):
            pin = 0
            if ma_arch == 'hbt':
                self.hbt = HessianBlobTube(); pin = 1 + 3 * len(SIGMAS)
                self.prior = nn.Sequential(cbr(pin, 32), cbr(32, 32)); self.tube_w = nn.Parameter(torch.tensor(-10.0))   # softplus(-10) ~ 0
            self.ma_branch = nn.Sequential(cbr(32 + (32 if ma_arch == 'hbt' else 0), 32), cbr(32, 32), cbr(32, 16))
            self.ma_out = nn.Conv2d(16, 1, 1); nn.init.zeros_(self.ma_out.weight); nn.init.zeros_(self.ma_out.bias)

    def forward(self, x, return_aux=False):
        size = x.shape[-2:]
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        if self.ma_arch == 'control': return out
        aux = {}
        if self.ma_arch == 'hbt':
            h = self.hbt(x); p = self.prior(h.to(f.dtype)); z = torch.cat([f, p], 1)
            tube = h[:, 2::3].amax(1, keepdim=True)                                       # strongest tube response over scales
            delta = self.ma_out(self.ma_branch(z)) - F.softplus(self.tube_w) * tube.to(f.dtype); aux['tube'] = tube
        else:
            delta = self.ma_out(self.ma_branch(f))
        out = torch.cat([out[:, :1] + delta, out[:, 1:]], 1)
        return (out, aux) if return_aux else out


_V6_MAKE = seg_model_v6.make_model   # original v6 builder (kept before install() patches the module)


def make_model(arch=None, num_classes=4):
    arch = arch or {}
    if 'ma_arch' in arch: return SegFormerMA(num_classes, ma_arch=arch['ma_arch'], pretrained=arch.get('pretrained', seg_model_v6.PRETRAINED))
    return _V6_MAKE(arch, num_classes)


def install():
    """Let the v6 inference / evaluation code (build_models -> seg_model_v6.make_model) build v7 checkpoints too."""
    seg_model_v6.make_model = make_model
