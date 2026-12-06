"""Stage B v8 novelty (2026-10-22): Vessel-Aware PBR (VA-PBR) = B3 + PBR MA head + a learned ANATOMICAL VESSEL PRIOR inside the network
(thesis objective 4 / research question 3: "can anatomical priors from the vessels improve the localisation of small lesions?").

  * A frozen vessel network (train_vessel.py: ResNet34 U-Net trained on FIVES + Refined IDRiD expert vessel masks, no lesion labels)
    runs on every input tile and gives a vessel probability map v (same resolution as the tile).
  * Vessel stem: v is encoded by a small conv stem and ADDED to the full-resolution image stem of the HR head (zero-initialised, so
    training starts exactly from the PBR / B3 model) -> the decoder can use where the vessels are.
  * Vessel gate on the MA logit: MA_logit += gate([v, decoder features]) (zero-initialised conv): the network learns where a dark red
    blob must be down-weighted because it lies on / continues a vessel (the MA-vs-vessel confusion named in the proposal) and where
    it must be kept (an MA sitting next to a capillary).
  * The PBR tower also receives v (centre / radius of each MA are predicted with the vessel context).
The HBT prior (v7) failed because a hand-crafted Hessian 'tubeness' fires on true MAs too; here the vessel map is learned from expert
vessel annotations, i.e. it describes real vessels, not dark-blob shape. Checkpoints store arch = {'hr', 'pbr', 'va'}."""
import os, sys
import torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import pbr_model  # noqa: E402
from pbr_model import SegFormerPBR, cbr  # noqa: E402
from train_vessel import VesselNet  # noqa: E402
VESSEL_CK = os.path.join(V7, 'stage_b', 'checkpoints', 'vessel', 'best.pt')


class SegFormerVAPBR(SegFormerPBR):
    def __init__(self, num_classes=4, vessel_ck=VESSEL_CK, **kw):
        super().__init__(num_classes, **kw)
        self.vessel = VesselNet(pretrained=False)
        if vessel_ck and os.path.exists(vessel_ck): self.vessel.load_state_dict(torch.load(vessel_ck, map_location='cpu')['model'])
        for p in self.vessel.parameters(): p.requires_grad_(False)
        self.va_stem = nn.Sequential(cbr(1, 16), nn.Conv2d(16, 32, 3, padding=1)); nn.init.zeros_(self.va_stem[-1].weight); nn.init.zeros_(self.va_stem[-1].bias)
        self.va_gate = nn.Sequential(cbr(1 + 32, 16), nn.Conv2d(16, 1, 3, padding=1)); nn.init.zeros_(self.va_gate[-1].weight); nn.init.zeros_(self.va_gate[-1].bias)
        self.pbr_tower[0] = cbr(32 + 1 + 1, 48)                       # PBR tower input: features + MA logit + vessel map

    def train(self, mode=True):
        super().train(mode); self.vessel.eval(); return self

    def vessel_map(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.vessel(x).float())[:, None]

    def forward(self, x, return_pbr=False):
        size = x.shape[-2:]; v = self.vessel_map(x).to(x.dtype)
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x) + self.va_stem(v); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        out = F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)
        out = torch.cat([out[:, :1] + self.va_gate(torch.cat([v, f], 1)), out[:, 1:]], 1)
        if not (return_pbr or self.training): return out
        z = self.pbr_tower(torch.cat([f, out[:, :1], v], 1))
        return out, {'heat': self.pbr_heat(z), 'off': torch.tanh(self.pbr_off(z)) * 0.75, 'logr': self.pbr_rad(z)}


_make = pbr_model.make_model


def make_model(arch=None, num_classes=4):
    arch = arch or {}
    if arch.get('va'): return SegFormerVAPBR(num_classes, vessel_ck=None)       # vessel weights come with the checkpoint state
    return _make(arch, num_classes)


def install():
    pbr_model.install(); import seg_model_v6; seg_model_v6.make_model = make_model; pbr_model.make_model = make_model
