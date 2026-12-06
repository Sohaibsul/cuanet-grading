"""Stage B v6 model: SegFormer-B2 (ADE20K) with an optional high-resolution refinement head.

SegFormer's all-MLP head predicts at 1/4 of the input; v5 upsampled those logits bilinearly, so a 2-6 px microaneurysm falls
below one output cell. The refinement head (hr=True) is a small U-Net style decoder: the fused 1/4 features are reduced,
upsampled to 1/2 and to full resolution and merged with a shallow conv stem of the input image at those resolutions.
Its output is ADDED to the upsampled SegFormer logits and its last layer is zero-initialised, so at the start the model is
exactly the v5 SegFormer and training can only add high-resolution detail.

With hr=False the module and its state_dict keys are identical to v5 SegFormerLesionModel (attribute `segformer`), so v5
checkpoints load directly."""
import os
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

PRETRAINED = os.environ.get('SEG_MODEL', 'nvidia/segformer-b2-finetuned-ade-512-512')


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SegFormerV6(nn.Module):
    def __init__(self, num_classes=4, hr=False, pretrained=PRETRAINED):
        super().__init__()
        self.hr = hr
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(pretrained, num_labels=num_classes, ignore_mismatched_sizes=True, use_safetensors=True)
        if hr:
            c = self.segformer.config.decoder_hidden_size
            self.reduce = nn.Sequential(nn.Conv2d(c, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
            self.stem1 = nn.Sequential(cbr(3, 32), cbr(32, 32))          # full resolution
            self.stem2 = cbr(32, 64, 2)                                    # 1/2
            self.fuse2 = nn.Sequential(cbr(128, 64), cbr(64, 64))
            self.fuse1 = nn.Sequential(cbr(96, 32), cbr(32, 32))
            self.out = nn.Conv2d(32, num_classes, 1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def _head(self, hidden):
        """SegFormer decode head (transformers SegformerDecodeHead.forward), also returning the fused 1/4 features."""
        h = self.segformer.decode_head; b = hidden[-1].shape[0]; outs = ()
        for x, proj in zip(hidden, h.linear_projections):
            hh, ww = x.shape[2], x.shape[3]; x = proj(x).transpose(1, 2).reshape(b, -1, hh, ww)
            outs += (F.interpolate(x, size=hidden[0].shape[2:], mode='bilinear', align_corners=False),)
        feat = h.dropout(h.activation(h.batch_norm(h.linear_fuse(torch.cat(outs[::-1], dim=1)))))
        return feat, h.classifier(feat)

    def forward(self, x):
        size = x.shape[-2:]
        if not self.hr:
            return F.interpolate(self.segformer(pixel_values=x).logits, size=size, mode='bilinear', align_corners=False)
        hidden = self.segformer.segformer(pixel_values=x, output_hidden_states=True).hidden_states
        feat, logits4 = self._head(hidden)
        s1 = self.stem1(x); s2 = self.stem2(s1)
        f = F.interpolate(self.reduce(feat), size=s2.shape[-2:], mode='bilinear', align_corners=False)
        f = self.fuse2(torch.cat([f, s2], 1)); f = F.interpolate(f, size=size, mode='bilinear', align_corners=False)
        f = self.fuse1(torch.cat([f, s1], 1))
        return F.interpolate(logits4, size=size, mode='bilinear', align_corners=False) + self.out(f)


class UNetTimm(nn.Module):
    """U-Net with a timm encoder (e.g. ConvNeXt-S, ImageNet-22k) for tiny lesions: decoder skips from 1/32 down to 1/4, then a shallow
    conv stem of the input at 1/2 and full resolution (same idea as the SegFormer refinement head). Input: ImageNet-normalised RGB."""

    def __init__(self, num_classes=4, encoder='convnext_small.fb_in22k_ft_in1k', pretrained=True):
        super().__init__()
        import timm
        self.enc = timm.create_model(encoder, features_only=True, pretrained=pretrained); ch = self.enc.feature_info.channels()   # strides 4, 8, 16, 32
        blk = lambda i, o: nn.Sequential(cbr(i, o), cbr(o, o))
        self.d3, self.d2, self.d1 = blk(ch[3] + ch[2], 256), blk(256 + ch[1], 128), blk(128 + ch[0], 64)
        self.stem1 = nn.Sequential(cbr(3, 32), cbr(32, 32)); self.stem2 = cbr(32, 64, 2)
        self.d0, self.df = blk(64 + 64, 64), blk(64 + 32, 32); self.out = nn.Conv2d(32, num_classes, 1)

    def forward(self, x):
        up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode='bilinear', align_corners=False)
        f1, f2, f3, f4 = self.enc(x); s1 = self.stem1(x); s2 = self.stem2(s1)
        d = self.d3(torch.cat([up(f4, f3), f3], 1)); d = self.d2(torch.cat([up(d, f2), f2], 1)); d = self.d1(torch.cat([up(d, f1), f1], 1))
        d = self.d0(torch.cat([up(d, s2), s2], 1)); d = self.df(torch.cat([up(d, s1), s1], 1)); return self.out(d)


def make_model(arch=None, num_classes=4):
    """arch dict as stored in checkpoints. {} or {'hr': ...} = SegFormer-B2 (v5 / first v6 runs)."""
    arch = arch or {}
    if arch.get('name', 'segformer') == 'unet':
        return UNetTimm(num_classes, encoder=arch.get('encoder', 'convnext_small.fb_in22k_ft_in1k'))
    return SegFormerV6(num_classes, hr=bool(arch.get('hr', False)), pretrained=arch.get('pretrained', PRETRAINED))
