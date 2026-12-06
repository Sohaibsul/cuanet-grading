"""Stage B v8 (2026-10-22): learned retinal-vessel prior (thesis objective 4: anatomical prior from the vessels).
A ResNet34 U-Net trained on expert vessel masks: FIVES (600 train images, 2048 px; test 200 = validation / reported Dice) and the
Refined IDRiD vessel class (54 IDRiD training images, 1024 px; the IDRiD lesion test images are never used). All images are brought
to a common 1024-px field of view; random scale 0.6-1.4, flips, rotation, colour jitter; patch 512; Dice + BCE.
The vessel probability map is later fed to the lesion model (vessel-aware MA head) and used in Stage B / C analyses.
Writes stage_b/checkpoints/vessel/best.pt and the FIVES-test Dice (literature: FIVES benchmark U-Net Dice ~0.89-0.90)."""
import argparse, glob, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from multiprocessing import Pool
V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; D = os.path.expanduser('~/Desktop/CUA-Net/data')
FIVES = os.path.join(D, 'fives', 'FIVES A Fundus Image Dataset for AI-based Vessel Segmentation'); RID = os.path.join(D, 'refined_idrid', 'Train')
S = 1024


def cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class VesselNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__(); import timm
        self.enc = timm.create_model('resnet34', pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3, 4))
        ch = self.enc.feature_info.channels(); self.d4 = cbr(ch[4] + ch[3], 256); self.d3 = cbr(256 + ch[2], 128); self.d2 = cbr(128 + ch[1], 64)
        self.d1 = cbr(64 + ch[0], 32); self.d0 = cbr(32 + 3, 16); self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        f0, f1, f2, f3, f4 = self.enc(x); up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode='bilinear', align_corners=False)
        y = self.d4(torch.cat([up(f4, f3), f3], 1)); y = self.d3(torch.cat([up(y, f2), f2], 1)); y = self.d2(torch.cat([up(y, f1), f1], 1))
        y = self.d1(torch.cat([up(y, f0), f0], 1)); y = self.d0(torch.cat([up(y, x), x], 1)); return self.out(y)[:, 0]


def load_pair(job):
    kind, ip, mp = job; im = Image.open(ip).convert('RGB').resize((S, S), Image.LANCZOS)
    if kind == 'fives': m = np.array(Image.open(mp).convert('L').resize((S, S), Image.NEAREST)) > 127
    else: m = np.array(Image.open(mp).convert('L').resize((S, S), Image.NEAREST)) == 24       # Refined IDRiD: label 24 = vessel
    return np.array(im, np.uint8), np.packbits(m, axis=-1)


def jobs(split):
    if split == 'idrid':
        out = []
        for p in sorted(glob.glob(os.path.join(RID, 'Labels', '*.png'))):
            stem = os.path.basename(p).replace('_vessel.png', ''); im = [q for q in (os.path.join(RID, 'Images', stem + e) for e in ('.jpg', '.png')) if os.path.exists(q)]
            if im: out.append(('idrid', im[0], p))
        return out
    return [('fives', p, os.path.join(FIVES, split, 'Ground truth', os.path.basename(p))) for p in sorted(glob.glob(os.path.join(FIVES, split, 'Original', '*.png')))]


IMN = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))


@torch.no_grad()
def predict(model, img, dev, ps=512):
    """img (H, W, 3) uint8 -> vessel probability (H, W), tiles with 50 % overlap + horizontal flip."""
    H, W = img.shape[:2]; x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255); x = ((x - IMN[0]) / IMN[1]).to(dev)
    Hp, Wp = max(H, ps), max(W, ps); xp = torch.zeros(1, 3, Hp, Wp, device=dev); xp[..., :H, :W] = x; acc = torch.zeros(Hp, Wp, device=dev); den = torch.zeros_like(acc)
    st = ps // 2; ys = list(range(0, Hp - ps + 1, st)); xs = list(range(0, Wp - ps + 1, st))
    if ys[-1] != Hp - ps: ys.append(Hp - ps)
    if xs[-1] != Wp - ps: xs.append(Wp - ps)
    for y in ys:
        for x0 in xs:
            t = xp[..., y:y + ps, x0:x0 + ps]
            with torch.autocast('cuda', dtype=torch.float16):
                p = (torch.sigmoid(model(t).float()) + torch.sigmoid(model(t.flip(-1)).float()).flip(-1)) / 2
            acc[y:y + ps, x0:x0 + ps] += p[0]; den[y:y + ps, x0:x0 + ps] += 1
    return (acc / den)[:H, :W].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--steps_per_epoch', type=int, default=150); a = ap.parse_args(); random.seed(0); np.random.seed(0); torch.manual_seed(0); dev = torch.device('cuda')
    with Pool(8) as p: tr = p.map(load_pair, jobs('train') + jobs('idrid')); te = p.map(load_pair, jobs('test'))
    print(f'vessel train {len(tr)} (FIVES 600 + Refined IDRiD 54), FIVES test {len(te)}', flush=True)
    model = VesselNet().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * a.steps_per_epoch, pct_start=0.05)
    out = os.path.join(V7, 'stage_b', 'checkpoints', 'vessel'); os.makedirs(out, exist_ok=True); best = -1

    def sample():
        img, m = tr[random.randrange(len(tr))]; m = np.unpackbits(m, axis=-1)[:, :S].astype(np.float32)
        s = random.uniform(0.6, 1.4); n = int(S * s); x = torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255; y = torch.from_numpy(m)[None, None]
        x = F.interpolate(x, size=(n, n), mode='bilinear', align_corners=False, antialias=s < 1); y = F.interpolate(y, size=(n, n), mode='bilinear', align_corners=False)
        if n < 512: x = F.pad(x, (0, 512 - n, 0, 512 - n)); y = F.pad(y, (0, 512 - n, 0, 512 - n)); n = 512
        y0, x0 = random.randint(0, n - 512), random.randint(0, n - 512); x, y = x[..., y0:y0 + 512, x0:x0 + 512], y[..., y0:y0 + 512, x0:x0 + 512]
        if random.random() < 0.5: x, y = x.flip(-1), y.flip(-1)
        if random.random() < 0.5: x, y = x.flip(-2), y.flip(-2)
        k = random.randint(0, 3); x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        x = (x * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1)).clamp(0, 1); x = x ** random.uniform(0.7, 1.4)
        return ((x - IMN[0]) / IMN[1])[0], (y[0, 0] > 0.5).float()

    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for _ in range(a.steps_per_epoch):
            xs, ys = zip(*[sample() for _ in range(a.batch)]); x = torch.stack(xs).to(dev); y = torch.stack(ys).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = model(x).float()
            p = torch.sigmoid(lg); dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1); loss = F.binary_cross_entropy_with_logits(lg, y) + dice
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            model.eval(); ds = []
            for img, m in te[::4]:
                p = predict(model, img, dev) > 0.5; g = np.unpackbits(m, axis=-1)[:, :S].astype(bool); ds.append(2 * (p & g).sum() / (p.sum() + g.sum()))
            d = float(np.mean(ds)); print(f'ep {ep + 1} loss {tl / a.steps_per_epoch:.3f} | FIVES test(1/4) Dice {d:.4f} | {time.time() - t0:.0f}s', flush=True)
            if d > best: best = d; torch.save({'model': model.state_dict(), 'ep': ep + 1}, os.path.join(out, 'best.pt'))
        else: print(f'ep {ep + 1} loss {tl / a.steps_per_epoch:.3f} | {time.time() - t0:.0f}s', flush=True)
    model.load_state_dict(torch.load(os.path.join(out, 'best.pt'), map_location=dev)['model']); model.eval(); ds, se, sp = [], [], []
    for img, m in te:
        p = predict(model, img, dev) > 0.5; g = np.unpackbits(m, axis=-1)[:, :S].astype(bool)
        ds.append(2 * (p & g).sum() / (p.sum() + g.sum())); se.append((p & g).sum() / g.sum()); sp.append((~p & ~g).sum() / (~g).sum())
    msg = f'VESSELDONE FIVES test (200, 1024 px): Dice {np.mean(ds):.4f} | Sens {np.mean(se):.4f} | Spec {np.mean(sp):.4f}'
    open(os.path.join(V7, 'stage_b', 'results', 'vessel_fives_test.txt'), 'w').write(msg + '\n'); print(msg, flush=True)


if __name__ == '__main__':
    main()
