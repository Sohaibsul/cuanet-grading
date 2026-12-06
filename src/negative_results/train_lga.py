"""Stage C novelty (2026-10-22): Lesion-Guided Attention (LGA) grading network = Stage B -> Stage C link INSIDE the grading model.

Base: the v7 image branch cnnv7_cnxs768 (ConvNeXt-S ImageNet-22k, retina-cropped 800 cache, input 768, v6 recipe: DDR train + FGADR,
sqrt-balanced sampling, strong augmentation for rare grades, 15 epochs, epoch chosen on DDR validation QWK). Test QWK 0.905.
Added (our module): the Stage B lesion probability maps of the same image (MA, HE, EX, SE; v7 cache/lesion_maps800, B3 seed 0), transformed
with exactly the same crop / flip / rotation as the image, drive a lesion-attention pooling head on the last ConvNeXt feature map:
  * per lesion type k an attention map a_k = softmax(conv([avgpool(maps), maxpool(maps)])_k + log(maxpool(map_k) + eps)) over positions
    (the max-pool keeps tiny microaneurysms visible on the 24 x 24 grid);
  * z_k = sum_positions a_k * F (lesion-specific descriptors), concatenated with lesion statistics (mean / max / area > 0.5 per type);
  * logits = ConvNeXt head(F) + zero-initialised lesion head(z, stats): training starts as the base network and only adds lesion evidence.
The image pipeline (PIL operations and random draws) is identical to train_cnn_v6.DS, so the comparison with cnnv7_cnxs768 isolates the module.
NOTE: B3 was trained on the DDR lesion-segmentation images; DDR grading test images among them (and duplicates) are excluded in the
leakage-free evaluation (eval_lga.py), as in v6 Stage C. Writes CUA-Net-v7_novelty/stage_c/results/gradeprobs_<tag>/{valid,test}.npz."""
import argparse, csv, json, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
from train_cnn_v6 import qwk5, OLD, IMN, RARE  # noqa: E402
LM = os.path.join(V7, 'cache', 'lesion_maps800')


def items(split, rc):
    out = []
    for l in open(f'{OLD}/data/ddr/DDR-dataset/DR_grading/{split}.txt'):
        p = l.split()
        if len(p) == 2: st = os.path.splitext(p[0])[0]; out.append((os.path.join(rc, split, st + '.jpg'), os.path.join(LM, split, st + '.npz'), int(p[1]), p[0]))
    return out


class DS(Dataset):
    """train_cnn_v6.DS with the lesion maps carried through the same geometric operations (PIL 'F' images, same random draws)."""

    def __init__(self, items, size, train, strong):
        self.items, self.size, self.train, self.strong = items, size, train, strong

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        path, mp, g, name = self.items[i]; img = Image.open(path).convert('RGB')
        mm = np.load(mp)['maps'].astype(np.float32) / 255; ms = [Image.fromarray(m).resize(img.size, Image.BILINEAR) for m in mm]
        if self.train:
            p = 0.8 if g in RARE else 0.3
            if self.strong and random.random() < p:
                w, h = img.size; s = random.uniform(0.75, 1.0); cw = int(w * s); x0, y0 = random.randint(0, w - cw), random.randint(0, h - cw)
                img = img.crop((x0, y0, x0 + cw, y0 + cw)); ms = [m.crop((x0, y0, x0 + cw, y0 + cw)) for m in ms]
            img = img.resize((self.size, self.size), Image.BILINEAR); ms = [m.resize((self.size, self.size), Image.BILINEAR) for m in ms]
            if random.random() < 0.5: img = TF.hflip(img); ms = [TF.hflip(m) for m in ms]
            if random.random() < 0.5: img = TF.vflip(img); ms = [TF.vflip(m) for m in ms]
            a = random.uniform(-30, 30); img = TF.rotate(img, a, interpolation=TF.InterpolationMode.BILINEAR); ms = [TF.rotate(m, a, interpolation=TF.InterpolationMode.BILINEAR) for m in ms]
            img = TF.adjust_contrast(TF.adjust_brightness(img, random.uniform(0.8, 1.2)), random.uniform(0.8, 1.2))
            if self.strong and random.random() < p * 0.6: img = TF.adjust_gamma(img, random.uniform(0.8, 1.25))
            if self.strong and random.random() < p * 0.4: img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
        else: img = img.resize((self.size, self.size), Image.BILINEAR); ms = [m.resize((self.size, self.size), Image.BILINEAR) for m in ms]
        maps = torch.from_numpy(np.stack([np.asarray(m, np.float32) for m in ms]))
        maps = F.adaptive_max_pool2d(maps[None], self.size // 4)[0]                                      # 192 x 192, max keeps MA
        return {'image': TF.normalize(TF.to_tensor(img), IMN[0], IMN[1]), 'maps': maps, 'grade': torch.tensor(g), 'name': name}


class LGA(nn.Module):
    def __init__(self, arch, nles=4, ncls=6):
        super().__init__()
        self.bb = timm.create_model(arch, pretrained=True, num_classes=ncls, drop_path_rate=0.1); C = self.bb.num_features; self.K = nles
        self.att = nn.Sequential(nn.Conv2d(2 * nles, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, nles, 1)); nn.init.zeros_(self.att[2].weight); nn.init.zeros_(self.att[2].bias)
        self.znorm = nn.LayerNorm(C); self.proj = nn.Sequential(nn.Linear(nles * C + 3 * nles, 256), nn.GELU(), nn.Dropout(0.2)); self.les_head = nn.Linear(256, ncls)
        nn.init.zeros_(self.les_head.weight); nn.init.zeros_(self.les_head.bias)

    def forward(self, x, maps, return_att=False):
        f = self.bb.forward_features(x); logits = self.bb.forward_head(f); h, w = f.shape[-2:]
        mavg, mmax = F.adaptive_avg_pool2d(maps, (h, w)), F.adaptive_max_pool2d(maps, (h, w))
        A = (self.att(torch.cat([mavg, mmax], 1)) + torch.log(mmax + 1e-2)).flatten(2).float().softmax(-1)          # (B, K, hw)
        z = self.znorm(torch.einsum('bkn,bcn->bkc', A, f.flatten(2).float()))
        stats = torch.cat([maps.mean((2, 3)) * 10, maps.amax((2, 3)), (maps > 0.5).float().mean((2, 3)) * 10], 1)
        out = logits.float() + self.les_head(self.proj(torch.cat([z.flatten(1), stats.float()], 1)))
        return (out, A.view(-1, self.K, h, w)) if return_att else out


@torch.no_grad()
def probs(model, dl, dev, tta=True):
    model.eval(); P, N, Y = [], [], []
    for b in dl:
        x, m = b['image'].to(dev), b['maps'].to(dev)
        with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
            lg = model(x, m).float().softmax(1)
            if tta: lg = (lg + model(torch.flip(x, dims=(3,)), torch.flip(m, dims=(3,))).float().softmax(1)) / 2
        P.append(lg.cpu().numpy()); N += list(b['name']); Y += b['grade'].tolist()
    return np.concatenate(P), np.array(N), np.array(Y)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='lga768'); ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--img_size', type=int, default=768); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--retina', type=int, default=800); ap.add_argument('--arch', default='convnext_small.fb_in22k_ft_in1k'); ap.add_argument('--grad_accum', type=int, default=1)
    a = ap.parse_args(); out = os.path.join(V7, 'stage_c', 'checkpoints', a.tag + ('_smoke' if a.smoke else '')); os.makedirs(out, exist_ok=True)
    rc = os.path.join(V6, 'cache', f'ddr_grading_retina{a.retina}'); fc = os.path.join(V6, 'cache', f'fgadr_retina{a.retina}')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); random.seed(0); np.random.seed(0); torch.manual_seed(0)
    tr = items('train', rc); n_ddr = len(tr)
    for r in csv.reader(open(f'{OLD}/data/fgadr/FGADR-Seg-set_Release/Seg-set/DR_Seg_Grading_Label.csv')):
        if len(r) == 2: st = os.path.splitext(r[0])[0]; tr.append((os.path.join(fc, st + '.jpg'), os.path.join(LM, 'fgadr', st + '.npz'), int(r[1]), r[0]))
    va, te = items('valid', rc), items('test', rc)
    miss = [it[1] for it in tr + va + te if not os.path.exists(it[1])]; assert not miss, f'{len(miss)} lesion maps missing, e.g. {miss[:3]}'
    if a.smoke: tr, va, te, a.epochs = tr[:a.smoke] + tr[-a.smoke:], va[:a.smoke], te[:a.smoke], 1
    cnt = np.bincount([g for _, _, g, _ in tr], minlength=6); print(f'[{a.tag}] train {len(tr)} (DDR {n_ddr}) grade counts {cnt.tolist()} | valid {len(va)} | test {len(te)} | device {dev}', flush=True)
    w = [1.0 / np.sqrt(cnt[g]) for _, _, g, _ in tr]
    tl = DataLoader(DS(tr, a.img_size, True, True), batch_size=a.batch, sampler=WeightedRandomSampler(w, num_samples=len(tr), replacement=True), num_workers=a.workers, drop_last=True)
    vl = DataLoader(DS(va, a.img_size, False, False), batch_size=16, shuffle=False, num_workers=4)
    model = LGA(a.arch); model.bb.set_grad_checkpointing(True); model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda'); lossf = nn.CrossEntropyLoss(); st = dict(best=-1.0, bad=0, hist=[], epoch=0); lp = f'{out}/latest.pt'
    if os.path.exists(lp) and not a.smoke:
        s = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler']); st = s['st']; print('RESUMED after epoch', st['epoch'], flush=True)
    for ep in range(st['epoch'], a.epochs):
        if os.path.exists(f'{out}/DONE'): break
        model.train(); t0 = time.time(); run = 0.0; nb = 0; opt.zero_grad()
        for i, b in enumerate(tl):
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'): loss = lossf(model(b['image'].to(dev), b['maps'].to(dev)), b['grade'].to(dev))
            scaler.scale(loss / a.grad_accum).backward(); run += loss.item(); nb += 1
            if (i + 1) % a.grad_accum == 0: scaler.step(opt); scaler.update(); opt.zero_grad()
        sched.step(); P, _, Y = probs(model, vl, dev, tta=False); q, acc, f1 = qwk5(P, Y); st['hist'].append(dict(epoch=ep + 1, loss=run / max(nb, 1), val_qwk5=q, val_acc5=acc, val_f15=f1, sec=time.time() - t0))
        print(f'Epoch {ep+1}/{a.epochs} loss {run/max(nb,1):.3f} | valid (grades 0-4) QWK {q:.4f} acc {acc:.4f} macroF1 {f1:.3f} | lesion-head |W| {model.les_head.weight.abs().mean().item():.4f} | {time.time()-t0:.0f}s', flush=True)
        q = q if q == q else -1.0
        if q > st['best'] or not os.path.exists(f'{out}/best.pt'): st['best'], st['bad'] = q, 0; torch.save({'model_state': model.state_dict(), 'epoch': ep + 1, 'val_qwk5': q, 'args': vars(a)}, f'{out}/best.pt.tmp'); os.replace(f'{out}/best.pt.tmp', f'{out}/best.pt')
        else: st['bad'] += 1
        st['epoch'] = ep + 1; torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'st': st}, lp + '.tmp'); os.replace(lp + '.tmp', lp)
        json.dump(st['hist'], open(f'{out}/history.json', 'w'), indent=1)
        if st['bad'] >= a.patience: print('early stop', flush=True); break
    if not a.smoke: open(f'{out}/DONE', 'w').write(str(st['best']))
    model.load_state_dict(torch.load(f'{out}/best.pt', map_location=dev, weights_only=False)['model_state'])
    od = os.path.join(V7, 'stage_c', 'results', f'gradeprobs_{a.tag}' + ('_smoke' if a.smoke else '')); os.makedirs(od, exist_ok=True)
    for nm, it in (('valid', va), ('test', te)):
        P, N, Y = probs(model, DataLoader(DS(it, a.img_size, False, False), batch_size=16, shuffle=False, num_workers=4), dev, tta=True); np.savez(f'{od}/{nm}.npz', names=N, probs=P)
        q, acc, f1 = qwk5(P, Y); print(f'{nm} (grades 0-4, hflip TTA, all images): QWK {q:.4f} acc {acc:.4f} macroF1 {f1:.3f}', flush=True)
    print('LGADONE best valid QWK5', st['best'], flush=True)


if __name__ == '__main__':
    main()
