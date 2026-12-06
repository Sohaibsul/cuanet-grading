"""[v8 copy, 2026-10-22: --no_fgadr trains on DDR only (thesis-proposal datasets); outputs under CUA-Net-v7_novelty/stage_c.]
Stage C v6 image branch: ConvNeXt-S (ImageNet-22k) DR grading on DDR, trained on the whole train split (+ FGADR images, as the best v5
recipe clsB: sqrt-balanced sampling, strong augmentation for rare grades).
Changes against v5 (new_runs/stage_c/train_oof_cnn_v2.py):
  * retina-cropped, square-padded inputs (cache_retina.py) instead of stretching the whole photograph to 512 x 512
  * epoch chosen by the 5-class QWK on gradable validation images (v5 used a 6-class QWK in which "ungradable" counted as grade 5)
  * one model on the full train split; valid / test probabilities with horizontal-flip TTA saved for Stage C
Crash safe (latest.pt every epoch, resumed). Writes stage_c/results/gradeprobs_cnnv6/{valid,test}.npz (names, probs[6]).
v7 options (2026-10-21, defaults reproduce v6): --retina 800 (higher-resolution cache), --img_size 768, --arch (any timm model), --tag (output
folder gradeprobs_<tag>), --grad_accum."""
import argparse, csv, json, os, random, time
import numpy as np, torch, torch.nn as nn, timm
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; OLD = os.path.expanduser('~/Desktop/CUA-Net')
RC = os.path.join(V6, 'cache', 'ddr_grading_retina576'); FC = os.path.join(V6, 'cache', 'fgadr_retina576'); IMN = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]); RARE = {1, 3, 4}


def ddr_items(split):
    out = []
    for l in open(f'{OLD}/data/ddr/DDR-dataset/DR_grading/{split}.txt'):
        p = l.split()
        if len(p) == 2: out.append((os.path.join(RC, split, os.path.splitext(p[0])[0] + '.jpg'), int(p[1]), p[0]))
    return out


class DS(Dataset):
    def __init__(self, items, size, train, strong):
        self.items, self.size, self.train, self.strong = items, size, train, strong

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        path, g, name = self.items[i]; img = Image.open(path).convert('RGB')
        if self.train:
            p = 0.8 if g in RARE else 0.3
            if self.strong and random.random() < p:
                w, h = img.size; s = random.uniform(0.75, 1.0); cw = int(w * s); x0, y0 = random.randint(0, w - cw), random.randint(0, h - cw); img = img.crop((x0, y0, x0 + cw, y0 + cw))
            img = img.resize((self.size, self.size), Image.BILINEAR)
            if random.random() < 0.5: img = TF.hflip(img)
            if random.random() < 0.5: img = TF.vflip(img)
            img = TF.rotate(img, random.uniform(-30, 30), interpolation=TF.InterpolationMode.BILINEAR)
            img = TF.adjust_contrast(TF.adjust_brightness(img, random.uniform(0.8, 1.2)), random.uniform(0.8, 1.2))
            if self.strong and random.random() < p * 0.6: img = TF.adjust_gamma(img, random.uniform(0.8, 1.25))
            if self.strong and random.random() < p * 0.4: img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
        else: img = img.resize((self.size, self.size), Image.BILINEAR)
        return {'image': TF.normalize(TF.to_tensor(img), IMN[0], IMN[1]), 'grade': torch.tensor(g), 'name': name}


@torch.no_grad()
def probs(model, dl, dev, tta=True):
    model.eval(); P, N, Y = [], [], []
    for b in dl:
        x = b['image'].to(dev)
        with torch.autocast(dev.type, enabled=dev.type == 'cuda'):
            lg = model(x).float().softmax(1)
            if tta: lg = (lg + model(torch.flip(x, dims=(3,))).float().softmax(1)) / 2
        P.append(lg.cpu().numpy()); N += list(b['name']); Y += b['grade'].tolist()
    return np.concatenate(P), np.array(N), np.array(Y)


def qwk5(P, Y):
    m = Y < 5; p = P[m][:, :5].argmax(1); return cohen_kappa_score(Y[m], p, weights='quadratic'), float((p == Y[m]).mean()), f1_score(Y[m], p, average='macro')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(V6, 'stage_c', 'checkpoints', 'cnnv6')); ap.add_argument('--epochs', type=int, default=15); ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--img_size', type=int, default=512); ap.add_argument('--batch', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--smoke', type=int, default=0, help='CPU/GPU smoke test with this many images'); ap.add_argument('--retina', type=int, default=576)
    ap.add_argument('--arch', default='convnext_small.fb_in22k_ft_in1k'); ap.add_argument('--tag', default='cnnv6'); ap.add_argument('--grad_accum', type=int, default=1); ap.add_argument('--no_fgadr', action='store_true'); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
    global RC, FC; RC = os.path.join(V6, 'cache', f'ddr_grading_retina{a.retina}'); FC = os.path.join(V6, 'cache', f'fgadr_retina{a.retina}')
    os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    tr = ddr_items('train'); n_ddr = len(tr)
    for r in ([] if a.no_fgadr else csv.reader(open(f'{OLD}/data/fgadr/FGADR-Seg-set_Release/Seg-set/DR_Seg_Grading_Label.csv'))):
        if len(r) == 2: tr.append((os.path.join(FC, os.path.splitext(r[0])[0] + '.jpg'), int(r[1]), r[0]))
    va, te = ddr_items('valid'), ddr_items('test')
    if a.smoke: tr, va, te, a.epochs = tr[:a.smoke] + tr[-a.smoke:], va[:a.smoke], te[:a.smoke], 1
    cnt = np.bincount([g for _, g, _ in tr], minlength=6); print(f'train {len(tr)} (DDR {n_ddr}) grade counts {cnt.tolist()} | valid {len(va)} | test {len(te)} | device {dev}', flush=True)
    w = [1.0 / np.sqrt(cnt[g]) for _, g, _ in tr]
    tl = DataLoader(DS(tr, a.img_size, True, True), batch_size=a.batch, sampler=WeightedRandomSampler(w, num_samples=len(tr), replacement=True), num_workers=a.workers, drop_last=True)
    vl = DataLoader(DS(va, a.img_size, False, False), batch_size=16, shuffle=False, num_workers=4)
    model = timm.create_model(a.arch, pretrained=True, num_classes=6, drop_path_rate=0.1); model.set_grad_checkpointing(True); model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda'); lossf = nn.CrossEntropyLoss(); st = dict(best=-1.0, bad=0, hist=[], epoch=0); lp = f'{a.out}/latest.pt'
    if os.path.exists(lp) and not a.smoke:
        s = torch.load(lp, map_location=dev, weights_only=False); model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler']); st = s['st']; print('RESUMED after epoch', st['epoch'], flush=True)
    for ep in range(st['epoch'], a.epochs):
        if os.path.exists(f'{a.out}/DONE'): break
        model.train(); t0 = time.time(); run = 0.0; nb = 0
        opt.zero_grad()
        for i, b in enumerate(tl):
            with torch.autocast(dev.type, enabled=dev.type == 'cuda'): loss = lossf(model(b['image'].to(dev)), b['grade'].to(dev))
            scaler.scale(loss / a.grad_accum).backward(); run += loss.item(); nb += 1
            if (i + 1) % a.grad_accum == 0: scaler.step(opt); scaler.update(); opt.zero_grad()
        sched.step(); P, _, Y = probs(model, vl, dev, tta=False); q, acc, f1 = qwk5(P, Y); st['hist'].append(dict(epoch=ep + 1, loss=run / max(nb, 1), val_qwk5=q, val_acc5=acc, val_f15=f1, sec=time.time() - t0))
        print(f'Epoch {ep+1}/{a.epochs} loss {run/max(nb,1):.3f} | valid (grades 0-4) QWK {q:.4f} acc {acc:.4f} macroF1 {f1:.3f} | {time.time()-t0:.0f}s', flush=True)
        q = q if q == q else -1.0                         # NaN (degenerate tiny validation) counts as worst
        if q > st['best'] or not os.path.exists(f'{a.out}/best.pt'): st['best'], st['bad'] = q, 0; torch.save({'model_state': model.state_dict(), 'epoch': ep + 1, 'val_qwk5': q}, f'{a.out}/best.pt.tmp'); os.replace(f'{a.out}/best.pt.tmp', f'{a.out}/best.pt')
        else: st['bad'] += 1
        st['epoch'] = ep + 1; torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'st': st}, lp + '.tmp'); os.replace(lp + '.tmp', lp)
        json.dump(st['hist'], open(f'{a.out}/history.json', 'w'), indent=1)
        if st['bad'] >= a.patience: print('early stop', flush=True); break
    if not a.smoke: open(f'{a.out}/DONE', 'w').write(str(st['best']))
    model.load_state_dict(torch.load(f'{a.out}/best.pt', map_location=dev, weights_only=False)['model_state']); od = os.path.join(V7, 'stage_c', 'results', f'gradeprobs_{a.tag}' + ('_smoke' if a.smoke else '')); os.makedirs(od, exist_ok=True)
    for nm, it in (('valid', va), ('test', te)):
        P, N, Y = probs(model, DataLoader(DS(it, a.img_size, False, False), batch_size=16, shuffle=False, num_workers=4), dev, tta=True); np.savez(f'{od}/{nm}.npz', names=N, probs=P)
        q, acc, f1 = qwk5(P, Y); print(f'{nm} (grades 0-4, hflip TTA): QWK {q:.4f} acc {acc:.4f} macroF1 {f1:.3f}', flush=True)
    print('CNNV6DONE best valid QWK5', st['best'], flush=True)


if __name__ == '__main__':
    main()
