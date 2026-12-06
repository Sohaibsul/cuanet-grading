"""Stage C Amendment 18 (2026-10-27): external test of the v11 system on the IDRiD Disease-Grading TEST set (103 images, ICDR grades
0-4). IDRiD grading images are used for TESTING ONLY: nothing is trained, tuned or calibrated on them.
  * image branch = cnnv10_ens2 (mean of cnnv9_ddronly768 and cnnv10_ddronly768_s1, hflip TTA), same retina crop (800) and size (768)
  * lesion evidence = the v8ens6 Stage B ensemble (DDR-only PBR + VA-PBR, never trained on IDRiD), w 0.25 as for DDR; image scale 0.27
    (the scale chosen earlier for these DDR models on the IDRiD segmentation TRAIN split, results/idrid_chosen_scale_w.txt)
  * fusion M1 / M2 fitted on DDR validation exactly as ablation_c.py / fusion_v8.py, applied unchanged
Metrics: QWK, accuracy, mild-DR sensitivity, referable DR (>= 2) sensitivity / specificity / AUROC, at 100 % and 80 % coverage; paired
bootstrap M2 - M1. Writes stage_c/results/EXT_IDRID_C.md (+ gradeprobs_cnnv10_ens2/idrid_test.npz, evidence_v8ens6_idridtest.csv)."""
import os, sys
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from sklearn.metrics import cohen_kappa_score, roc_auc_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; HERE = os.path.dirname(os.path.abspath(__file__))
R7 = os.path.join(V7, 'stage_c', 'results'); CK = os.path.join(V7, 'stage_c', 'checkpoints'); CKB = os.path.join(V7, 'stage_b', 'checkpoints')
G = os.path.expanduser('~/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'); IMD = os.path.join(G, '1. Original Images', 'b. Testing Set')
LAB = os.path.join(G, '2. Groundtruths', 'b. IDRiD_Disease Grading_Testing Labels.csv'); SCALE, W = 0.27, 0.25
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))


def labels():
    d = pd.read_csv(LAB); d = d[d.columns[:2]].dropna(); return {str(n).strip(): int(g) for n, g in zip(d.iloc[:, 0], d.iloc[:, 1])}


def image_branch(names):
    os.environ['RETINA_SIZE'] = '800'; import cache_retina as CR; import train_cnn_v8 as T
    od = os.path.join(V7, 'cache', 'idrid_grading_retina800'); os.makedirs(od, exist_ok=True)
    for n in names:
        p = os.path.join(od, n + '.jpg')
        if not os.path.exists(p): CR.crop_square(Image.open(os.path.join(IMD, n + '.jpg')).convert('RGB')).save(p, quality=95)
    items = [(os.path.join(od, n + '.jpg'), 0, n) for n in names]; dev = torch.device('cuda'); P = 0
    for t in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1'):
        m = timm.create_model('convnext_small.fb_in22k_ft_in1k', pretrained=False, num_classes=6).to(dev)
        m.load_state_dict(torch.load(os.path.join(CK, t, 'best.pt'), map_location=dev, weights_only=False)['model_state']); m.eval()
        Pt, N, _ = T.probs(m, torch.utils.data.DataLoader(T.DS(items, 768, False, False), batch_size=8, shuffle=False, num_workers=2), dev, tta=True)
        assert list(N) == list(names); P = P + Pt / 2; del m; torch.cuda.empty_cache()
    np.savez(os.path.join(R7, 'gradeprobs_cnnv10_ens2', 'idrid_test.npz'), names=np.array(names), probs=P); return P


def evidence(names):
    out = os.path.join(R7, 'evidence_v8ens6_idridtest.csv')
    if os.path.exists(out): return pd.read_csv(out).set_index('filename')
    import evidence_v8 as EV
    cks = [os.path.join(CKB, f'ma_{k}_s{s}', 'best.pt') for k in ('pbr', 'vapbr') for s in range(3)]; dev = torch.device('cuda')
    models = EV.build_models(cks, dev); vn = EV.VesselNet(pretrained=False).to(dev).eval()
    vn.load_state_dict(torch.load(os.path.join(V7, 'stage_b', 'checkpoints', 'vessel', 'best.pt'), map_location=dev)['model']); rows = []
    for n in names:
        im = Image.open(os.path.join(IMD, n + '.jpg')).convert('RGB'); im = im.resize((round(im.width * SCALE), round(im.height * SCALE)), Image.LANCZOS); arr = np.array(im, np.uint8); P = []
        for m in models:
            p = EV.tiled_probs([m], arr, ps=512, overlap=0.0, flips=False)
            if hasattr(m, 'pbr_heat'):
                _, heat, off, logr = EV.tiled_pbr(m, arr, EV.IMN, EV.gauss, ps=512, overlap=0.0, dev='cuda'); cx, cy, r, s = EV.decode(heat, off, logr)
                p[0] = (1 - W) * p[0] + W * EV.render(cx, cy, r, s, 1.0, 1.0, arr.shape[0], arr.shape[1])
            P.append(p)
        P = np.stack(P); pm, ps = P.mean(0), P.std(0); gray = np.array(im.convert('L')); ves = EV.vessel_predict(vn, arr, dev)
        rows.append({'filename': n, **EV.features(pm, gray), **EV.extra(pm, ps, ves, gray)})
    df = pd.DataFrame(rows); df.to_csv(out, index=False); return df.set_index('filename')


def mets(y, p, P):
    g1 = y == 1; yr, pr = y >= 2, p >= 2
    return np.array([cohen_kappa_score(y, p, weights='quadratic'), (p == y).mean(), (p[g1] == 1).mean() if g1.any() else np.nan, (pr & yr).sum() / max(yr.sum(), 1),
                     (~pr & ~yr).sum() / max((~yr).sum(), 1), roc_auc_score(yr, P[:, 2:].sum(1)) if 0 < yr.mean() < 1 else np.nan])


def main():
    lab = labels(); names = sorted(n for n in lab if os.path.exists(os.path.join(IMD, n + '.jpg'))); y = np.array([lab[n] for n in names])
    Pi = image_branch(names); ev = evidence(names)
    import fusion_v6 as F6, re; from fusion_v8 import load_ev   # after inference: fusion_v6 sets torch default dtype to float64
    for c in ev.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
    vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); z = np.load(os.path.join(R7, 'gradeprobs_cnnv10_ens2', 'valid.npz')); gp = dict(zip(z['names'], z['probs']))
    vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
    Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd; Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8)
    Xt = (ev.loc[names, list(evv.columns)].values - mu) / sd; Lt = np.log(Pi[:, :5] / Pi[:, :5].sum(1, keepdims=True) + 1e-8)
    m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False); P1 = F6.predict(m1, Lt, Xt, True, False)
    m2 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, True), True, True); P2 = F6.predict(m2, Lt, Xt, True, True)
    L = ['# Stage C Amendment 18: external test on IDRiD Disease Grading (test only)', '', f'{len(y)} images, grades: ' + ', '.join(f'{g}: {(y == g).sum()}' for g in range(5)), '',
         '| Model | Coverage | QWK | Accuracy | Mild-DR sens | Referable sens / spec | Referable AUROC |', '|---|---|---|---|---|---|---|']
    for nm, P in (('Image only (M1, calibrated on DDR)', P1), ('Image + evidence (M2)', P2)):
        for cov in (1.0, 0.8):
            k = np.argsort(-P.max(1))[:int(round(cov * len(y)))]; m = mets(y[k], P[k].argmax(1), P[k])
            L.append(f'| {nm} | {cov:.0%} | {m[0]:.3f} | {100 * m[1]:.1f} | {100 * m[2]:.1f}% | {100 * m[3]:.1f} / {100 * m[4]:.1f} | {m[5]:.3f} |')
    rng = np.random.default_rng(0); p1, p2 = P1.argmax(1), P2.argmax(1); d = []
    for _ in range(2000):
        ix = rng.integers(0, len(y), len(y)); d.append(mets(y[ix], p2[ix], P2[ix]) - mets(y[ix], p1[ix], P1[ix]))
    d = np.array(d); q = np.nanpercentile(d, [2.5, 97.5], 0); dv = mets(y, p2, P2) - mets(y, p1, P1)
    L += ['', f'- M2 - M1: QWK {dv[0]:+.3f} [{q[0, 0]:+.3f}, {q[1, 0]:+.3f}] | mild-DR sens {100 * dv[2]:+.1f} [{100 * q[0, 2]:+.1f}, {100 * q[1, 2]:+.1f}] | referable AUROC {dv[5]:+.3f} [{q[0, 5]:+.3f}, {q[1, 5]:+.3f}]']
    open(os.path.join(R7, 'EXT_IDRID_C.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('EXTCDONE')


if __name__ == '__main__':
    main()
