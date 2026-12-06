"""P3-E6 (protocol_log 2026-11-30): Messidor-2 external zero-shot DR grading, system as v7 ext_idrid_c.py (nothing fitted on Messidor-2)."""
import os, re, sys, json
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from sklearn.metrics import cohen_kappa_score, roc_auc_score
L9 = '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/pipeline/lib'; sys.path.insert(0, L9); os.environ['RETINA_SIZE'] = '800'
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/stage_c')
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; R7 = f'{V7}/stage_c/results'
CK = f'{V7}/stage_c/checkpoints'; CKB = f'{V7}/stage_b/checkpoints'; M2D = '/mnt/cuanet/folder2/disk2/data/messidor2'; OUT = f'{N}/results/stage_c'; W = 0.25
LIMIT = int(os.environ.get('LIMIT', '0'))


def fov(im):
    r = np.array(im.convert('RGB'))[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99)); cols = np.where(m.mean(0) > 0.02)[0]; rows = np.where(m.mean(1) > 0.02)[0]
    return float(max(cols[-1] - cols[0], rows[-1] - rows[0])) if len(cols) and len(rows) else float(max(im.size))


def main():
    d = pd.read_csv(f'{M2D}/messidor_data.csv'); d = d[d.adjudicated_gradable == 1].dropna(subset=['adjudicated_dr_grade'])
    import glob; idx = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in glob.glob(f'{M2D}/images/**/*', recursive=True) if os.path.isfile(p)}
    names = [os.path.splitext(f)[0] for f in d.image_id]; lab = dict(zip(names, d.adjudicated_dr_grade.astype(int))); names = sorted(names)[: LIMIT or None]
    tag = f'messidor2{"_lim" + str(LIMIT) if LIMIT else ""}'; dev = torch.device('cuda')
    pf = f'{OUT}/gradeprobs_cnnv10_ens2_{tag}.npz'
    if not os.path.exists(pf):
        import cache_retina as CR, train_cnn_v8 as T
        od = f'{N}/derived/messidor2_retina800'; os.makedirs(od, exist_ok=True)
        for n in names:
            p = f'{od}/{n}.jpg'
            if not os.path.exists(p): CR.crop_square(Image.open(idx[n.lower()]).convert('RGB')).save(p, quality=95)
        items = [(f'{od}/{n}.jpg', 0, n) for n in names]; P = 0
        for t in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1'):
            m = timm.create_model('convnext_small.fb_in22k_ft_in1k', pretrained=False, num_classes=6).to(dev); m.load_state_dict(torch.load(f'{CK}/{t}/best.pt', map_location=dev, weights_only=False)['model_state']); m.eval()
            Pt, Nm, _ = T.probs(m, torch.utils.data.DataLoader(T.DS(items, 768, False, False), batch_size=8, shuffle=False, num_workers=2), dev, tta=True)
            assert list(Nm) == list(names); P = P + Pt / 2; del m; torch.cuda.empty_cache()
        np.savez(pf, names=np.array(names), probs=P); print('image branch done', flush=True)
    ef = f'{OUT}/evidence_v8ens6_{tag}.csv'
    if not os.path.exists(ef):
        import evidence_v8 as EV
        models = EV.build_models([f'{CKB}/ma_{k}_s{s}/best.pt' for k in ('pbr', 'vapbr') for s in range(3)], dev); vn = EV.VesselNet(pretrained=False).to(dev).eval()
        vn.load_state_dict(torch.load(f'{CKB}/vessel/best.pt', map_location=dev)['model']); rows = []
        for i, n in enumerate(names):
            im = Image.open(idx[n.lower()]).convert('RGB'); sc = 0.27 * 3411.0 / fov(im)
            im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS); arr = np.array(im, np.uint8); P = []
            for m in models:
                p = EV.tiled_probs([m], arr, ps=512, overlap=0.0, flips=False)
                if hasattr(m, 'pbr_heat'):
                    _, heat, off, logr = EV.tiled_pbr(m, arr, EV.IMN, EV.gauss, ps=512, overlap=0.0, dev='cuda'); cx, cy, r, s = EV.decode(heat, off, logr)
                    p[0] = (1 - W) * p[0] + W * EV.render(cx, cy, r, s, 1.0, 1.0, arr.shape[0], arr.shape[1])
                P.append(p)
            P = np.stack(P); pm, ps = P.mean(0), P.std(0); gray = np.array(im.convert('L')); ves = EV.vessel_predict(vn, arr, dev)
            rows.append({'filename': n, **EV.features(pm, gray), **EV.extra(pm, ps, ves, gray)})
            if (i + 1) % 100 == 0: print('evidence', i + 1, len(names), flush=True)
        pd.DataFrame(rows).to_csv(ef, index=False)
    import fusion_v6 as F6; from fusion_v8 import load_ev   # imported only now: fusion_v6 sets torch default dtype to float64 (breaks fp16 segmentation)
    z = np.load(pf); Pi = dict(zip(z['names'], z['probs'])); ev = pd.read_csv(ef).set_index('filename')
    for c in ev.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): ev[c] = np.log1p(ev[c].clip(lower=0))
    y = np.array([lab[n] for n in names])
    vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
    vn_ = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn_])
    Xv = evv.loc[vn_].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd; Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn_]) + 1e-8)
    Xt = (ev.loc[names, list(evv.columns)].values - mu) / sd; Pt = np.stack([Pi[n] for n in names]); Lt = np.log(Pt[:, :5] / Pt[:, :5].sum(1, keepdims=True) + 1e-8)
    m1 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, False), True, False); P1 = F6.predict(m1, Lt, Xt, True, False)
    m2 = F6.fit(Lv, Xv, yv, F6.cv_lambda(Lv, Xv, yv, True, True), True, True); P2 = F6.predict(m2, Lt, Xt, True, True)
    def mets(P, ii):
        p = P[ii].argmax(1); yy = y[ii]; yr, pr = yy >= 2, p >= 2; g1 = yy == 1
        return dict(qwk=cohen_kappa_score(yy, p, weights='quadratic'), acc=(p == yy).mean(), mild_sens=(p[g1] == 1).mean() if g1.any() else np.nan,
                    ref_sens=(pr & yr).sum() / yr.sum(), ref_spec=(~pr & ~yr).sum() / (~yr).sum(), ref_auroc=roc_auc_score(yr, P[ii][:, 2:].sum(1)))
    all_ = np.arange(len(y)); res = {'n': int(len(y)), 'grades': np.bincount(y, minlength=5).tolist(), 'M1': mets(P1, all_), 'M2': mets(P2, all_)}
    rng = np.random.default_rng(0); D = []
    for _ in range(2000):
        ii = rng.integers(0, len(y), len(y)); a, b = mets(P1, ii), mets(P2, ii); D.append([b[k] - a[k] for k in ('qwk', 'mild_sens', 'ref_sens', 'ref_spec', 'ref_auroc')])
    D = np.array(D); res['M2-M1_ci'] = {k: [float(np.nanpercentile(D[:, j], 2.5)), float(np.nanpercentile(D[:, j], 97.5))] for j, k in enumerate(('qwk', 'mild_sens', 'ref_sens', 'ref_spec', 'ref_auroc'))}
    res['pred_hist'] = {'M1': np.bincount(P1.argmax(1), minlength=5).tolist(), 'M2': np.bincount(P2.argmax(1), minlength=5).tolist()}
    json.dump(res, open(f'{OUT}/P3-E6_{tag}.json', 'w'), indent=1, default=float); print(json.dumps(res, default=float)); print('P3E6DONE', flush=True)


if __name__ == '__main__':
    main()
