"""CUA-Net end-to-end on ONE colour fundus image (thesis demo, T-E1, protocol_log 2026-12-06).
Same structure as the v9 pipeline (cuanet_pipeline_v9_orig.py) but with the FINAL Paper 3 components:
  1 image branch   : cnnv10_ens2 (2 ConvNeXt-S, 768 px retina crop, hflip TTA); class 5 = ungradable (threshold 0.117, as v9)
  2 lesion module  : v8ens6 (3 PBR + 3 VA-PBR, MA blend w 0.25) + vessel network -> MA/HE/EX/SE maps, seed SD, 44 evidence features
  3 thickness      : FundusThick (5 OLIVES folds) on the RED channel of the central 30 degrees (ft_channel.py, FT_CHANNEL=red) -> 8 features
  4 fusion         : M2+OCT, fitted on DDR validation exactly as p3e8_final_tables.py; referral if top probability < validation 20 % quantile
usage: python cuanet_pipeline_v10.py image.jpg out_prefix [--scale 0.58 | --fov]   -> out_prefix.json + out_prefix.npz (maps)"""
import os, sys, re, json, argparse, time, pickle
import numpy as np, pandas as pd, torch, timm
from PIL import Image
D2 = '/mnt/cuanet/folder2/disk2'; P31 = f'{D2}/CUA-Net-v9_phase31'; V7 = f'{D2}/CUA-Net-v7_novelty'; N = f'{D2}/CUA-Net-v10_phase32'
sys.path.insert(0, f'{P31}/pipeline/lib'); sys.path.insert(0, f'{N}/code/stage_c')
R7 = f'{V7}/stage_c/results'; CKC = f'{V7}/stage_c/checkpoints'; CKB = f'{V7}/stage_b/checkpoints'; HERE = os.path.dirname(os.path.abspath(__file__))
GRADES = ['0 no DR', '1 mild NPDR', '2 moderate NPDR', '3 severe NPDR', '4 PDR']; Q_THR = 0.117; W = 0.25
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def fov(im):   # field-of-view diameter in pixels (as p3e6_messidor2.py)
    r = np.array(im)[:, :, 0].astype(np.float32); m = r > max(15.0, 0.08 * np.percentile(r, 99)); c = np.where(m.mean(0) > 0.02)[0]; w = np.where(m.mean(1) > 0.02)[0]
    return float(max(c[-1] - c[0], w[-1] - w[0])) if len(c) and len(w) else float(max(im.size))


def image_branch(img):
    os.environ['RETINA_SIZE'] = '800'; import cache_retina as CR, train_cnn_v8 as T
    tmp = os.environ.get('CUANET_TMP', '/tmp/_cuanet_crop.jpg'); CR.crop_square(img).save(tmp, quality=95); P = 0
    for t in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1'):
        m = timm.create_model('convnext_small.fb_in22k_ft_in1k', pretrained=False, num_classes=6).to(dev)
        m.load_state_dict(torch.load(f'{CKC}/{t}/best.pt', map_location=dev, weights_only=False)['model_state']); m.eval()
        Pt, _, _ = T.probs(m, torch.utils.data.DataLoader(T.DS([(tmp, 0, 'x')], 768, False, False), batch_size=1, num_workers=0), dev, tta=True); P = P + Pt[0] / 2
        del m; torch.cuda.empty_cache()
    return P


def lesions(img, scale):
    import evidence_v8 as EV
    models = EV.build_models([f'{CKB}/ma_{k}_s{s}/best.pt' for k in ('pbr', 'vapbr') for s in range(3)], dev)
    vn = EV.VesselNet(pretrained=False).to(dev).eval(); vn.load_state_dict(torch.load(f'{CKB}/vessel/best.pt', map_location=dev)['model'])
    im = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS); arr = np.array(im, np.uint8); P = []
    for m in models:
        p = EV.tiled_probs([m], arr, ps=512, overlap=0.0, flips=False)
        if hasattr(m, 'pbr_heat'):
            _, heat, off, logr = EV.tiled_pbr(m, arr, EV.IMN, EV.gauss, ps=512, overlap=0.0, dev=str(dev)); cx, cy, r, s = EV.decode(heat, off, logr)
            p[0] = (1 - W) * p[0] + W * EV.render(cx, cy, r, s, 1.0, 1.0, arr.shape[0], arr.shape[1])
        P.append(p)
    P = np.stack(P); pm, ps = P.mean(0), P.std(0); gray = np.array(im.convert('L')); ves = EV.vessel_predict(vn, arr, dev)
    feats = {**EV.features(pm, gray), **EV.extra(pm, ps, ves, gray)}; del models; torch.cuda.empty_cache(); return arr, pm, ps, ves, feats


def thickness(img):
    os.environ['FT_CHANNEL'] = 'red'; src = open(f'{N}/code/stage_a_dme/ft_channel.py').read(); g = {'__name__': 'ft'}
    argv = sys.argv; sys.argv = ['x', f'{V7}/stage_a/checkpoints/odf', f'{D2}/CUA-Net-v6_2026/cache/olives_u8_v2', '/dev/null', '/dev/null']
    exec(src.split('files = sorted(')[0], g); sys.argv = argv
    tmp = os.environ.get('CUANET_TMP_IR', '/tmp/_cuanet_in.png'); img.save(tmp); x = torch.tensor(g['prep'](tmp))[None].to(dev)
    yy, xx = np.mgrid[0:56, 0:56]; rr = np.hypot(yy - 28, xx - 28); disc, ring = torch.tensor(rr <= 3), torch.tensor((rr > 3) & (rr <= 9)); per, maps, sds = [], [], []
    with torch.no_grad():
        for k in range(5):
            m = g['EbrahimiUNet'](9); m.load_state_dict(torch.load(f'{V7}/stage_a/checkpoints/odf/odf_ebrx_fold{k}.pt', map_location='cpu', weights_only=False)['model']); m.to(dev).eval()
            mu, lv, bm = m(x); t = (mu * 60 + 280).cpu(); sd = (torch.exp(lv / 2) * 60).cpu(); pv = torch.sigmoid(torch.logsumexp(bm, 3).cpu() - np.log(56)).amax(2)
            per.append(torch.stack([t[:, disc].mean(1), t.mean((1, 2)), t.flatten(1).quantile(0.95, 1), t[:, ring].mean(1), sd[:, disc].mean(1), pv[:, 7], pv[:, 8]], 1)[0])
            maps.append(t[0].numpy()); sds.append(sd[0].numpy())
    per = torch.stack(per); f = per.mean(0).tolist()
    feats = dict(zip(['ft_cst', 'ft_mean', 'ft_p95', 'ft_inner', 'ft_sd_c', 'ft_drt', 'ft_irf'], f)); feats['ft_cst_spread'] = float(per[:, 0].std())
    return dict(feats=feats, thickness=np.mean(maps, 0), sigma=np.mean(sds, 0), ir=x[0, 0].cpu().numpy())


def fusion_model():
    """M2+OCT exactly as p3e8_final_tables.py (fitted on DDR validation once, cached)."""
    cache = f'{HERE}/fusion_p3final.pkl'
    if os.path.exists(cache): return pickle.load(open(cache, 'rb'))
    import fusion_v6 as F6; from fusion_v8 import load_ev
    stem = lambda s: os.path.splitext(str(s))[0].lower()
    vl = F6.labels('valid'); evv = load_ev('v8ens6', 'valid'); zv = np.load(f'{R7}/gradeprobs_cnnv10_ens2/valid.npz'); gp = dict(zip(zv['names'], zv['probs']))
    ftd = pd.read_csv(f'{N}/results/stage_c_red/ft_ddr_red.csv'); ftd.index = ftd.filename.map(stem); ftd = ftd.drop(columns='filename')
    vn = sorted(n for n, g in vl.items() if g < 5 and n not in F6.excluded() and n in evv.index and n in gp); yv = np.array([vl[n] for n in vn])
    Xv = evv.loc[vn].values; mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv = (Xv - mu) / sd
    Ov = ftd.loc[[stem(n) for n in vn]].values; mo, so = Ov.mean(0), Ov.std(0) + 1e-9; Ov = (Ov - mo) / so
    Lv = np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in vn]) + 1e-8); XOv = np.hstack([Xv, Ov])
    m3 = F6.fit(Lv, XOv, yv, F6.cv_lambda(Lv, XOv, yv, True, True), True, True)
    c80 = float(np.quantile(F6.predict(m3, Lv, XOv, True, True).max(1), 0.2))
    M = dict(model=m3, ecols=list(evv.columns), ocols=list(ftd.columns), mu=mu, sd=sd, mo=mo, so=so, c80=c80); pickle.dump(M, open(cache, 'wb')); return M


def fuse(M, ev_feats, oct_feats, gp):
    import fusion_v6 as F6
    row = pd.Series(ev_feats).astype(float)
    for c in M['ecols']:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): row[c] = np.log1p(max(row[c], 0.0))
    x = np.r_[(row[M['ecols']].values - M['mu']) / M['sd'], (np.array([oct_feats[c] for c in M['ocols']]) - M['mo']) / M['so']][None]
    L = np.log(gp[:5] / gp[:5].sum() + 1e-8)[None]
    return np.asarray(F6.predict(M['model'], L, x, True, True))[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('image'); ap.add_argument('out'); ap.add_argument('--scale', type=float, default=0.58)
    ap.add_argument('--fov', action='store_true', help='lesion scale from the field of view (non-DDR cameras), as for Messidor-2'); a = ap.parse_args()
    t0 = time.time(); img = Image.open(a.image).convert('RGB'); res = dict(image=os.path.basename(a.image))
    gp = image_branch(img); res['p_ungradable'] = float(gp[5])
    if gp[5] >= Q_THR:
        res['decision'] = 'ungradable image quality -> refer / retake'; json.dump(res, open(a.out + '.json', 'w'), indent=1); print(res); return
    scale = 0.27 * 3411.0 / fov(img) if a.fov else a.scale
    arr, pm, ps, ves, ev = lesions(img, scale); A = thickness(img); M = fusion_model(); p = fuse(M, ev, A['feats'], gp)
    g = int(p.argmax()); conf = float(p.max()); auto = conf >= M['c80']
    res.update(grade=g, grade_name=GRADES[g], grade_probs=[round(float(v), 5) for v in p], image_only_probs=[round(float(v), 5) for v in gp[:5] / gp[:5].sum()],
               confidence=conf, referral_threshold=M['c80'], decision=('auto-grade' if auto else 'refer to grader (low confidence)'), lesion_scale=scale,
               oct=dict(cst_um=A['feats']['ft_cst'], **{k: float(v) for k, v in A['feats'].items()}), seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out + '.json', 'w'), indent=1)
    np.savez_compressed(a.out + '.npz', arr=arr, pm=pm.astype(np.float16), ps=ps.astype(np.float16), ves=ves.astype(np.float16), thick=A['thickness'], sigma=A['sigma'], ir=A['ir'], p=p, gp=gp)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
