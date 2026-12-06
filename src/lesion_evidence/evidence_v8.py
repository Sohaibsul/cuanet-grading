"""Stage C v8 (2026-10-22): UNCERTAINTY- and VESSEL-AWARE lesion evidence for DDR grading images from a Stage B 3-seed ensemble.
Per image (preprocessing identical to evidence_v6: LANCZOS 0.58, tiles 512, no overlap, no flips):
  * the v6 evidence features (area fraction, mass, max, top-0.1 %, components, quadrant counts) on the ENSEMBLE MEAN map
    (MA channel = PBR blend (1 - w) p_seg + w p_render with the w chosen on Stage B validation)
  * uncertainty features (Stage B model disagreement = std of the 3 seeds): per lesion, mean std inside the predicted lesion,
    fraction of 'uncertain' lesion pixels (std > 0.15), number of CONFIDENT components (lesion pixels with std < 0.15)
  * vessel-aware MA features (learned vessel prior, train_vessel.py): MA components / area ON vs OFF the vessel tree (vessel p > 0.5,
    dilated 2 px) - an MA count that is not inflated by vessel crossings / vessel ends
usage: evidence_v8.py <tag> <w> <split> <ckpt1> <ckpt2> <ckpt3>  -> stage_c/results/evidence_<tag>_<split>.csv (resumable)."""
import os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy.ndimage import label, binary_dilation
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'
sys.path.insert(0, os.path.join(V7, 'stage_b', 'code')); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code')); sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
from pbr_model import tiled_pbr, decode, render  # noqa: E402
from va_model import install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, IMN, gauss  # noqa: E402
from evidence_v6 import features, ROOT  # noqa: E402
from train_vessel import VesselNet, predict as vessel_predict  # noqa: E402
CL = ['MA', 'HE', 'EX', 'SE']; U = 0.15


def extra(pm, ps, ves, gray):
    ret = gray > 15; row = {}
    for i, c in enumerate(CL):
        m = (pm[i] > 0.5) & ret; s = ps[i][m]
        row[f'{c}_u_mean'] = float(s.mean()) if s.size else 0.0; row[f'{c}_u_frac'] = float((s > U).mean()) if s.size else 0.0
        row[f'{c}_ncomp_conf'] = int(label(m & (ps[i] < U))[1])
    vm = binary_dilation(ves > 0.5, iterations=2); ma = (pm[0] > 0.5) & ret; lab, n = label(ma); on = 0
    if n:
        idx = np.arange(1, n + 1); hit = np.bincount(lab[vm & ma], minlength=n + 1)[1:] > 0; on = int(hit.sum())
    row.update(MA_ncomp_onvessel=on, MA_ncomp_offvessel=int(n - on), MA_frac_offvessel=float((ma & ~vm).sum() / max(1, ret.sum())), vessel_frac=float((ves > 0.5)[ret].mean()))
    return row


def main():
    tag, w, split, cks = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4:]
    out = os.path.join(V7, 'stage_c', 'results', f'evidence_{tag}_{split}.csv')
    names = [l.split()[0] for l in open(os.path.join(ROOT, f'{split}.txt')) if len(l.split()) == 2 and int(l.split()[1]) < 5]
    if os.environ.get('SHARD'):                       # SHARD=i/n/start: names[start:][i::n] -> separate csv, merged afterwards (speed-up)
        i, n, st = map(int, os.environ['SHARD'].split('/')); prev = set(pd.read_csv(out)['filename']) if os.path.exists(out) else set()
        names = [x for x in names[st:] if x not in prev][i::n]; out = out.replace('.csv', f'_shard{i}of{n}.csv')
    rows = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []; done = {r['filename'] for r in rows}
    dev = torch.device('cuda'); models = build_models(cks, dev); vn = VesselNet(pretrained=False).to(dev).eval()
    vn.load_state_dict(torch.load(os.path.join(V7, 'stage_b', 'checkpoints', 'vessel', 'best.pt'), map_location=dev)['model']); t0 = time.time()
    for f in names:
        if f in done: continue
        im = Image.open(os.path.join(ROOT, split, f)).convert('RGB'); im = im.resize((round(im.width * 0.58), round(im.height * 0.58)), Image.LANCZOS); arr = np.array(im, np.uint8)
        P = []
        for m in models:
            p = tiled_probs([m], arr, ps=512, overlap=0.0, flips=False)
            if w > 0 and hasattr(m, 'pbr_heat'):
                _, heat, off, logr = tiled_pbr(m, arr, IMN, gauss, ps=512, overlap=0.0, dev='cuda'); cx, cy, r, s = decode(heat, off, logr)
                p[0] = (1 - w) * p[0] + w * render(cx, cy, r, s, 1.0, 1.0, arr.shape[0], arr.shape[1])
            P.append(p)
        P = np.stack(P); pm, ps = P.mean(0), P.std(0); gray = np.array(im.convert('L')); ves = vessel_predict(vn, arr, dev)
        rows.append({'filename': f, **features(pm, gray), **extra(pm, ps, ves, gray)})
        if len(rows) % 100 == 0: pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print(split, len(rows), f'{time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print('EVIDENCEDONE', tag, split, len(rows), flush=True)


if __name__ == '__main__':
    main()
