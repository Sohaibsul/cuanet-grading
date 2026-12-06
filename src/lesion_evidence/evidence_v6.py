"""Stage C v6: lesion evidence for DDR grading images from the final Stage B model (B3: SegFormer-B2 + high-resolution head, 3-seed ensemble).
Same preprocessing as Stage B (LANCZOS scale 0.58, ImageNet normalisation); tiles 512 without overlap and without flips (speed; the
ensemble already averages three models). Only gradable images (grade 0-4) of the requested split.
Per lesion c in MA, HE, EX, SE (inside the retina mask, gray > 15):
  frac (p > 0.5 area fraction), mass (mean p), max, top (mean of the top 0.1 % p), ncomp (connected components of p > 0.5),
  and for MA, HE: component counts per retina quadrant -> qmin, q_ge1, q_ge5, q_ge20 (the ETDRS 4-2-1 rule uses haemorrhages in all 4 quadrants).
Writes stage_c/results/evidence_v6_<split>.csv (resumable, saved every 100 images)."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy.ndimage import label, find_objects
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from seg_infer_v6 import tiled_probs, build_models  # noqa: E402
CL = ['MA', 'HE', 'EX', 'SE']; ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/ddr/DDR-dataset/DR_grading')
CK = [os.path.join(V6, 'stage_b', 'checkpoints', f'b3_ftfix_aug_hr_p512{s}', 'best.pt') for s in ('', '_s1', '_s2')]


def features(p, gray):
    ret = gray > 15; ys, xs = np.nonzero(ret); cy, cx = (ys.mean(), xs.mean()) if len(ys) else (gray.shape[0] / 2, gray.shape[1] / 2)
    n_ret = max(1, int(ret.sum())); row = {}
    for i, c in enumerate(CL):
        pc = p[i] * ret; m = pc > 0.5; v = pc[ret]; k = max(1, int(0.001 * v.size))
        lab, n = label(m); row.update({f'{c}_frac': float(m.sum() / n_ret), f'{c}_mass': float(v.mean()), f'{c}_max': float(v.max() if v.size else 0), f'{c}_top': float(np.sort(v)[-k:].mean() if v.size else 0), f'{c}_ncomp': int(n)})
        if c in ('MA', 'HE'):
            qc = [0, 0, 0, 0]
            for sl in (find_objects(lab) if n else []):      # component centre = centre of its bounding box
                y0, x0 = (sl[0].start + sl[0].stop) / 2, (sl[1].start + sl[1].stop) / 2; qc[int((y0 >= cy) * 2 + (x0 >= cx))] += 1
            row.update({f'{c}_qmin': min(qc), f'{c}_q_ge1': sum(q >= 1 for q in qc), f'{c}_q_ge5': sum(q >= 5 for q in qc), f'{c}_q_ge20': sum(q >= 20 for q in qc)})
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--scale', type=float, default=0.58); a = ap.parse_args()
    out = os.path.join(V6, 'stage_c', 'results', f'evidence_v6_{a.split}.csv'); lab = {l.split()[0]: int(l.split()[1]) for l in open(f'{ROOT}/{a.split}.txt') if len(l.split()) == 2}
    files = sorted(n for n, g in lab.items() if g < 5)[: a.limit or None]; rows = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []; done = {r['filename'] for r in rows}
    todo = [f for f in files if f not in done]; print(f'{a.split}: {len(files)} gradable, {len(done)} done, {len(todo)} to do', flush=True)
    if not todo: print('EVIDENCEDONE', a.split); return
    models = build_models(CK, 'cuda'); t0 = time.time()
    for n, f in enumerate(todo):
        im = Image.open(os.path.join(ROOT, a.split, f)).convert('RGB'); im = im.resize((round(im.width * a.scale), round(im.height * a.scale)), Image.LANCZOS); arr = np.array(im, np.uint8)
        p = tiled_probs(models, arr, ps=512, overlap=0.0, flips=False); rows.append({'filename': f, **features(p, np.array(im.convert('L')))})
        if (n + 1) % 100 == 0 or n + 1 == len(todo):
            tmp = out + '.tmp'; pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, out); print(f'{n+1}/{len(todo)} {(time.time()-t0)/(n+1):.2f}s/img', flush=True)
    print('EVIDENCEDONE', a.split, len(rows))


if __name__ == '__main__':
    main()
