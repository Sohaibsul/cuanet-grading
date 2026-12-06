"""Stage B -> Stage C propagation test (2026-10-22): lesion evidence for DDR grading images from a SINGLE Stage B model, exactly the
v6 evidence_v6.py features and preprocessing (LANCZOS 0.58, tiles 512, no overlap, no flips, gradable images of the split), so that
B3 seed 0 and B3 + PBR seed 0 can be compared with identical downstream grading. For a PBR checkpoint the MA map is the blend chosen
on Stage B validation: p_MA = (1 - w) p_seg + w p_render (rendered at the 0.58 input scale).
usage: evidence_v7.py <tag> <checkpoint> <w> <split>  -> CUA-Net-v7_novelty/stage_c/results/evidence_<tag>_<split>.csv (resumable)."""
import os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'
sys.path.insert(0, os.path.join(V7, 'stage_b', 'code')); sys.path.insert(0, os.path.join(V6, 'stage_b', 'code')); sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
from pbr_model import tiled_pbr, decode, render, install  # noqa: E402
install()
from seg_infer_v6 import tiled_probs, build_models, IMN, gauss  # noqa: E402
from evidence_v6 import features, ROOT  # noqa: E402


def main():
    tag, ck, w, split = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    out = os.path.join(V7, 'stage_c', 'results', f'evidence_{tag}_{split}.csv'); m = build_models([ck], 'cuda'); pbr = hasattr(m[0], 'pbr_heat')
    names = [l.split()[0] for l in open(os.path.join(ROOT, f'{split}.txt')) if len(l.split()) == 2 and int(l.split()[1]) < 5]
    rows = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []; done = {r['filename'] for r in rows}; t0 = time.time()
    for i, f in enumerate(names):
        if f in done: continue
        im = Image.open(os.path.join(ROOT, split, f)).convert('RGB'); im = im.resize((round(im.width * 0.58), round(im.height * 0.58)), Image.LANCZOS); arr = np.array(im, np.uint8)
        p = tiled_probs(m, arr, ps=512, overlap=0.0, flips=False)
        if pbr and w > 0:
            _, heat, off, logr = tiled_pbr(m[0], arr, IMN, gauss, ps=512, overlap=0.0, dev='cuda'); cx, cy, r, s = decode(heat, off, logr)
            p[0] = (1 - w) * p[0] + w * render(cx, cy, r, s, 1.0, 1.0, arr.shape[0], arr.shape[1])
        rows.append({'filename': f, **features(p, np.array(im.convert('L')))})
        if len(rows) % 100 == 0: pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print(split, len(rows), f'{time.time()-t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); print('EVIDENCEDONE', tag, split, len(rows), flush=True)


if __name__ == '__main__':
    main()
