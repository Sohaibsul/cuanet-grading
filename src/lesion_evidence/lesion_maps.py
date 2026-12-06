"""Stage C novelty input (2026-10-21): Stage B lesion probability maps for every image of the Stage C grading caches
(DDR grading train / valid / test and FGADR, retina-cropped, square-padded, 800 x 800 = v6 cache/*_retina800), so a grading CNN
can attend to lesions inside the network (lesion-guided attention). Model: final Stage B B3 seed 0 (SegFormer-B2 + HR head), tiles
512, no overlap, no flips (speed); maps stored at 200 x 200 (1/4), uint8, channels MA, HE, EX, SE.
NOTE: B3 was trained on DDR lesion-segmentation images; those images (train / valid) and the 3 duplicates are excluded later from any
evaluation that uses these maps, exactly as in v6 Stage C. Resumable. Writes CUA-Net-v7_novelty/cache/lesion_maps800/<split>/<name>.npz."""
import os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(V6, 'stage_b', 'code'))
from seg_infer_v6 import tiled_probs, build_models  # noqa: E402
OUT = os.path.join(V7, 'cache', 'lesion_maps800')


def main():
    models = build_models([os.path.join(V6, 'stage_b', 'checkpoints', 'b3_ftfix_aug_hr_p512', 'best.pt')], 'cuda')
    jobs = [(s, os.path.join(V6, 'cache', 'ddr_grading_retina800', s)) for s in ('valid', 'test', 'train')] + [('fgadr', os.path.join(V6, 'cache', 'fgadr_retina800'))]
    n = 0
    for split, d in jobs:
        os.makedirs(os.path.join(OUT, split), exist_ok=True)
        for f in sorted(os.listdir(d)):
            dst = os.path.join(OUT, split, os.path.splitext(f)[0] + '.npz')
            if os.path.exists(dst) or not f.endswith('.jpg'): continue
            x = np.array(Image.open(os.path.join(d, f)).convert('RGB'), np.uint8)
            p = torch.from_numpy(tiled_probs(models, x, ps=512, overlap=0.0, flips=False, dev='cuda'))
            m = (F.adaptive_avg_pool2d(p[None], 200)[0].numpy() * 255).round().astype(np.uint8)   # mean pooling keeps small MA evidence
            np.savez(dst + '.tmp.npz', maps=m); os.replace(dst + '.tmp.npz', dst); n += 1
            if n % 500 == 0: print(split, n, flush=True)
    print('LESIONMAPSDONE', n, flush=True)


if __name__ == '__main__':
    main()
