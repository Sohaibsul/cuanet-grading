"""Retina-cropped, square-padded copies of the DDR grading images (train/valid/test) and the FGADR images used as extra training data.
v5 resized the whole photograph to 512x512, which stretches non-square images differently per camera. Here: bounding box of the retina
(gray > 15 on a 1/8 thumbnail, 2 % margin), padded with black to a square, resized to 576 (training crops/resizes to 512), JPEG q95.
Output cache/ddr_grading_retina576/<split>/<name>.jpg and cache/fgadr_retina576/<name>.jpg. Resumable."""
import os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); OLD = os.path.expanduser('~/Desktop/CUA-Net')
S = int(os.environ.get('RETINA_SIZE', 576))   # 576 (v6 CNN); 800 for the higher-resolution grading runs (2026-10-21)


def crop_square(im):
    w, h = im.size; th = np.array(im.convert('L').resize((max(1, w // 8), max(1, h // 8))))
    ys, xs = np.nonzero(th > 15)
    if len(ys) < 50: x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, x1, y0, y1 = xs.min() * 8, (xs.max() + 1) * 8, ys.min() * 8, (ys.max() + 1) * 8; m = int(0.02 * max(x1 - x0, y1 - y0))
        x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    im = im.crop((x0, y0, x1, y1)); side = max(im.size); sq = Image.new('RGB', (side, side)); sq.paste(im, ((side - im.size[0]) // 2, (side - im.size[1]) // 2))
    return sq.resize((S, S), Image.LANCZOS)


def work(job):
    src, dst = job
    if os.path.exists(dst): return 0
    crop_square(Image.open(src).convert('RGB')).save(dst + '.tmp.jpg', quality=95); os.replace(dst + '.tmp.jpg', dst); return 1


def main():
    jobs = []
    for s in ('train', 'valid', 'test'):
        o = os.path.join(V6, 'cache', f'ddr_grading_retina{S}', s); os.makedirs(o, exist_ok=True); d = f'{OLD}/data/ddr/DDR-dataset/DR_grading/{s}'
        jobs += [(os.path.join(d, f), os.path.join(o, os.path.splitext(f)[0] + '.jpg')) for f in sorted(os.listdir(d)) if not f.startswith('.')]
    fo = os.path.join(V6, 'cache', f'fgadr_retina{S}'); os.makedirs(fo, exist_ok=True); fd = f'{OLD}/data/fgadr/FGADR-Seg-set_Release/Seg-set/Original_Images'
    jobs += [(os.path.join(fd, f), os.path.join(fo, os.path.splitext(f)[0] + '.jpg')) for f in sorted(os.listdir(fd)) if not f.startswith('.')]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p: n = sum(p.imap_unordered(work, jobs, chunksize=16))
    print('RETINACACHEDONE', len(jobs), 'new', n)


if __name__ == '__main__':
    main()
