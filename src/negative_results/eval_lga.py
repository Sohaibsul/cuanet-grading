"""Evaluate the LGA grading network against its base (cnnv7_cnxs768, same recipe without the lesion-attention module) on DDR test:
  official gradable test (grade < 5, 3759 images) and the leakage-free subset (3630: without the DDR lesion-segmentation images the
  Stage B model was trained on and the duplicates, fusion_v6.excluded()). Argmax decision (as the base row 0.905), hflip TTA probs.
Metrics: QWK, accuracy, macro-F1, per-grade sensitivity; paired bootstrap (2000 image resamples) of the differences.
usage: eval_lga.py [tag=lga768] -> CUA-Net-v7_novelty/stage_c/results/<tag>_vs_cnnv7_cnxs768.txt / .json"""
import json, os, sys
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'
sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
import fusion_v6 as FV  # noqa: E402


def load(path):
    z = np.load(path); return {str(n): p[:5] / p[:5].sum() for n, p in zip(z['names'], z['probs'])}


def met(y, p):
    return np.array([cohen_kappa_score(y, p, weights='quadratic'), (y == p).mean(), f1_score(y, p, average='macro')] + list(recall_score(y, p, labels=range(5), average=None, zero_division=0)))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'lga768'; ex = FV.excluded(); out, res = [], {}
    for split in ('valid', 'test'):
        lab = FV.labels(split); A = load(os.path.join(V6, 'stage_c', 'results', 'gradeprobs_cnnv7_cnxs768', f'{split}.npz')); B = load(os.path.join(V7, 'stage_c', 'results', f'gradeprobs_{tag}', f'{split}.npz'))
        sets = [('official gradable', lambda n: True)] + ([('leakage-free', lambda n: n not in ex)] if split == 'test' else [])
        for nm, keep in sets:
            names = sorted(n for n, g in lab.items() if g < 5 and keep(n) and n in A and n in B); y = np.array([lab[n] for n in names])
            pa = np.array([A[n].argmax() for n in names]); pb = np.array([B[n].argmax() for n in names]); ma, mb = met(y, pa), met(y, pb)
            rng = np.random.default_rng(0); D = []
            for _ in range(2000): ix = rng.integers(0, len(y), len(y)); D.append(met(y[ix], pb[ix])[:3] - met(y[ix], pa[ix])[:3])
            D = np.array(D); key = f'{split} {nm} (n={len(y)})'
            res[key] = dict(base=ma.tolist(), lga=mb.tolist(), delta=(mb[:3] - ma[:3]).tolist(), ci=[np.percentile(D, 2.5, 0).tolist(), np.percentile(D, 97.5, 0).tolist()], p_gt0=(D > 0).mean(0).tolist())
            out.append(f'{key}: base cnnv7_cnxs768 QWK {ma[0]:.4f} acc {ma[1]:.4f} mF1 {ma[2]:.3f} | {tag} QWK {mb[0]:.4f} acc {mb[1]:.4f} mF1 {mb[2]:.3f}')
            out.append('    delta ' + ' | '.join(f'{k} {100*(mb[i]-ma[i]):+.1f} [{100*np.percentile(D[:, i], 2.5):+.1f}, {100*np.percentile(D[:, i], 97.5):+.1f}] P>0 {(D[:, i] > 0).mean():.3f}' for i, k in enumerate(('QWK', 'acc', 'macroF1'))))
            out.append('    per-grade sensitivity base ' + ' '.join(f'{v:.3f}' for v in ma[3:]) + f' | {tag} ' + ' '.join(f'{v:.3f}' for v in mb[3:]))
    txt = '\n'.join(out); print(txt); open(os.path.join(V7, 'stage_c', 'results', f'{tag}_vs_cnnv7_cnxs768.txt'), 'w').write(txt + '\n')
    json.dump(res, open(os.path.join(V7, 'stage_c', 'results', f'{tag}_vs_cnnv7_cnxs768.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
