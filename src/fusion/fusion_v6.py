"""Stage C v6: DR grading on DDR = image branch (CNN grade probabilities) + Stage B lesion evidence, fitted on the VALIDATION split
(stacking) and evaluated once on the test split.

Why validation stacking: the CNN train-split probabilities are out-of-fold single-model outputs, while valid/test probabilities are the
average of the three fold models (sharper); fitting the fusion on the validation split uses inputs with the same distribution as test.
Leakage control: images used to train or select the Stage B model (DDR lesion-seg train + valid, 131 valid / 126 test grading images)
and the 3 test images that duplicate train/valid images are removed from fitting and from evaluation; ungradable images (grade 5) too.

Models (all fitted on validation; regularisation by 5-fold CV log-loss on validation):
  M0 image only: argmax of the CNN 5-class probabilities
  M1 image + calibration: logits = log p / T + b
  M2 image + calibration + evidence (residual): logits = log p / T + b + x W   (x = standardised lesion evidence, W L2-penalised)
  M3 evidence only: logits = b + x W
Decisions: argmax (primary) and the expected-quadratic-cost decision (targets QWK). Test: accuracy, macro-F1, QWK, per-grade F1, ECE,
image-bootstrap 95% CI, paired bootstrap M2-M1, M2-M0, M1-M0. Writes stage_c/results/fusion_<tag>.json and .txt."""
import argparse, json, os, re
import numpy as np, pandas as pd, torch
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
torch.set_default_dtype(torch.float64)
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; R = os.path.join(V6, 'stage_c', 'results')
OLD = '/mnt/cuanet/folder2/CUA-Net_update_2026-10-28/CUA-Net'; DDR = '/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset'
GP = {'cnn512': 'ddr_gradeprobs_cnn', 'cnn768': 'ddr_gradeprobs_cnn768', 'clsA': 'ddr_gradeprobs_clsA', 'clsB': 'ddr_gradeprobs_clsB'}
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def gradeprobs(name, split):
    d = f'{OLD}/data/{GP[name]}'; zs = [np.load(f'{d}/fold{k}/{split}.npz') for k in range(3)]; assert all((z['names'] == zs[0]['names']).all() for z in zs)
    return dict(zip(zs[0]['names'], np.mean([z['probs'] for z in zs], 0)))


def labels(split):
    return {l.split()[0]: int(l.split()[1]) for l in open(f'{DDR}/DR_grading/{split}.txt') if len(l.split()) == 2}


def excluded():
    ex = set(os.listdir(f'{DDR}/lesion_segmentation/train/image')) | set(os.listdir(f'{DDR}/lesion_segmentation/valid/image'))
    return ex | {l.strip() for l in open(f'{OLD}/new_runs/stage_c/results/test_dup_exclude.txt') if l.strip()}


def evidence(src, split):
    p = os.path.join(R, f'evidence_v6_{split}.csv') if src == 'v6' else f'{OLD}/data/evv2_ddr_ft/{split}_evidence.csv'
    df = pd.read_csv(p).set_index('filename'); df = df.select_dtypes('number').astype(float)
    for c in df.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): df[c] = np.log1p(df[c].clip(lower=0))
    return df


def fit(L, X, y, lam, use_img=True, use_x=True, iters=300):
    n, k = L.shape if L is not None else (len(y), 5); d = X.shape[1] if use_x else 0
    logT = torch.zeros(1, requires_grad=use_img); b = torch.zeros(5, requires_grad=True); W = torch.zeros(d, 5, requires_grad=use_x)
    Lt = torch.tensor(L) if L is not None else None; Xt = torch.tensor(X) if use_x else None; yt = torch.tensor(y)
    params = [p for p in (logT, b, W) if p.requires_grad]; opt = torch.optim.LBFGS(params, max_iter=iters, line_search_fn='strong_wolfe')
    def logits():
        z = b.expand(len(y), 5).clone() if Lt is None else Lt / logT.exp() + b
        return z + Xt @ W if use_x else z
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(logits(), yt) + (lam * (W ** 2).sum() if use_x else 0); loss.backward(); return loss
    opt.step(closure)
    return dict(logT=logT.detach(), b=b.detach(), W=W.detach())


def predict(m, L, X, use_img=True, use_x=True):
    z = torch.tensor(L) / m['logT'].exp() + m['b'] if use_img else m['b'].expand(len(X), 5).clone()
    if use_x: z = z + torch.tensor(X) @ m['W']
    return torch.softmax(z, 1).numpy()


def cv_lambda(L, X, y, use_img, use_x):
    if not use_x: return 0.0
    best = None
    for lam in LAMS:
        nll = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            m = fit(L[tr] if use_img else None, X[tr], y[tr], lam, use_img, use_x); P = predict(m, L[va] if use_img else None, X[va], use_img, use_x)
            nll.append(-np.log(P[np.arange(len(va)), y[va]] + 1e-12).mean())
        if best is None or np.mean(nll) < best[0]: best = (float(np.mean(nll)), lam)
    return best[1]


def fit_stack(S, X, y, lam, use_x, iters=300):
    """Stacking (2026-10-21): logits = sum_k a_k log p_k + b (+ x W); one weight per CNN branch, fitted on validation."""
    K = S.shape[0]; a = torch.full((K,), 1.0 / K, requires_grad=True); b = torch.zeros(5, requires_grad=True); W = torch.zeros(X.shape[1], 5, requires_grad=use_x)
    St, Xt, yt = torch.tensor(S, dtype=torch.float64), torch.tensor(X, dtype=torch.float64), torch.tensor(y); opt = torch.optim.LBFGS([a, b] + ([W] if use_x else []), max_iter=iters, line_search_fn='strong_wolfe')
    def logits():
        z = torch.einsum('k,knc->nc', a, St) + b
        return z + Xt @ W if use_x else z
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(logits(), yt) + (lam * (W ** 2).sum() if use_x else 0) + 1e-3 * ((a - 1.0 / K) ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return dict(a=a.detach(), b=b.detach(), W=W.detach())


def predict_stack(m, S, X, use_x):
    z = torch.einsum('k,knc->nc', m['a'], torch.tensor(S, dtype=torch.float64)) + m['b']
    if use_x: z = z + torch.tensor(X, dtype=torch.float64) @ m['W']
    return torch.softmax(z, 1).numpy()


def cv_lambda_stack(S, X, y, use_x):
    if not use_x: return 0.0
    best = None
    for lam in LAMS:
        nll = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            P = predict_stack(fit_stack(S[:, tr], X[tr], y[tr], lam, use_x), S[:, va], X[va], use_x); nll.append(-np.log(P[np.arange(len(va)), y[va]] + 1e-12).mean())
        if best is None or np.mean(nll) < best[0]: best = (float(np.mean(nll)), lam)
    return best[1]


def oof_qwk(fit_pred, n, y):
    """5-fold out-of-fold validation QWK (argmax) of a model fitted on validation: used only by the headline rule."""
    P = np.zeros((n, 5))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=1).split(np.zeros(n), y): P[va] = fit_pred(tr, va)
    return float(cohen_kappa_score(y, P.argmax(1), weights='quadratic'))


def decide(P, rule):
    if rule == 'argmax': return P.argmax(1)
    cost = (np.arange(5)[None, :, None] - np.arange(5)[None, None, :]) ** 2; return np.einsum('nj,kj->nk', P, cost[0]).argmin(1)   # expected quadratic cost


def scores(y, p, P=None):
    out = dict(acc=float((y == p).mean()), f1=float(f1_score(y, p, average='macro', labels=range(5), zero_division=0)), qwk=float(cohen_kappa_score(y, p, weights='quadratic')),
               f1_per_grade=[float(v) for v in f1_score(y, p, average=None, labels=range(5), zero_division=0)])
    if P is not None:
        conf, pred = P.max(1), P.argmax(1); bins = np.linspace(0, 1, 16); e = 0
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (conf > lo) & (conf <= hi)
            if s.any(): e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
        out['ece'] = float(e)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--evidence', choices=['v6', 'v5'], required=True); ap.add_argument('--image', default='auto'); ap.add_argument('--tag', required=True); a = ap.parse_args()
    ex = excluded(); data = {}
    for s in ('valid', 'test'):
        lab = labels(s); ev = evidence(a.evidence, s); names = sorted(n for n, g in lab.items() if g < 5 and n not in ex and n in ev.index)
        gp = {k: gradeprobs(k, s) for k in GP}; gp['ens4'] = {n: np.mean([gp[k][n] for k in GP], 0) for n in names}
        v6p = os.path.join(R, 'gradeprobs_cnnv6', f'{s}.npz')
        if os.path.exists(v6p):   # v6 image branch (retina crop, 5-class selection), plus an ensemble with the four v5 CNNs
            z = np.load(v6p); gp['cnnv6'] = dict(zip(z['names'], z['probs'])); gp['ens5'] = {n: np.mean([gp[k][n] for k in list(GP) + ['cnnv6']], 0) for n in names}
        v7 = sorted(d_[len('gradeprobs_'):] for d_ in os.listdir(R) if d_.startswith('gradeprobs_cnnv7') and os.path.exists(os.path.join(R, d_, f'{s}.npz')))
        for k in v7:   # v7 image branches (2026-10-21: higher resolution / new backbones) and the mean of every CNN; chosen on validation like the rest
            z = np.load(os.path.join(R, f'gradeprobs_{k}', f'{s}.npz')); gp[k] = dict(zip(z['names'], z['probs']))
        if v7: gp['ensall'] = {n: np.mean([gp[k][n] for k in list(GP) + ['cnnv6'] + v7], 0) for n in names}
        data[s] = dict(names=names, y=np.array([lab[n] for n in names]), ev=ev.loc[names].values, gp={k: np.stack([v[n][:5] / v[n][:5].sum() for n in names]) for k, v in gp.items()}, cols=list(ev.columns))
    yv, yt = data['valid']['y'], data['test']['y']
    sel = {k: cohen_kappa_score(yv, data['valid']['gp'][k].argmax(1), weights='quadratic') for k in data['valid']['gp']}
    img = max(sel, key=sel.get) if a.image == 'auto' else a.image
    mu, sd = data['valid']['ev'].mean(0), data['valid']['ev'].std(0) + 1e-9; Xv, Xt = (data['valid']['ev'] - mu) / sd, (data['test']['ev'] - mu) / sd
    Lv, Lt = np.log(data['valid']['gp'][img] + 1e-8), np.log(data['test']['gp'][img] + 1e-8)
    res = dict(tag=a.tag, evidence=a.evidence, image_branch=img, image_branch_valid_qwk={k: round(v, 4) for k, v in sel.items()}, n_valid=int(len(yv)), n_test=int(len(yt)),
               test_grade_counts=np.bincount(yt, minlength=5).tolist(), features=data['valid']['cols'], models={})
    Ps = {'M0_image': data['test']['gp'][img]}
    for nm, ui, ux in (('M1_image_calibrated', True, False), ('M2_image_plus_evidence', True, True), ('M3_evidence_only', False, True)):
        lam = cv_lambda(Lv, Xv, yv, ui, ux); m = fit(Lv if ui else None, Xv, yv, lam, ui, ux); Ps[nm] = predict(m, Lt if ui else None, Xt, ui, ux)
        res['models'][nm] = dict(lambda_=lam, T=float(m['logT'].exp()) if ui else None)
        if ux: W = m['W'].numpy(); res['models'][nm]['top_features'] = {f'grade{g}': [data['valid']['cols'][i] for i in np.argsort(-W[:, g])[:5]] for g in (3, 4)}
    # Stacking of all individual CNN branches (M4) and stacking + lesion evidence (M5), 2026-10-21; ensembles are excluded (they are averages of these)
    base = [k for k in data['valid']['gp'] if not k.startswith('ens')]
    oof = {'M0_image': float(sel[img])}
    for nm, ui, ux in (('M1_image_calibrated', True, False), ('M2_image_plus_evidence', True, True)):
        lam = res['models'][nm]['lambda_']; oof[nm] = oof_qwk(lambda tr, va: predict(fit(Lv[tr], Xv[tr], yv[tr], lam, ui, ux), Lv[va], Xv[va], ui, ux), len(yv), yv)
    if len(base) > 1:
        Sv = np.stack([np.log(data['valid']['gp'][k] + 1e-8) for k in base]); St = np.stack([np.log(data['test']['gp'][k] + 1e-8) for k in base])
        for nm, ux in (('M4_stacked_image_branches', False), ('M5_stacked_plus_evidence', True)):
            lam = cv_lambda_stack(Sv, Xv, yv, ux); m = fit_stack(Sv, Xv, yv, lam, ux); Ps[nm] = predict_stack(m, St, Xt, ux)
            res['models'][nm] = dict(lambda_=lam, branches=base, weights=[round(float(v), 4) for v in m['a']])
            oof[nm] = oof_qwk(lambda tr, va: predict_stack(fit_stack(Sv[:, tr], Xv[tr], yv[tr], lam, ux), Sv[:, va], Xv[va], ux), len(yv), yv)
    # Headline rule (fixed 2026-10-21, before any v7 test result): highest validation QWK, where M0 uses the chosen branch's validation QWK and
    # the fitted models use 5-fold out-of-fold validation QWK (argmax).
    res['valid_qwk_for_headline'] = oof; res['headline'] = max(oof, key=oof.get)
    rng = np.random.default_rng(0); B = 2000; boots = [rng.integers(0, len(yt), len(yt)) for _ in range(B)]; preds = {}
    for nm, P in Ps.items():
        for rule in ('argmax', 'expcost'):
            p = decide(P, rule); preds[(nm, rule)] = p; sc = scores(yt, p, P if rule == 'argmax' else None)
            bq = [cohen_kappa_score(yt[ix], p[ix], weights='quadratic') for ix in boots[:500]]; sc['qwk_ci'] = [float(np.percentile(bq, 2.5)), float(np.percentile(bq, 97.5))]
            res['models'].setdefault(nm, {})[rule] = sc
    def paired(a_, b_):
        pa_, pb_ = preds[a_], preds[b_]; d = {'qwk': [], 'acc': [], 'f1': []}
        for ix in boots:
            d['qwk'].append(cohen_kappa_score(yt[ix], pb_[ix], weights='quadratic') - cohen_kappa_score(yt[ix], pa_[ix], weights='quadratic'))
            d['acc'].append((pb_[ix] == yt[ix]).mean() - (pa_[ix] == yt[ix]).mean())
            d['f1'].append(f1_score(yt[ix], pb_[ix], average='macro', labels=range(5), zero_division=0) - f1_score(yt[ix], pa_[ix], average='macro', labels=range(5), zero_division=0))
        return {k: [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), float((np.array(v) > 0).mean())] for k, v in d.items()}
    res['paired'] = {f'{b_[0]} vs {a_[0]} ({a_[1]})': paired(a_, b_) for a_, b_ in [(('M1_image_calibrated', r), ('M2_image_plus_evidence', r)) for r in ('argmax', 'expcost')] + [(('M0_image', 'argmax'), ('M2_image_plus_evidence', 'argmax')), (('M0_image', 'argmax'), ('M1_image_calibrated', 'argmax'))]
                     + [(a_, b_) for a_, b_ in [(('M0_image', r), (m_, r)) for m_ in ('M4_stacked_image_branches', 'M5_stacked_plus_evidence') for r in ('argmax', 'expcost')] + [(('M4_stacked_image_branches', 'argmax'), ('M5_stacked_plus_evidence', 'argmax'))]
                        if a_ in preds and b_ in preds]}
    json.dump(res, open(os.path.join(R, f'fusion_{a.tag}.json'), 'w'), indent=1)
    L = [f"[{a.tag}] evidence {a.evidence} | image branch {img} (valid QWK {sel[img]:.3f}; candidates {res['image_branch_valid_qwk']}) | valid n={len(yv)} test n={len(yt)}",
         f"  headline (validation rule): {res['headline']} | validation QWK used: {', '.join(f'{k} {v:.4f}' for k, v in oof.items())}"
         + (f" | stacking weights {dict(zip(base, res['models']['M4_stacked_image_branches']['weights']))}" if 'M4_stacked_image_branches' in res['models'] else '')]
    for nm in Ps:
        for rule in ('argmax', 'expcost'):
            s_ = res['models'][nm][rule]; L.append(f"  {nm:24s} {rule:7s} acc {s_['acc']:.3f}  macroF1 {s_['f1']:.3f}  QWK {s_['qwk']:.3f} [{s_['qwk_ci'][0]:.3f}, {s_['qwk_ci'][1]:.3f}]" + (f"  ECE {s_['ece']:.3f}" if 'ece' in s_ else '') + f"  F1/grade {np.round(s_['f1_per_grade'], 3).tolist()}")
    for k, v in res['paired'].items(): L.append(f"  paired {k}: " + '  '.join(f"{m} {100*x[0]:+.1f} [{100*x[1]:+.1f}, {100*x[2]:+.1f}] P>0 {x[3]:.3f}" for m, x in v.items()))
    open(os.path.join(R, f'fusion_{a.tag}.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
