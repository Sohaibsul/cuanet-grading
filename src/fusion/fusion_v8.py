"""Stage C v8 (2026-10-22): DR grading on DDR with proposal-scope data only (DDR image branch WITHOUT FGADR) + uncertainty- and
vessel-aware lesion evidence from the Stage B v8 ensemble (evidence_v8.py) + uncertainty-aware selective prediction.
All fitting on the DDR VALIDATION split (as fusion_v6; same helpers, same leakage exclusions), one evaluation on test.
Models: M1 image (calibrated) | M2 image + full v8 evidence | M2-v6feat image + evidence without the uncertainty / vessel features
(ablation) | M3 evidence only.
Selective prediction (clinical referral of uncertain images): confidence = (a) top-class probability of M2 (baseline) or
(b) 'UA-referral': a logistic model fitted on validation that predicts whether M2 is correct from [top probability, margin, entropy,
Stage B lesion-uncertainty features] -> risk-coverage curve, AURC (lower = better), QWK / accuracy / grade-1 sensitivity at 90 / 80 / 70 %
coverage; paired bootstrap of AURC (b) - (a).
usage: fusion_v8.py --image <gradeprobs tag> --evidence <evidence tag> --tag <out>  -> stage_c/results/fusion_<out>.{json,txt}"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty'; R7 = os.path.join(V7, 'stage_c', 'results')
sys.path.insert(0, os.path.join(V6, 'stage_c', 'code'))
import fusion_v6 as F6  # noqa: E402
UNC = re.compile(r'_u_|_conf|vessel')


def load_ev(tag, split):
    df = pd.read_csv(os.path.join(R7, f'evidence_{tag}_{split}.csv')).set_index('filename').select_dtypes('number').astype(float)
    for c in df.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): df[c] = np.log1p(df[c].clip(lower=0))
    return df


def rc_curve(y, p, conf):
    o = np.argsort(-conf); err = (p[o] != y[o]).astype(float); cov = np.arange(1, len(y) + 1) / len(y); risk = np.cumsum(err) / np.arange(1, len(y) + 1)
    return float(np.trapezoid(risk, cov)), o


def at_cov(y, p, conf, c):
    k = int(round(c * len(y))); o = np.argsort(-conf)[:k]; yy, pp = y[o], p[o]; g1 = yy == 1
    return dict(qwk=float(cohen_kappa_score(yy, pp, weights='quadratic')), acc=float((yy == pp).mean()), g1_sens=float((pp[g1] == 1).mean()) if g1.any() else float('nan'))


def ua_feats(P, X, cols):
    s = np.sort(P, 1); ent = -(P * np.log(P + 1e-12)).sum(1); u = [i for i, c in enumerate(cols) if UNC.search(c)]
    return np.column_stack([s[:, -1], s[:, -1] - s[:, -2], ent, X[:, u]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--image', required=True); ap.add_argument('--evidence', required=True); ap.add_argument('--tag', required=True); a = ap.parse_args()
    ex = F6.excluded(); D = {}
    for s in ('valid', 'test'):
        lab = F6.labels(s); ev = load_ev(a.evidence, s); z = np.load(os.path.join(R7, f'gradeprobs_{a.image}', f'{s}.npz')); gp = dict(zip(z['names'], z['probs']))
        names = sorted(n for n, g in lab.items() if g < 5 and n not in ex and n in ev.index and n in gp)
        D[s] = dict(names=names, y=np.array([lab[n] for n in names]), X=ev.loc[names].values, cols=list(ev.columns), P=np.stack([gp[n][:5] / gp[n][:5].sum() for n in names]))
        if s == 'test':   # official gradable test set (3759) for the literature comparison of the image branch
            full = sorted(n for n, g in lab.items() if g < 5 and n in gp); D['test_full'] = dict(y=np.array([lab[n] for n in full]), P=np.stack([gp[n][:5] / gp[n][:5].sum() for n in full]))
    yv, yt = D['valid']['y'], D['test']['y']; mu, sd = D['valid']['X'].mean(0), D['valid']['X'].std(0) + 1e-9
    Xv, Xt = (D['valid']['X'] - mu) / sd, (D['test']['X'] - mu) / sd; Lv, Lt = np.log(D['valid']['P'] + 1e-8), np.log(D['test']['P'] + 1e-8); cols = D['valid']['cols']
    v6c = [i for i, c in enumerate(cols) if not UNC.search(c)]
    res = dict(tag=a.tag, image=a.image, evidence=a.evidence, n_valid=int(len(yv)), n_test=int(len(yt)), n_test_full=int(len(D['test_full']['y'])), models={}); Ps = {}; Pv = {}
    for nm, ui, ux, ci in (('M1_image_calibrated', True, False, None), ('M2_image_plus_evidence', True, True, None), ('M2_v6feat', True, True, v6c), ('M3_evidence_only', False, True, None)):
        xv, xt = (Xv, Xt) if ci is None else (Xv[:, ci], Xt[:, ci])
        lam = F6.cv_lambda(Lv, xv, yv, ui, ux); m = F6.fit(Lv if ui else None, xv, yv, lam, ui, ux)
        Ps[nm] = F6.predict(m, Lt if ui else None, xt, ui, ux); res['models'][nm] = dict(lambda_=lam)
        Pv[nm] = np.zeros((len(yv), 5))   # out-of-fold validation probabilities (for the referral model)
        from sklearn.model_selection import StratifiedKFold
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=1).split(xv, yv):
            Pv[nm][va] = F6.predict(F6.fit(Lv[tr] if ui else None, xv[tr], yv[tr], lam, ui, ux), Lv[va] if ui else None, xv[va], ui, ux)
    rng = np.random.default_rng(0); boots = [rng.integers(0, len(yt), len(yt)) for _ in range(2000)]; preds = {}
    for nm, P in Ps.items():
        for rule in ('argmax', 'expcost'):
            p = F6.decide(P, rule); preds[(nm, rule)] = p; sc = F6.scores(yt, p, P if rule == 'argmax' else None); g1 = yt == 1; sc['g1_sens'] = float((p[g1] == 1).mean())
            bq = [cohen_kappa_score(yt[ix], p[ix], weights='quadratic') for ix in boots[:500]]; sc['qwk_ci'] = [float(np.percentile(bq, 2.5)), float(np.percentile(bq, 97.5))]; res['models'][nm][rule] = sc
    pf = D['test_full']['P'].argmax(1); res['image_branch_official_test_3759'] = dict(qwk=float(cohen_kappa_score(D['test_full']['y'], pf, weights='quadratic')), acc=float((pf == D['test_full']['y']).mean()))

    def pair(a_, b_):
        pa_, pb_ = preds[a_], preds[b_]; d = np.array([cohen_kappa_score(yt[ix], pb_[ix], weights='quadratic') - cohen_kappa_score(yt[ix], pa_[ix], weights='quadratic') for ix in boots])
        g = [(pb_[ix][yt[ix] == 1] == 1).mean() - (pa_[ix][yt[ix] == 1] == 1).mean() for ix in boots]
        return dict(qwk=[float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], g1_sens=[float(np.mean(g)), float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))])
    res['paired'] = {f'{b_[0]} vs {a_[0]} ({r})': pair((a_[0], r), (b_[0], r)) for r in ('argmax', 'expcost') for a_, b_ in
                     [(('M1_image_calibrated',), ('M2_image_plus_evidence',)), (('M2_v6feat',), ('M2_image_plus_evidence',)), (('M1_image_calibrated',), ('M2_v6feat',))]}
    # selective prediction on M2 (argmax)
    P2, p2 = Ps['M2_image_plus_evidence'], preds[('M2_image_plus_evidence', 'argmax')]; Fv = ua_feats(Pv['M2_image_plus_evidence'], Xv, cols); Ft = ua_feats(P2, Xt, cols)
    clf = LogisticRegression(C=1.0, max_iter=5000).fit((Fv - Fv.mean(0)) / (Fv.std(0) + 1e-9), (Pv['M2_image_plus_evidence'].argmax(1) == yv).astype(int))
    c_ua = clf.predict_proba((Ft - Fv.mean(0)) / (Fv.std(0) + 1e-9))[:, 1]; c_mp = P2.max(1)
    sel = {}
    for nm, c in (('maxprob', c_mp), ('ua_referral', c_ua)):
        au, _ = rc_curve(yt, p2, c); sel[nm] = dict(aurc=au, **{f'cov{int(cv * 100)}': at_cov(yt, p2, c, cv) for cv in (1.0, 0.9, 0.8, 0.7)})
    da = [rc_curve(yt[ix], p2[ix], c_ua[ix])[0] - rc_curve(yt[ix], p2[ix], c_mp[ix])[0] for ix in boots[:1000]]
    sel['aurc_ua_minus_maxprob'] = [float(np.mean(da)), float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]; res['selective'] = sel
    json.dump(res, open(os.path.join(R7, f'fusion_{a.tag}.json'), 'w'), indent=1)
    L = [f'[{a.tag}] image {a.image} (DDR only) | evidence {a.evidence} | valid n={len(yv)} test (leakage-free) n={len(yt)} | official test 3759 image-branch QWK {res["image_branch_official_test_3759"]["qwk"]:.3f} acc {res["image_branch_official_test_3759"]["acc"]:.3f}']
    for nm in Ps:
        for rule in ('argmax', 'expcost'):
            s = res['models'][nm][rule]; L.append(f'  {nm:24s} {rule:7s} QWK {s["qwk"]:.3f} [{s["qwk_ci"][0]:.3f}, {s["qwk_ci"][1]:.3f}] acc {s["acc"]:.3f} macroF1 {s["f1"]:.3f} grade-1 sens {s["g1_sens"]:.3f}' + (f' ECE {s["ece"]:.3f}' if 'ece' in s else ''))
    for k, v in res['paired'].items(): L.append(f'  paired {k}: QWK {100 * v["qwk"][0]:+.1f} [{100 * v["qwk"][1]:+.1f}, {100 * v["qwk"][2]:+.1f}] | grade-1 sens {100 * v["g1_sens"][0]:+.1f} [{100 * v["g1_sens"][1]:+.1f}, {100 * v["g1_sens"][2]:+.1f}]')
    for nm in ('maxprob', 'ua_referral'):
        s = sel[nm]; L.append(f'  selective {nm:12s} AURC {s["aurc"]:.4f} | ' + ' | '.join(f'cov {k[3:]}%: QWK {s[k]["qwk"]:.3f} acc {s[k]["acc"]:.3f} g1 {s[k]["g1_sens"]:.3f}' for k in ('cov100', 'cov90', 'cov80', 'cov70')))
    d = sel['aurc_ua_minus_maxprob']; L.append(f'  AURC ua_referral - maxprob: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] (negative = better)')
    txt = '\n'.join(L); open(os.path.join(R7, f'fusion_{a.tag}.txt'), 'w').write(txt + '\n'); print(txt); print('FUSIONV8DONE')


if __name__ == '__main__':
    main()
