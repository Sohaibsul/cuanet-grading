"""Paper 2 extra Stage C tables from saved predictions (v11 headline: image cnnv10_ens2 + evidence v8ens6).
Reproduces ablation_c.py fitting (fusion_v6 helpers, copied) and reports, on the official DDR test (3759) and leakage-free (3630):
per-grade sensitivity / precision / F1, confusion matrices, macro-F1, ECE, AURC, referral at several coverages, referable AUROC,
bootstrap CIs. Read-only on the project; prints Markdown."""
import os, re, sys, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
torch.set_default_dtype(torch.float64)
R7 = sys.argv[1]; DDRL = sys.argv[2]; SEGLIST = sys.argv[3]; DUP = sys.argv[4]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def labels(split):
    return {l.split()[0]: int(l.split()[1]) for l in open(f'{DDRL}/{split}.txt') if len(l.split()) == 2}


def excluded():
    return {l.strip() for l in open(SEGLIST) if l.strip()} | {l.strip() for l in open(DUP) if l.strip()}


def load_ev(tag, split):
    df = pd.read_csv(os.path.join(R7, f'evidence_{tag}_{split}.csv')).set_index('filename').select_dtypes('number').astype(float)
    for c in df.columns:
        if re.search(r'ncomp|count|pixels|q_ge|qmin|nquad', c): df[c] = np.log1p(df[c].clip(lower=0))
    return df


def fit(L, X, y, lam, use_img=True, use_x=True, iters=300):
    d = X.shape[1] if use_x else 0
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


def data(split, excl, img='cnnv10_ens2', ev='v8ens6'):
    lab = labels(split); e = load_ev(ev, split); z = np.load(os.path.join(R7, f'gradeprobs_{img}', f'{split}.npz')); gp = dict(zip(z['names'], z['probs']))
    names = sorted(n for n, g in lab.items() if g < 5 and (n not in excl) and n in e.index and n in gp)
    return np.array([lab[n] for n in names]), e.loc[names].values, list(e.columns), np.log(np.stack([gp[n][:5] / gp[n][:5].sum() for n in names]) + 1e-8), names


def ece(P, y, nb=15):
    c = P.max(1); p = P.argmax(1); e = 0.0
    for lo in np.linspace(0, 1, nb + 1)[:-1]:
        m = (c > lo) & (c <= lo + 1 / nb)
        if m.any(): e += m.mean() * abs((p[m] == y[m]).mean() - c[m].mean())
    return float(e)


def summary(y, P):
    p = P.argmax(1); yr, pr = y >= 2, p >= 2; pref = P[:, 2:].sum(1)
    cov = np.arange(1, len(y) + 1) / len(y); o = np.argsort(-P.max(1)); err = np.cumsum(p[o] != y[o]) / np.arange(1, len(y) + 1)
    return dict(qwk=cohen_kappa_score(y, p, weights='quadratic'), acc=(p == y).mean(), mf1=f1_score(y, p, average='macro', labels=range(5), zero_division=0),
                ece=ece(P, y), aurc=float(np.trapezoid(err, cov)), ref_auc=roc_auc_score(yr, pref), any_auc=roc_auc_score(y >= 1, P[:, 1:].sum(1)),
                ref_sens=(pr & yr).sum() / yr.sum(), ref_spec=(~pr & ~yr).sum() / (~yr).sum())


def main():
    ex = excluded(); yv, Xv, cols, Lv, _ = data('valid', ex); yt, Xt, _, Lt, _ = data('test', ex); yo, Xo, _, Lo, _ = data('test', set())
    print(f'n valid {len(yv)} leakage-free test {len(yt)} official test {len(yo)}; features {len(cols)}')
    mu, sd = Xv.mean(0), Xv.std(0) + 1e-9; Xv, Xt, Xo = (Xv - mu) / sd, (Xt - mu) / sd, (Xo - mu) / sd
    lam = cv_lambda(Lv, Xv, yv, True, True); m2 = fit(Lv, Xv, yv, lam, True, True)
    m1 = fit(Lv, Xv[:, :1], yv, 0.0, True, False)
    M = {'M1': (predict(m1, Lo, Xo[:, :1], True, False), predict(m1, Lt, Xt[:, :1], True, False)),
         'M2': (predict(m2, Lo, Xo, True, True), predict(m2, Lt, Xt, True, True))}
    out = {'lambda': lam, 'n_official': len(yo), 'n_lf': len(yt), 'class_counts_official': np.bincount(yo, minlength=5).tolist()}
    rng = np.random.default_rng(0); B = [rng.integers(0, len(yo), len(yo)) for _ in range(2000)]
    for k, (Po, Pt) in M.items():
        p = Po.argmax(1); s = summary(yo, Po)
        bs = np.array([[cohen_kappa_score(yo[i], p[i], weights='quadratic'), (p[i] == yo[i]).mean(), roc_auc_score(yo[i] >= 2, Po[i, 2:].sum(1))] for i in B])
        s['qwk_ci'] = np.percentile(bs[:, 0], [2.5, 97.5]).tolist(); s['acc_ci'] = np.percentile(bs[:, 1], [2.5, 97.5]).tolist(); s['ref_auc_ci'] = np.percentile(bs[:, 2], [2.5, 97.5]).tolist()
        cm = confusion_matrix(yo, p, labels=range(5)); s['cm'] = cm.tolist()
        s['per_grade'] = [dict(sens=cm[g, g] / cm[g].sum(), prec=cm[g, g] / max(cm[:, g].sum(), 1), f1=f1_score(yo, p, labels=[g], average=None, zero_division=0)[0]) for g in range(5)]
        o = np.argsort(-Po.max(1)); cv = {}
        for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5):
            kk = o[:int(round(c * len(yo)))]; yy, pp = yo[kk], p[kk]; yr, pr = yy >= 2, pp >= 2; ref = np.setdiff1d(o, kk)
            cv[c] = dict(qwk=cohen_kappa_score(yy, pp, weights='quadratic'), acc=(yy == pp).mean(), g1=(pp[yy == 1] == 1).mean(), rs=(pr & yr).sum() / yr.sum(), rsp=(~pr & ~yr).sum() / (~yr).sum(),
                         err_ref=float((p[ref] != yo[ref]).mean()) if len(ref) else float('nan'))
        s['coverage'] = cv; s['lf'] = summary(yt, Pt); out[k] = s
    # paired M2 - M1 per-grade sensitivity and macro-F1 on official
    p1, p2 = M['M1'][0].argmax(1), M['M2'][0].argmax(1)
    def pg(y, p): return np.array([(p[y == g] == g).mean() for g in range(5)] + [f1_score(y, p, average='macro', labels=range(5), zero_division=0)])
    d = np.array([pg(yo[i], p2[i]) - pg(yo[i], p1[i]) for i in B]); out['paired_pergrade'] = dict(delta=(pg(yo, p2) - pg(yo, p1)).tolist(), lo=np.percentile(d, 2.5, 0).tolist(), hi=np.percentile(d, 97.5, 0).tolist())
    json.dump(out, open(sys.argv[5], 'w'), indent=1, default=float)
    for k in ('M1', 'M2'):
        s = out[k]; print(f"\n== {k}: QWK {s['qwk']:.3f} {np.round(s['qwk_ci'],3)} acc {s['acc']:.3f} {np.round(s['acc_ci'],3)} macroF1 {s['mf1']:.3f} ECE {s['ece']:.3f} AURC {s['aurc']:.4f} refAUC {s['ref_auc']:.3f} {np.round(s['ref_auc_ci'],3)} anyDR AUC {s['any_auc']:.3f} ref {s['ref_sens']:.3f}/{s['ref_spec']:.3f}")
        print('  per grade sens/prec/F1:', ' | '.join(f"g{g} {v['sens']:.3f}/{v['prec']:.3f}/{v['f1']:.3f}" for g, v in enumerate(s['per_grade'])))
        print('  cm:', s['cm'])
        for c, v in s['coverage'].items(): print(f"  cov {c:.2f}: QWK {v['qwk']:.3f} acc {v['acc']:.3f} g1 {v['g1']:.3f} ref {v['rs']:.3f}/{v['rsp']:.3f} err-among-referred {v['err_ref']:.3f}")
        lf = s['lf']; print(f"  leakage-free: QWK {lf['qwk']:.3f} acc {lf['acc']:.3f} mF1 {lf['mf1']:.3f} ECE {lf['ece']:.3f} AURC {lf['aurc']:.4f} refAUC {lf['ref_auc']:.3f}")
    print('\npaired M2-M1 per-grade sens g0..g4, macroF1:', np.round(out['paired_pergrade']['delta'], 3), np.round(out['paired_pergrade']['lo'], 3), np.round(out['paired_pergrade']['hi'], 3))


if __name__ == '__main__':
    main()
