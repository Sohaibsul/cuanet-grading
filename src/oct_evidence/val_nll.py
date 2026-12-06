"""P3-E5 adoption check: 5-fold CV log-loss on DDR VALIDATION for M2, M2+OCT(green), M2+OCT(red) (lambda chosen inside, as cv_lambda)."""
import sys, numpy as np, pandas as pd
G, Rd = sys.argv[5], sys.argv[6]; sys.argv = sys.argv[:5]
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/code'); import stagec_extra as X
from sklearn.model_selection import StratifiedKFold
ex = X.excluded(); y, E, cols, L, names = X.data('valid', ex)
def cvnll(Xf):
    Xf = (Xf - Xf.mean(0)) / (Xf.std(0) + 1e-9); lam = X.cv_lambda(L, Xf, y, True, True); nll = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=1).split(Xf, y):
        m = X.fit(L[tr], Xf[tr], y[tr], lam, True, True); P = X.predict(m, L[va], Xf[va], True, True); nll.append(-np.log(P[np.arange(len(va)), y[va]] + 1e-12).mean())
    return np.mean(nll), lam
print('n valid', len(y))
print('M2           nll %.4f lam %g' % cvnll(E))
for nm, f in (('green', G), ('red', Rd)):
    ft = pd.read_csv(f).set_index('filename'); print(f'M2+OCT({nm:5s}) nll %.4f lam %g' % cvnll(np.hstack([E, ft.loc[names].values])))
