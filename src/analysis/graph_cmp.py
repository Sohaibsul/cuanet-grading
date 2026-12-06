"""Phase 31: controlled comparison of Stage C heads (same features, fitted on DDR validation, leakage-free test once):
M1 image only, M2 logistic (headline), MLP on concatenated features, graph attention over lesion-group nodes; plus deletion-test case list."""
import sys, os, re, json, numpy as np, torch, torch.nn as nn
OUT = sys.argv[5]; sys.argv = sys.argv[:5] + [os.path.join(OUT, '_x.json')]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reviewer_c.py')).read().split('# LF + official headline')[0]; exec(src)
from sklearn.metrics import cohen_kappa_score as K
G = {'MA': r'^MA_(?!u_|ncomp_conf)', 'HE': r'^HE_(?!u_|ncomp_conf)', 'EX': r'^EX_(?!u_|ncomp_conf)', 'SE': r'^SE_(?!u_|ncomp_conf)', 'unc': r'_u_|_conf', 'vessel': r'^vessel_frac$'}
gi = [[i for i, c in enumerate(cols) if re.search(r, c)] for r in G.values()]
torch.set_default_dtype(torch.float64)
class MLP(nn.Module):
    def __init__(s, d): super().__init__(); s.f = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 5)); s.t = nn.Parameter(torch.zeros(1))
    def forward(s, x, L): return L / s.t.exp() + s.f(x)
class GAT(nn.Module):
    def __init__(s, d=16):
        super().__init__(); s.emb = nn.ModuleList([nn.Linear(len(g), d) for g in gi]); s.q, s.k, s.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        s.img = nn.Linear(5, d); s.out = nn.Linear(d, 5); s.t = nn.Parameter(torch.zeros(1)); s.att = None
    def forward(s, x, L):
        h = torch.stack([torch.relu(e(x[:, g])) for e, g in zip(s.emb, gi)] + [torch.relu(s.img(L))], 1)            # nodes: 6 lesion groups + image
        a = torch.softmax(s.q(h) @ s.k(h).transpose(1, 2) / 4.0, -1); s.att = a.detach(); h = h + a @ s.v(h)          # fully connected graph attention
        return L / s.t.exp() + s.out(h.mean(1))
def train(cls, seed):
    torch.manual_seed(seed); m = cls(Xv.shape[1]) if cls is MLP else cls(); opt = torch.optim.AdamW(m.parameters(), 1e-2, weight_decay=1e-2)
    xv, lv, y = torch.tensor(Xv, dtype=torch.float64), torch.tensor(Lv, dtype=torch.float64), torch.tensor(yv)
    for _ in range(300): opt.zero_grad(); nn.functional.cross_entropy(m(xv, lv), y).backward(); opt.step()
    m.eval(); return torch.softmax(m(torch.tensor(Xt, dtype=torch.float64), torch.tensor(Lt, dtype=torch.float64)), 1).detach().numpy()

P = {'M1 image only': Pt1, 'M2 logistic (headline)': Pt2, 'MLP head': np.mean([train(MLP, s) for s in range(3)], 0), 'Graph attention': np.mean([train(GAT, s) for s in range(3)], 0)}
met = lambda y, p: np.array([K(y, p, weights='quadratic'), (p[y == 1] == 1).mean(), (p[y == 2] == 2).mean(), ((p >= 2) & (y >= 2)).sum() / (y >= 2).sum(), (p == y).mean()])
rng = np.random.default_rng(0); res = {}; b = P['M2 logistic (headline)'].argmax(1)
for nm, Pm in P.items():
    p = Pm.argmax(1); d = []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt)); d.append(met(yt[i], p[i]) - met(yt[i], b[i]))
    res[nm] = dict(m=met(yt, p).round(4).tolist(), d_vs_M2=(met(yt, p) - met(yt, b)).round(4).tolist(), lo=np.percentile(d, 2.5, 0).round(4).tolist(), hi=np.percentile(d, 97.5, 0).round(4).tolist())
# deletion-test cases: M2 decision with and without MA evidence, correct and wrong examples
Xp = Xt.copy(); Xp[:, gi[0]] = 0.0; pd_ = X.predict(m2, Lt, Xp, True, True).argmax(1); p2 = Pt2.argmax(1); names = X.data('test', X.excluded())[4]
cases = {}
for tag, m in (('correct mild, flips without MA', (yt == 1) & (p2 == 1) & (pd_ != 1)), ('wrong (true 0 called mild), fixed without MA', (yt == 0) & (p2 == 1) & (pd_ == 0)),
               ('correct moderate, unchanged', (yt == 2) & (p2 == 2) & (pd_ == 2)), ('wrong (true mild called 0), unchanged', (yt == 1) & (p2 == 0) & (pd_ == 0))):
    idx = np.nonzero(m)[0]; cases[tag] = dict(n=int(len(idx)), examples=[dict(image=names[i], true=int(yt[i]), M2=int(p2[i]), without_MA=int(pd_[i]), p_mild=round(float(Pt2[i, 1]), 3)) for i in idx[:3]])
json.dump(dict(heads=res, deletion_cases=cases), open(os.path.join(OUT, 'graph_cmp.json'), 'w'), indent=1); print(json.dumps(res, indent=0)[:1500]); print(json.dumps(cases)[:1500])
