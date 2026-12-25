"""R4 summary: compares pipeline runs with the saved M2+OCT predictions (P3-E8b) -> results/review/R4/R4_SUMMARY.md"""
import os, sys, json, glob, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; O = f'{N}/results/review/R4'
sys.path.insert(0, f'{N}/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
tl = F6.labels('test'); evt = load_ev('v8ens6', 'test'); gpt = set(np.load(f'{R7}/gradeprobs_cnnv10_ens2/test.npz')['names'])
names = sorted(n for n, g in tl.items() if g < 5 and n not in F6.excluded() and n in evt.index and n in gpt); idx = {n: i for i, n in enumerate(names)}
S = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz')['ddr_lf_M2+OCT']; c80 = json.load(open(glob.glob(f'{O}/*.json')[0])).get('referral_threshold', 0.9345)
L = ['# R4 pipeline verification (protocol_log 2026-12-21)', '']
pick = json.load(open(f'{N}/code/pipeline/te1_pick.json'))['pick']
L += ['## R4a: five T-E1 images', '', '| grade | image | default run-to-run max dp | det run-to-run max dp | default vs saved | det vs saved |', '|---|---|---|---|---|---|']
for g, n in pick.items():
    s = S[idx[n]]; P = {}
    for m in ('def', 'det'):
        P[m] = [np.array(json.load(open(f))['grade_probs']) for f in sorted(glob.glob(f'{O}/a_g{g}_{m}*.json'))]
    rr = lambda a: max((np.abs(x - y).max() for i, x in enumerate(a) for y in a[i + 1:]), default=float('nan'))
    vs = lambda a: max((np.abs(x - s).max() for x in a), default=float('nan'))
    L.append(f'| {g} | {n} | {rr(P["def"]):.1e} | {rr(P["det"]):.1e} | {vs(P["def"]):.1e} | {vs(P["det"]):.1e} |')
bn = json.load(open(f'{O}/b_names.json')) if os.path.exists(f'{O}/b_names.json') else []
d, gate, miss, ga, da, cd = [], 0, 0, 0, 0, []
for k, n in enumerate(bn):
    f = f'{O}/b_{k:03d}_{os.path.splitext(n)[0]}.json'
    if not os.path.exists(f): miss += 1; continue
    r = json.load(open(f))
    if 'grade_probs' not in r: gate += 1; continue
    p = np.array(r['grade_probs']); s = S[idx[n]]; d.append(np.abs(p - s).max())
    ga += int(p.argmax() == s.argmax()); da += int((p.max() >= c80) == (s.max() >= c80)); cd.append(abs(p.max() - s.max()))
d = np.array(d); m = len(d)
L += ['', '## R4b: 100 random DDR leakage-free test images (numpy default_rng(2026))', '',
      f'compared: {m}; stopped by quality gate: {gate}; missing/failed: {miss}',
      f'max |dp| vs saved: median {np.median(d):.1e}, max {d.max():.1e}' if m else 'no results',
      f'within 1e-4: {np.sum(d <= 1e-4)}/{m}; within 1e-3: {np.sum(d <= 1e-3)}/{m}' if m else '',
      f'same grade: {ga}/{m}; same referral decision: {da}/{m}; max confidence difference {max(cd):.1e}' if m else '']
open(f'{O}/R4_SUMMARY.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
