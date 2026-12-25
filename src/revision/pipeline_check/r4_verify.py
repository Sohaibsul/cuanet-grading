"""R4 (protocol_log 2026-12-21): run the pipeline on the T-E1 images (R4a) and on 100 random DDR test images (R4b); compare with saved."""
import os, sys, json, subprocess, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; OUT = f'{N}/results/review/R4'; PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
D = '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/data/CUA-Net/data/ddr/DDR-dataset/DR_grading/test'
sys.path.insert(0, f'{N}/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
tl = F6.labels('test'); evt = load_ev('v8ens6', 'test'); gpt = set(np.load(f'{R7}/gradeprobs_cnnv10_ens2/test.npz')['names'])
names = sorted(n for n, g in tl.items() if g < 5 and n not in F6.excluded() and n in evt.index and n in gpt); assert len(names) == 3630
S = np.load(f'{N}/results/stage_c/P3-E8b_preds.npz')['ddr_lf_M2+OCT']; idx = {n: i for i, n in enumerate(names)}
def run(name, tag, det):
    out = f'{OUT}/{tag}'
    if not os.path.exists(out + '.json'):
        env = dict(os.environ, DET='1' if det else '0', CUANET_TMP=f'/tmp/_r4_{os.getpid()}.jpg', CUANET_TMP_IR=f'/tmp/_r4_{os.getpid()}.png')
        with open(out + '.log', 'w') as lg: subprocess.run([PY, f'{N}/code/review/run_pipeline.py', f'{D}/{name}', out], env=env, stdout=lg, stderr=subprocess.STDOUT)
        if os.path.exists(out + '.npz'): os.remove(out + '.npz')   # maps not needed, keep disk small
    return json.load(open(out + '.json')) if os.path.exists(out + '.json') else None
part = sys.argv[1]
if part == 'a':
    pick = json.load(open(f'{N}/code/pipeline/te1_pick.json'))['pick']
    for g, n in pick.items():
        for r in range(3): run(n, f'a_g{g}_def{r}', False); print('a', g, 'def', r, flush=True)
        for r in range(2): run(n, f'a_g{g}_det{r}', True); print('a', g, 'det', r, flush=True)
else:
    sel = np.random.default_rng(2026).choice(len(names), 100, replace=False)
    json.dump([names[i] for i in sel], open(f'{OUT}/b_names.json', 'w'))
    for k, i in enumerate(sel): run(names[i], f'b_{k:03d}_{os.path.splitext(names[i])[0]}', False); print('b', k, flush=True)
print('R4DONE', part)
