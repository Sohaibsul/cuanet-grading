"""R4c (protocol_log 2026-12-22): unchanged pipeline on all 3,630 DDR leakage-free test images. usage: r4_full.py <worker> <n_workers>"""
import os, sys, json, glob, shutil, subprocess, time, numpy as np
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; R4 = f'{N}/results/review/R4'; OUT = f'{R4}/full'; os.makedirs(OUT, exist_ok=True)
PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'; D = '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/data/CUA-Net/data/ddr/DDR-dataset/DR_grading/test'
sys.path.insert(0, f'{N}/code/stage_c'); import fusion_v6 as F6; from fusion_v8 import load_ev
R7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/results'
tl = F6.labels('test'); evt = load_ev('v8ens6', 'test'); gpt = set(np.load(f'{R7}/gradeprobs_cnnv10_ens2/test.npz')['names'])
names = sorted(n for n, g in tl.items() if g < 5 and n not in F6.excluded() and n in evt.index and n in gpt); assert len(names) == 3630
json.dump(names, open(f'{OUT}/names.json', 'w'))
k, K = int(sys.argv[1]), int(sys.argv[2])
pick = {v: g for g, v in json.load(open(f'{N}/code/pipeline/te1_pick.json'))['pick'].items()}
for i, n in enumerate(names):
    if i % K != k: continue
    st = os.path.splitext(n)[0]; out = f'{OUT}/{st}'
    if os.path.exists(out + '.json'): continue
    old = glob.glob(f'{R4}/b_*_{st}.json') + ([f'{R4}/a_g{pick[n]}_def0.json'] if n in pick else [])
    if old and os.path.exists(old[0]): shutil.copy(old[0], out + '.json'); continue
    env = dict(os.environ, DET='0', CUANET_TMP=f'/tmp/_r4c_{k}.jpg', CUANET_TMP_IR=f'/tmp/_r4c_{k}.png')
    for attempt in range(4):                                  # retry: CUDA out of memory on the shared GPU (R4c amendment 22 Dec)
        with open(f'{OUT}/w{k}.log', 'a') as lg:
            lg.write(f'{i} {n} attempt {attempt}\n'); lg.flush()
            subprocess.run([PY, f'{N}/code/review/run_pipeline.py', f'{D}/{n}', out], env=env, stdout=subprocess.DEVNULL, stderr=lg)
        if os.path.exists(out + '.json'): break
        time.sleep(90)
    if os.path.exists(out + '.npz'): os.remove(out + '.npz')
print('R4CDONE', k)
