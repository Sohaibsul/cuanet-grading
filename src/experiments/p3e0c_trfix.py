# Fix: train/test file names collide (IDRiD_001..103 in both); this computes the 103 missing TRAIN images.
import os, sys, glob, json, numpy as np, torch, timm, cv2, pandas as pd
from PIL import Image
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/pipeline/lib'); os.environ['RETINA_SIZE'] = '800'
import cache_retina as CR, train_cnn_v8 as T
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; CK = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/checkpoints'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
lab = lambda a: cv2.cvtColor((a / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)
ref_rgb, ref_L = [], []
for p in sorted(glob.glob('/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/lesion_segmentation/*/image/*'))[::4]:
    a = np.asarray(CR.crop_square(Image.open(p).convert('RGB')).resize((400, 400)), np.float64); m = a[..., 0] > 20
    ref_rgb.append(np.r_[a[m].mean(0), a[m].std(0)]); L = lab(a)[m][:, 0]; ref_L.append([L.mean(), L.std()])
RR, RL = np.mean(ref_rgb, 0), np.mean(ref_L, 0)
def prep(a, how):
    m = a[..., 0] > 20; o = a.copy()
    if how == 'none': return a.astype(np.uint8)
    if how == 'lonly':
        Lb = lab(a); x = Lb[m][:, 0]; Lb[m, 0] = (x - x.mean()) / (x.std() + 1e-6) * RL[1] + RL[0]
        o = np.clip(cv2.cvtColor(Lb.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1) * 255
    elif how == 'rgb':
        x = a[m]; o[m] = (x - x.mean(0)) / (x.std(0) + 1e-6) * RR[3:] + RR[:3]
    elif how == 'graham':
        o = 4 * a - 4 * cv2.GaussianBlur(a, (0, 0), 10) + 128
    o = np.clip(o, 0, 255); o[~m] = 0; return o.astype(np.uint8)
names = {}; [names.__setitem__(os.path.splitext(os.path.basename(p))[0], p) for p in sorted(glob.glob(f'{G}/1. Original Images/a. Training Set/*.jpg')) if int(os.path.basename(p)[6:9]) <= 103]
dev = torch.device('cuda'); models = []
for t in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1'):
    m = timm.create_model('convnext_small.fb_in22k_ft_in1k', pretrained=False, num_classes=6).to(dev); m.load_state_dict(torch.load(f'{CK}/{t}/best.pt', map_location=dev, weights_only=False)['model_state']); m.eval(); models.append(m)
for how in ('none', 'lonly', 'rgb', 'graham'):
    od = f'{N}/derived/idrid_grade_{how}_trfix'; os.makedirs(od, exist_ok=True); items = []
    for n, p in names.items():
        q = f'{od}/{n}.jpg'
        if not os.path.exists(q): Image.fromarray(prep(np.asarray(CR.crop_square(Image.open(p).convert('RGB')), np.float64), how)).save(q, quality=95)
        items.append((q, 0, n))
    P = 0
    for m in models:
        Pt, Nm, _ = T.probs(m, torch.utils.data.DataLoader(T.DS(items, 768, False, False), batch_size=8, shuffle=False, num_workers=2), dev, tta=True); P = P + Pt / 2
    np.savez(f'{N}/results/stage_c/idrid_trfix_{how}_probs.npz', names=np.array([i[2] for i in items]), probs=P); print('trfix done', how, flush=True)
print('PREPDONE')
