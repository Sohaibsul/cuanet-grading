# Fix: train/test share names IDRiD_001-103; the first run scored TRAIN images under test names. Test-only, own folder.
import os, sys, glob, numpy as np, torch, timm, re, pandas as pd
from PIL import Image
import cv2
rgb2lab = lambda a: cv2.cvtColor((a / 255.0).astype(np.float32), cv2.COLOR_RGB2LAB).astype(np.float64)
lab2rgb = lambda L: cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB).astype(np.float64)
sys.path.insert(0, '/mnt/cuanet/folder2/disk2/CUA-Net-v9_phase31/pipeline/lib'); os.environ['RETINA_SIZE'] = '800'
import cache_retina as CR, train_cnn_v8 as T
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; CK = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_c/checkpoints'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading'
def lab_stats(a):
    m = a[..., 0] > 20; L = rgb2lab(a)[m]; return L.mean(0), L.std(0) + 1e-6, m
ref = []
for p in sorted(glob.glob('/mnt/cuanet/folder2/disk2/data/ddr/DDR-dataset/lesion_segmentation/*/image/*'))[::4]:
    a = np.asarray(CR.crop_square(Image.open(p).convert('RGB')).resize((400, 400)), np.float64); mu, sd, _ = lab_stats(a); ref.append(np.r_[mu, sd])
ref = np.array(ref).mean(0); rmu, rsd = ref[:3], ref[3:]; print('DDR ref Lab mean', np.round(rmu, 1), 'std', np.round(rsd, 1), 'from', len(ref) if np.ndim(ref) > 1 else 'n')
od = f'{N}/derived/idrid_grade_reinhard_testfix'; os.makedirs(od, exist_ok=True); items = []
for split in ('b. Testing Set',):
    for p in sorted(glob.glob(f'{G}/1. Original Images/{split}/*.jpg')):
        n = os.path.splitext(os.path.basename(p))[0]; q = f'{od}/{n}.jpg'
        if not os.path.exists(q):
            a = np.asarray(CR.crop_square(Image.open(p).convert('RGB')), np.float64); mu, sd, m = lab_stats(a); L = rgb2lab(a)
            L[m] = (L[m] - mu) / sd * rsd + rmu; o = (np.clip(lab2rgb(L), 0, 1) * 255).astype(np.uint8); o[~m] = 0; Image.fromarray(o).save(q, quality=95)
        items.append((q, 0, n))
dev = torch.device('cuda'); P = 0
for t in ('cnnv9_ddronly768', 'cnnv10_ddronly768_s1'):
    m = timm.create_model('convnext_small.fb_in22k_ft_in1k', pretrained=False, num_classes=6).to(dev)
    m.load_state_dict(torch.load(f'{CK}/{t}/best.pt', map_location=dev, weights_only=False)['model_state']); m.eval()
    Pt, Nm, _ = T.probs(m, torch.utils.data.DataLoader(T.DS(items, 768, False, False), batch_size=8, shuffle=False, num_workers=2), dev, tta=True)
    P = P + Pt / 2; del m; torch.cuda.empty_cache()
os.makedirs(f'{N}/results/stage_c', exist_ok=True); np.savez(f'{N}/results/stage_c/idrid_test_reinhard_fixed_probs.npz', names=np.array([i[2] for i in items]), probs=P); print('PROBSDONE', len(items))
