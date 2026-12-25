"""Run the frozen pipeline (cuanet_pipeline_v10.py) unchanged; DET=1 switches on torch determinism before it is imported."""
import os, sys, runpy
if os.environ.get('DET') == '1':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True, warn_only=True)
P = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/code/pipeline/cuanet_pipeline_v10.py'
sys.argv = [P] + sys.argv[1:]; sys.path.insert(0, os.path.dirname(P)); runpy.run_path(P, run_name='__main__')
