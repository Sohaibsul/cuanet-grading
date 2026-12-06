"""Rewrite the absolute data / checkpoint roots used in the research scripts to the folders of a new machine.
The scripts were run on one workstation and keep its absolute paths (listed in docs/PATHS.md). Run once after cloning:
    python tools/set_paths.py --map /mnt/cuanet/folder2/disk2=/your/root --map /media/sohaibsuleman/disk2=/your/root --map ~/Desktop/CUA-Net=/your/root/CUA-Net
Every *.py and *.sh file under src/, reproductions/, pipeline/ and scripts/ is rewritten in place (a .orig copy is kept with --backup)."""
import argparse, glob, os, shutil
ap = argparse.ArgumentParser(); ap.add_argument('--map', action='append', required=True, help='OLD=NEW'); ap.add_argument('--backup', action='store_true'); a = ap.parse_args()
pairs = [m.split('=', 1) for m in a.map]; root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); n = 0
for d in ('src', 'reproductions', 'pipeline', 'scripts', 'paper'):
    for f in glob.glob(os.path.join(root, d, '**', '*.*'), recursive=True):
        if not f.endswith(('.py', '.sh')): continue
        s = open(f).read(); t = s
        for old, new in pairs: t = t.replace(old, new)
        if t != s:
            if a.backup: shutil.copy2(f, f + '.orig')
            open(f, 'w').write(t); n += 1
print('rewritten files:', n)
