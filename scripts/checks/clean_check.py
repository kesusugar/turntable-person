"""clean_check.py FOLDER [WORD ...] : before anything goes to GitHub: no pictures, videos, models or weights, no personal paths, mail addresses or keys, not above 1.5 MB. Extra WORDs (a user name, a real person's name) are searched too. Exit code 1 when something is found."""
import sys, os, re
if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
BAD = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.mov', '.mp4', '.avi', '.mkv', '.glb', '.gltf', '.fbx', '.blend', '.npz', '.npy', '.pkl', '.safetensors', '.ckpt', '.pt', '.tflite', '.exe', '.dll', '.pyc'}
R = {'personal path': r'[A-Za-z]:[\\/]+Users[\\/]|/home/[a-z]|/Users/[a-z]', 'mail address': r'[\w.+-]+@[\w-]+\.[a-z]{2,}(?![\w(])', 'key': r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|-----BEGIN|hf_[A-Za-z0-9]{20,}|tsk_[A-Za-z0-9]{16,}'}; R.update({'word ' + w: re.escape(w) for w in sys.argv[2:]}); tot = n = 0; hits = []; me = os.path.abspath(__file__)
for r, ds, fs in os.walk(sys.argv[1]):
    if '.git' in ds: ds.remove('.git')
    for f in fs:
        p = os.path.join(r, f); tot += os.path.getsize(p); n += 1
        if os.path.splitext(f)[1].lower() in BAD: hits.append((p, 'file kind')); continue
        for i, l in enumerate(open(p, encoding='utf-8', errors='replace'), 1):
            for k, q in R.items():
                if re.search(q, l, re.I if k.startswith('word') else 0) and not (os.path.abspath(p) == me): hits.append(('%s:%d' % (p, i), k))
[print(*h) for h in hits]; print(n, 'files, %.2f MB, %d findings' % (tot / 1e6, len(hits))); sys.exit(1 if hits or tot > 1.5e6 else 0)