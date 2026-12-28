"""tone.py REFERENCE.png PICTURE.png [POINTS.json] : Lab of the video and of the model at named places (both pictures framed alike, 1080 x 1440 or scaled to it). POINTS: {"cheek": [x, y], ...}; default: 12 places of the standard framing.
Good: |dL| below 4, |da| and |db| below 3 at every place under the same light; for a man L in the hollows must NOT be lighter than the video's."""
import sys, json, numpy as np, cv2
if len(sys.argv) < 3: print(__doc__); sys.exit(0)
def lab(f):
    i = cv2.imread(f)
    if i is None: sys.exit('cannot read ' + f)
    return cv2.cvtColor(np.float32(cv2.GaussianBlur(cv2.resize(i, (1080, 1440), interpolation=cv2.INTER_AREA), (0, 0), 6)) / 255, cv2.COLOR_BGR2LAB)
Q = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else dict(cheek_in=(430, 690), cheek_out=(350, 680), cheek_other=(680, 690), jaw=(400, 860), chin=(540, 935), forehead=(540, 440), beside_bridge=(488, 590), under_eye=(405, 625), over_lid=(400, 522), beside_mouth=(400, 800), neck=(540, 1060), nose=(540, 640)); a, b = lab(sys.argv[1]), lab(sys.argv[2]); D = []
for n, (x, y) in Q.items(): d = b[y, x] - a[y, x]; D.append(d); print('%-14s video L %3.0f a %3.0f b %3.0f | model minus video %+5.1f %+5.1f %+5.1f %s' % (n, *a[y, x], *d, '<-- look' if abs(d[0]) > 4 or abs(d[1:]).max() > 3 else ''))
D = np.abs(D); print('mean |dL| %.1f |da| %.1f |db| %.1f' % tuple(D.mean(0)))