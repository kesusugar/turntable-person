"""face_sheet.py NAME OUT.jpg [--before PARTS_DIR] [--light flat|shade] : the fixed sheet: video | before | now, same crop, at 0, 45 and 90 degrees, plus the eyes enlarged. Quick numpy pictures of NAME/m (no Blender, no Godot).
PARTS_DIR = an older NAME/m (with parts/ and img/). It shows shape and picture, NOT the game's light: the verdict is made in Godot."""
import sys, os; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', q) for q in ('gnm', 'chain')]
from g import *
OUT = sys.argv[2]; BE = sys.argv[sys.argv.index('--before') + 1] if '--before' in sys.argv else None; LI = sys.argv[sys.argv.index('--light') + 1] if '--light' in sys.argv else 'flat'
PIC = dict(Face_Portrait='Face_Portrait_7', Face_Globe_L='Face_Globe_L', Face_Globe_R='Face_Globe_R', Face_UpperLashes_L='Face_Lashes', Face_UpperLashes_R='Face_Lashes')
def load(d):
    o = []
    for n, i in PIC.items():
        f = d + '/parts/%s.npz' % n
        if not os.path.exists(f): print('left out', n); continue
        z = np.load(f); im = cv2.imread(d + '/img/%s.png' % i, -1); o.append(dict(P=z['P'].astype(float) * 1000, T=z['T'].astype(np.int64), uv=z['uv'], N=z['N'], im=im))
    if not o: sys.exit('no parts in ' + d)
    return o
sets = ([('before', load(BE))] if BE else []) + [('now', load(D + '/m'))]; kw = dict(flat=1.) if LI == 'flat' else dict(amb=.55); rows = []
for v, lab in ((V0, '0'), (V45, '45'), (V90, '90')):
    r = [('video ' + lab, pic(v))] + [(n, render(p, cam(v), 1440, 1080, **kw)[0]) for n, p in sets]; x0 = {V0: 230, V45: 130, V90: 40}[v]; q = []
    for n, i in r: c = i[330:1030, x0:x0 + 620].copy(); cv2.putText(c, n, (8, 28), 0, .9, (0, 0, 255), 2); q.append(c)
    rows.append(np.hstack(q)); 
    if v == V0: rows.append(np.hstack([cv2.resize(i[480:630, 270:810], (620, 172), interpolation=cv2.INTER_CUBIC) for _, i in r]))
cv2.imwrite(OUT, np.vstack(rows), [1, 92]); print('look at', OUT)