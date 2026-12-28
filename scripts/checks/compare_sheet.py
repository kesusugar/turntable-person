"""compare_sheet.py SPEC.json OUT.jpg : pictures side by side in the same crop. SPEC: {"height": 700, "rows": [[{"label": "video", "file": "a.png", "crop": [x, y, w, h]}, ...], ...]} (crop optional, files relative to SPEC)"""
import sys, os, json, numpy as np, cv2
if len(sys.argv) < 3: print(__doc__); sys.exit(0)
J = json.load(open(sys.argv[1], encoding='utf-8-sig')); H = J.get('height', 700); rows = []; base = os.path.dirname(os.path.abspath(sys.argv[1]))
for r in J['rows']:
    q = []
    for c in r:
        i = cv2.imread(os.path.join(base, c['file']))
        if i is None: sys.exit('cannot read ' + c['file'])
        if 'crop' in c: x, y, w, h = c['crop']; i = i[y:y + h, x:x + w]
        k = H / i.shape[0]; i = cv2.resize(i, (max(1, round(i.shape[1] * k)), H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC); cv2.putText(i, c.get('label', ''), (8, 28), 0, .9, (0, 0, 255), 2); q.append(i)
    rows.append(np.hstack(q))
W = max(a.shape[1] for a in rows); cv2.imwrite(sys.argv[2], np.vstack([np.pad(a, ((0, 6), (0, W - a.shape[1]), (0, 0))) for a in rows]), [1, 92]); print('look at', sys.argv[2], W, 'px wide')