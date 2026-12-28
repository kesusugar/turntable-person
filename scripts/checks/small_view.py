"""small_view.py OUT.jpg PICTURE:x,y,w,h ... [--widths 45,90,180] : each face crop brought down to 45, 90 and 180 px face width as the town shows it (true size at the left, the same pixels enlarged beside it). Put the video's crop first."""
import sys, numpy as np, cv2
if len(sys.argv) < 3: print(__doc__); sys.exit(0)
a = sys.argv[1:]; ws = [45, 90, 180]
if '--widths' in a: i = a.index('--widths'); ws = [int(v) for v in a[i + 1].split(',')]; del a[i:i + 2]
rows = []
for s in a[1:]:
    f, c = s.rsplit(':', 1); x, y, w, h = [int(v) for v in c.split(',')]; im = cv2.imread(f)
    if im is None: sys.exit('cannot read ' + f)
    im = im[y:y + h, x:x + w]; q = []
    for k in ws: t = cv2.resize(im, (k, max(1, round(im.shape[0] * k / im.shape[1]))), interpolation=cv2.INTER_AREA); p = np.full((400, 200, 3), 60, np.uint8); hh = min(t.shape[0], 380); p[10:10 + hh, 10:10 + k] = t[:hh]; q += [p, cv2.resize(t, (320, 400), interpolation=cv2.INTER_NEAREST)]
    rows.append(np.hstack(q))
cv2.imwrite(a[0], np.vstack(rows), [1, 95]); print('look at', a[0])