"""pictures.py NAME [numbers] : pictures of the face video at 1080 x 1440 -> NAME/f/fNNN.png (default: the three views and the GNM frames), and NAME/f/sheet.jpg to look at"""
import sys, os, cv2, numpy as np; from person import get
d, S = get(sys.argv[1]); want = sorted({int(x) for x in sys.argv[2].split(',')} if len(sys.argv) > 2 else set(S['three']) | set(S['gnm']['frames'])); os.makedirs(d + '/f', exist_ok=True); c = cv2.VideoCapture(S['face']); k, o = 0, []
while True:
    ok, im = c.read()
    if not ok: break
    if k in want: im = im if im.shape[:2] == (1440, 1080) else cv2.resize(im, (1080, 1440), interpolation=cv2.INTER_CUBIC); cv2.imwrite(d + '/f/f%03d.png' % k, im); s = cv2.resize(im, (270, 360), interpolation=cv2.INTER_AREA); cv2.putText(s, str(k), (6, 24), 0, .8, (0, 0, 255), 2); o.append(s)
    k += 1
if len(o) < len(want): sys.exit('only %d of %d pictures: the video has %d' % (len(o), len(want), k))
o += [np.zeros_like(o[0])] * (-len(o) % 6); cv2.imwrite(d + '/f/sheet.jpg', np.vstack([np.hstack(o[i:i + 6]) for i in range(0, len(o), 6)])); print(len(want), 'pictures of', k)