"""normalise.py IN.mov OUT.avi --eyes LX LY RX RY : the face video scaled and shifted, all pictures alike, so that in the front picture the pupils stand where the tools expect them:
(408, 555) and (666, 551) of 1080 x 1440. LX LY = pupil on the picture's left, in px of IN's front picture. Written without loss (FFV1). Do this FIRST: many pixel windows in shape.py, skin.py and measure.py count on it."""
import argparse, sys, cv2, numpy as np
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('out'); a.add_argument('--eyes', type=float, nargs=4, required=True); a = a.parse_args()
c = cv2.VideoCapture(a.src); ok, im = c.read()
if not ok: sys.exit('cannot read ' + a.src)
lx, ly, rx, ry = a.eyes; k = 258. / np.hypot(rx - lx, ry - ly); M = np.float32([[k, 0, 537 - k * (lx + rx) / 2], [0, k, 553 - k * (ly + ry) / 2]]); w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'FFV1'), c.get(cv2.CAP_PROP_FPS) or 24, (1080, 1440)); n = 0
if not w.isOpened(): sys.exit('no FFV1 writer in this OpenCV build')
while ok: w.write(cv2.warpAffine(im, M, (1080, 1440), flags=cv2.INTER_AREA if k < .7 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)); n += 1; ok, im = c.read()
w.release(); print('pictures', n, 'scale %.3f' % k, 'shift', M[:, 2].round(1).tolist()); print('focal length: what you solve now is for the new pictures')