"""python recentre.py NAME : head space moved so that 0 is the face's middle between the eyes (video.middle [column, row] of picture 0) and the head's axis through the ear openings
(video.ear [picture, column of the ear's opening, z mm it lies at (-3)]); every camera is then solved again against the moved points. face_ba.npz -> itself (once: the first is kept as face_ba0.npz)"""
import sys, os, shutil, numpy as np; from person import get; from hc_fit_views import rotm; from scipy.optimize import least_squares
d, S = get(sys.argv[1]); W = d + '/head'; V = S['video']; f0 = W + '/face_ba0.npz'
if not os.path.exists(f0): shutil.copy(W + '/face_ba.npz', f0)
z = dict(np.load(f0)); fr = z['fr'].copy(); k = z['k']; X = z['X'].astype(float); fl, pm = float(z['fl']), float(z['pm']); n = len(np.load(W + '/box.npy')); j0 = int(np.flatnonzero(k == 0)[0]); r = V['ear'][0] // 3; j1 = int(np.flatnonzero(k % n == r)[0])
def view(P, f): q = P @ rotm(f).T; D = fl / (pm * np.exp(f[5])) - q[:, 2]; return np.stack([f[3] + fl * q[:, 0] / D, f[4] - fl * q[:, 1] / D], -1)
ax = (V['middle'][0] - fr[j0, 3]) / pm; ay = -(V['middle'][1] - fr[j0, 4]) / pm; s1 = pm * np.exp(fr[j1, 5]); R1 = rotm(fr[j1]); az = ((V['ear'][1] - fr[j1, 3]) / s1 - R1[0, 0] * ax) / R1[0, 2] - V['ear'][2] / 1000
a = np.array([ax, ay, az]); print('moved by mm', (a * 1000).round(1)); Y = X - a; rs = np.random.RandomState(0); ms = []
for j in range(len(k)):
    m = np.flatnonzero(abs(z['home'] - k[j]) <= 2); m = m if len(m) > 50 else np.arange(len(X)); m = rs.choice(m, min(len(m), 1500), replace=False); t = view(X[m], fr[j]); c = rotm(fr[j]) @ a; D0 = fl / (pm * np.exp(fr[j, 5])); g = fr[j].copy(); g[5] = np.log(fl / pm / (D0 - c[2])); g[3] += fl * c[0] / (D0 - c[2]); g[4] -= fl * c[1] / (D0 - c[2])
    o = least_squares(lambda p: (view(Y[m], p) - t).ravel(), g, x_scale=[.01, .01, .01, 1, 1, .01]); fr[j] = o.x; ms.append(np.abs(o.fun).mean())
z['fr'] = fr; z['X'] = Y.astype(np.float32); np.savez(W + '/face_ba.npz', **z); print('left over px: mean %.2f, worst picture %.2f' % (np.mean(ms), max(ms))); print('picture 0', fr[j0].round(3), 'size span', np.exp(fr[:, 5]).min().round(3), np.exp(fr[:, 5]).max().round(3))
