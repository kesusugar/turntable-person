"""The refitted head in the video's own solved cameras: frame | clay | the clay's edges over the frame, at the given yaws.
python fit_views.py WORKDIR OUT.png [yaw ...]     (after refit.py; WORKDIR/fit.npz, m/parts for eyes, ears and neck)"""
import sys, os, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import tt
cv2.setNumThreads(2)


def rotm(fr):
    a, b, c = fr[:3]; Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Rz @ Rx @ Ry


class Head:
    """the solved cameras; points in mm of the video's head frame (x picture right, y up, z front, 0 between the eyes)"""
    def __init__(s, W): z = np.load(W + '/face_ba.npz'); s.k, s.fr, s.fl, s.pm = z['k'], z['fr'], float(z['fl']), float(z['pm']); s.F = np.load(W + '/frames.npy', mmap_mode='r'); s.yaw = np.degrees(s.fr[:, 0])
    def at(s, yaw): return int(np.argmin(np.abs(s.yaw - yaw)))
    def view(s, P, i): f = s.fr[i]; q = np.asarray(P, float) / 1000. @ rotm(f).T; D = s.fl / (s.pm * np.exp(f[5])) - q[:, 2]; return f[3] + s.fl * q[:, 0] / D, f[4] - s.fl * q[:, 1] / D, D
    def frame(s, i): return np.array(s.F[int(s.k[i]) % len(s.F)])


def parts(W, names=None):
    M = json.load(open(W + '/m/model.json')); O = json.load(open(W + '/origin.json')) if os.path.exists(W + '/origin.json') else None; out = {}
    T = json.load(open(W + '/m/model.json')); return out


def load(W, O, skip=('Lash', 'Brow', 'Gold')):
    P, T, N, tag, c = [], [], [], [], 0
    for f in sorted(os.listdir(W + '/m/parts')):
        if any(s in f for s in skip): continue
        d = np.load(W + '/m/parts/' + f); p = (d['P'].astype(float) - O) * 1000; P.append(p); T.append(d['T'].astype(np.int64) + c); N.append(d['N'].astype(float)); tag.append(np.full(len(d['T']), 1 if 'Globe' in f else 0)); c += len(p)
    return np.concatenate(P), np.concatenate(T), np.concatenate(N), np.concatenate(tag)


def clay(H, P, T, N, tag, i, w=720, h=640, z=1):
    u, v, d = H.view(P, i); zb, j, b1, b2 = tt.raster(u * z, v * z, d, T, w * z, h * z, False); m = j >= 0; t = T[j[m]]; a, b = b1[m][:, None], b2[m][:, None]; n = N[t[:, 0]] * (1 - a - b) + N[t[:, 1]] * a + N[t[:, 2]] * b; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; n = n @ rotm(H.fr[i]).T
    n *= np.sign(n[:, 2:3] + 1e-9); L = np.clip(n @ np.array([-.45, .45, .77]), 0, 1) * .8 + .15; im = np.full((h * z, w * z, 3), 70, np.uint8); im[m] = (L[:, None] * np.where(tag[j[m]][:, None] == 1, [250, 250, 250], [200, 212, 225])).astype(np.uint8); return im, j, zb


if __name__ == '__main__':
    from person import get; W, OUT = get(sys.argv[1])[0] + '/head', sys.argv[2]; ys = [float(a) for a in sys.argv[3:]] or [0, 45, -45, 85, -85]; H = Head(W); O = np.array(json.load(open(W + '/m/origin.json'))); P, T, N, tag = load(W, O); rows = []
    for y in ys:
        i = H.at(y); f = H.frame(i)[:640]; c, j, zb = clay(H, P, T, N, tag, i); e = cv2.Canny(cv2.GaussianBlur(c, (0, 0), .8), 40, 90); o = f.copy(); o[e > 0] = (0, 255, 0); r = np.hstack([f, c, o])[:640]; cv2.putText(r, 'yaw %.0f' % H.yaw[i], (6, 18), 0, .55, (0, 255, 255), 1); rows.append(r)
    cv2.imwrite(OUT, np.vstack(rows))
