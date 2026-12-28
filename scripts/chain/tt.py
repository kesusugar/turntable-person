"""Shared by the turntable tools: the solved camera in metres, a software rasteriser (numba), quick pictures."""
import sys, numpy as np, numba as nb, cv2


class Cam:
    """The video's camera. Points in metres, y up, floor at 0; frame k by its turn and its wobble (shift, roll, size)."""
    def __init__(self, W):
        z = np.load(W + '/hull.npz'); self.s = float(z['scale']); self.floor = float(z['floor']); c = z['cam']
        self.f, self.cx, self.cv, self.p, self.y0 = c[0] * 1000, c[1] * 1000, c[2] * 1000, c[3], c[4]
        self.fr = z['fr'].astype(float); self.th = self.fr[:, 0]; self.roll = float(np.median(self.fr[:, 3]))

    def view(self, P, t, fr=None):
        """-> u, v, depth (m) at turn t (radians)"""
        c, s = np.cos(t), np.sin(t); q = self.s
        x = c * P[:, 0] + s * P[:, 2]; z = -s * P[:, 0] + c * P[:, 2]; y = P[:, 1] + self.floor - self.y0 * q
        zc = q - z; Y = np.cos(self.p) * y + np.sin(self.p) * zc; D = np.cos(self.p) * zc - np.sin(self.p) * y
        fr = (t, 0, 0, self.roll, 0) if fr is None else fr
        e = self.f * np.exp(fr[4]) / D; a, b = e * x, -e * Y
        return self.cx + a - fr[3] * b + fr[1] * 100, self.cv + b + fr[3] * a + fr[2] * 100, D

    def frame(self, P, k): return self.view(P, self.th[k], self.fr[k])

    def eye(self, t):
        q = self.s; c, s = np.cos(t), np.sin(t); return np.array([-s * q, self.y0 * q - self.floor, c * q])


@nb.njit(fastmath=True, cache=True)
def _raster(u, v, d, T, w, h, cull):
    zb = np.full((h, w), 1e9, np.float32); id_ = np.full((h, w), -1, np.int32); b1 = np.zeros((h, w), np.float32); b2 = np.zeros((h, w), np.float32)
    for t in range(len(T)):
        a, b, c = T[t]; x0, y0, x1, y1, x2, y2 = u[a], v[a], u[b], v[b], u[c], v[c]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if ar == 0 or (cull and ar > 0): continue
        xa = max(0, int(np.ceil(min(x0, x1, x2) - .5))); xb = min(w - 1, int(np.floor(max(x0, x1, x2) - .5)))
        ya = max(0, int(np.ceil(min(y0, y1, y2) - .5))); yb = min(h - 1, int(np.floor(max(y0, y1, y2) - .5)))
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                px, py = x + .5, y + .5
                w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / ar; w2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / ar
                if w1 < -1e-6 or w2 < -1e-6 or w1 + w2 > 1 + 1e-6: continue
                z = 1 / ((1 - w1 - w2) / d[a] + w1 / d[b] + w2 / d[c])
                if z < zb[y, x]:
                    zb[y, x] = z; id_[y, x] = t; b1[y, x] = w1 * z / d[b]; b2[y, x] = w2 * z / d[c]
    return zb, id_, b1, b2


def raster(u, v, d, T, w, h, cull=True):
    """cull: triangles counter-clockwise seen from outside are kept (image v runs down)."""
    return _raster(u.astype(np.float64), v.astype(np.float64), d.astype(np.float64), T.astype(np.int64), w, h, cull)


def normals(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P)
    for i in range(3): np.add.at(N, T[:, i], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def clay(cam, P, T, t, zoom=1.0, at=None, size=(720, 960), col=None, cull=True, N=None):
    """A clay picture from the video's camera at turn t; zoom about the point `at`; col: per-vertex colours (BGR 0-1)."""
    w, h = size; u, v, d = cam.view(P, t)
    if at is not None:
        a, b, _ = cam.view(np.asarray(at, float)[None], t); u = (u - a[0]) * zoom + w / 2; v = (v - b[0]) * zoom + h / 2
    zb, i, b1, b2 = raster(u, v, d, T, w, h, cull); N = normals(P, T) if N is None else N
    m = i >= 0; tr = T[i[m]]; B1, B2 = b1[m][:, None], b2[m][:, None]; n = N[tr[:, 0]] * (1 - B1 - B2) + N[tr[:, 1]] * B1 + N[tr[:, 2]] * B2
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; c, s = np.cos(t), np.sin(t)
    nx = c * n[:, 0] + s * n[:, 2]; nz = -s * n[:, 0] + c * n[:, 2]
    L = np.clip(.55 * nx * -.5 + .55 * n[:, 1] + .62 * nz, 0, 1) * .75 + .18 + .12 * np.clip(nx, 0, 1)
    im = np.full((h, w, 3), .28, np.float32)
    im[m] = L[:, None] * (np.array([.8, .82, .85]) if col is None else col[tr[:, 0]] * (1 - B1 - B2) + col[tr[:, 1]] * B1 + col[tr[:, 2]] * B2)
    return (np.clip(im, 0, 1) * 255).astype(np.uint8)
