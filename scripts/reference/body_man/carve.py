"""python carve.py : carve, measure how each picture stands beside the result, carve again (3 rounds) -> hull.npz, shifts.npy"""
from cams import *; from skimage.measure import marching_cubes; from scipy.ndimage import gaussian_filter, gaussian_filter1d, label; from scipy.sparse import coo_matrix
def carve(H, st, kk, every, sg):
    gx, gy, gz = np.arange(-430, 431, st), np.arange(-920, 880, st), np.arange(-210, 230, st); G = np.stack(np.meshgrid(gx, gy, gz, indexing='ij'), -1).reshape(-1, 3); low = np.full((kk, len(G)), 60., np.float32)
    for i in range(0, len(H.k), every):
        a = H.al(i, 3); sd = cv2.GaussianBlur(cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5), (0, 0), .7); u, v, D = H.view(G, i); h, w = a.shape; iu, iv = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001); x0, y0 = iu.astype(int), iv.astype(int); fx, fy = (iu - x0).astype(np.float32), (iv - y0).astype(np.float32); s = (sd[y0, x0] * (1 - fx) + sd[y0, x0 + 1] * fx) * (1 - fy) + (sd[y0 + 1, x0] * (1 - fx) + sd[y0 + 1, x0 + 1] * fx) * fy; s = s * (D * 1000 / H.fl).astype(np.float32); j = low.argmax(0); m = s < low[j, np.arange(len(s))]; low[j[m], np.flatnonzero(m)] = s[m]
    V = gaussian_filter(low.max(0).reshape(len(gx), len(gy), len(gz)), sg); lb, c = label(V > 0); z = np.bincount(lb.ravel()); z[0] = 0; o = lb != z.argmax(); V[o] = np.minimum(V[o], -1.); P, T, _, _ = marching_cubes(V, 0., spacing=(st,) * 3); P = P + [gx[0], gy[0], gz[0]]; T = T.astype(np.int64); return P, T if (np.cross(P[T[:, 1]], P[T[:, 2]]) * P[T[:, 0]]).sum() > 0 else T[:, ::-1]
def beside(H, P, T):
    bands = [(70, 160), (185, 245), (350, 430), (580, 700), (730, 850)]; o = np.zeros((len(H.k), 5)); e = []
    for i in range(0, len(H.k), 3):
        a = H.al(i) > 0; zb = H.z(P, T, i)[0]; m = np.isfinite(zb) & (zb < 1e8)
        for b, (y0, y1) in enumerate(bands):
            q = []
            for y in range(y0, y1, 3):
                x, s = np.flatnonzero(a[y]), np.flatnonzero(m[y])
                if len(x) and len(s): q.append((x[0] - s[0], x[-1] - s[-1]))
            q = np.array(q, float).mean(1); o[i, b] = np.median(q[abs(q) < 25]) if (abs(q) < 25).any() else np.nan
        e.append(o[i].copy())
    r = np.arange(0, len(H.k), 3); f = np.stack([gaussian_filter1d(np.interp(np.arange(len(H.k)), r[np.isfinite(o[r, b])], o[r, b][np.isfinite(o[r, b])]), 4, mode='wrap') for b in range(5)], 1); return f, np.nanmedian(abs(np.array(e)), 0)
H = Cam()
for it in range(3): P, T = carve(H, 8., 2, 3, .6); f, e = beside(H, P, T); H.sh = H.sh + f; print('round', it, 'beside px by bands', e.round(2), flush=True)
np.save('shifts.npy', H.sh); P, T = carve(H, 4., 2, 2, .9); f, e = beside(H, P, T); print('fine', len(P), e.round(2)); np.savez('hull.npz', P=P.astype(np.float32), T=T.astype(np.int32), N=nrm(P, T).astype(np.float32))
